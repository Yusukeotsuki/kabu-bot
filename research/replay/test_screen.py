"""ふるいと、目隠しの再現の部品のテスト。合成データだけを使う（実際の株価ではない）。"""
import json

import numpy as np
import pandas as pd
import pytest

from kabu import lab
from research.replay import screen, tech_v1


def make_panel(n_codes=12, days=420, seed=5, start="2025-06-02"):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=days)
    codes = [str(7000 + i) for i in range(n_codes)]
    closes = pd.DataFrame(1000 * np.exp(np.cumsum(rng.normal(0.0003, 0.018, (days, n_codes)), axis=0)), index=idx, columns=codes)
    opens = closes.shift(1).bfill() * (1 + rng.normal(0, 0.004, closes.shape))
    volumes = pd.DataFrame(rng.uniform(1e5, 5e5, closes.shape), index=idx, columns=codes)
    return lab.Panel(opens=opens, closes=closes, highs=closes, volumes=volumes, index_opens=closes.iloc[:, :1], index_closes=closes.iloc[:, :1],
                     names={}, themes={}, original=codes, added=[], cost=0.002, meta={"fetched_on": "synthetic"}, issues={})


def test_signals_do_not_use_later_prices():
    """ある日の印と材料は、その日より後の値を変えても変わらない。"""
    panel = make_panel()
    idx = panel.closes.index
    days = idx[300:340]
    base = screen.fired(panel.closes, panel.volumes, days)
    assert sum(len(v) for v in base.values()) > 10                     # 印が実際に出ている
    changed_c, changed_v = panel.closes.copy(), panel.volumes.copy()
    changed_c.iloc[341:] *= 1.5
    changed_v.iloc[341:] *= 9
    again = screen.fired(changed_c, changed_v, days)
    assert base == again
    d = days[-1]
    code = next(iter(base[d])) if base[d] else panel.closes.columns[0]
    mk = lambda c, v: screen.features(screen.series(c.loc[:d], code), v[code].loc[:d], screen.market(c, d, 3), ["R中"])
    assert json.dumps(mk(panel.closes, panel.volumes), sort_keys=True) == json.dumps(mk(changed_c, changed_v), sort_keys=True)


def test_signal_definitions_on_a_hand_made_series():
    idx = pd.bdate_range("2024-01-01", periods=300)
    p = pd.Series(100.0, index=idx)
    p.iloc[-1] = 103.0                                                   # 最後の日に、平均と20日の高値を上に抜ける
    v = pd.Series(1000.0, index=idx)
    v.iloc[-1] = 2500.0                                                  # 出来高は2.5倍
    closes, volumes = pd.DataFrame({"X": p, "Y": 100.0}), pd.DataFrame({"X": v, "Y": 1000.0})
    hit = screen.fired(closes, volumes, idx[-3:])
    assert hit[idx[-1]] == {"X": ["MA25↑", "MA75↑", "MA200↑", "高値"]}
    assert hit[idx[-2]] == {} and hit[idx[-3]] == {}
    volumes.loc[idx[-1], "X"] = 1500.0                                   # 出来高が2倍に届かなければ「高値」は付かない
    assert "高値" not in screen.fired(closes, volumes, idx[-1:])[idx[-1]]["X"]


def test_not_a_candidate_until_enough_history():
    idx = pd.bdate_range("2024-01-01", periods=300)
    p = pd.Series(100.0, index=idx)
    p.iloc[-1] = 103.0
    short = pd.DataFrame({"X": p.iloc[-(screen.NEED - 1):]}).reindex(idx)   # 日数が1日足りない
    vol = pd.DataFrame({"X": 1000.0}, index=idx)
    assert screen.fired(short, vol, idx[-1:])[idx[-1]] == {}


def test_pick_and_day_keys_are_fixed_and_unrelated_to_order():
    codes = [str(1000 + i) for i in range(30)]
    a = screen.pick(codes, "s", "2026-07-01")
    assert len(a) == screen.CAP and a == screen.pick(reversed(codes), "s", pd.Timestamp("2026-07-01"))
    assert a != screen.pick(codes, "s", "2026-07-02")
    days = pd.bdate_range("2026-07-01", periods=40)
    keys = screen.day_keys(days, "s")
    assert sorted(keys.values()) == [f"d{i:03d}" for i in range(1, 41)]
    order = [keys[d] for d in days]
    assert order != sorted(order)                                        # 名前の順は、日付の順ではない


def test_materials_hide_codes_dates_and_price_levels(monkeypatch):
    monkeypatch.setattr(tech_v1, "MIN_UNIVERSE", 5)                      # 合成の対象は12銘柄しかないため
    panel = make_panel()
    prep = tech_v1.prepare(panel)
    keys = tech_v1.judged_keys(prep["mapping"])
    assert keys
    text = "\n".join(line for k in keys for line in screen.render_day(k, prep["packets"][k]["market"], prep["packets"][k]["cands"]))
    for code in panel.closes.columns:
        assert code not in text
    for d in prep["days"]:
        assert d.date().isoformat() not in text and d.strftime("%m-%d") not in text and d.strftime("%Y") not in text
    k = keys[0]
    f = next(iter(prep["packets"][k]["cands"].values()))
    assert f["weekly"][-1] == 100.0 and f["daily"][-1] == 100.0          # 値段は、きょう=100 に直してある
    assert set(prep["mapping"][k]["cands"]) == set(prep["packets"][k]["cands"])
    assert screen.commitment(prep["mapping"]) == screen.commitment(tech_v1.prepare(panel)["mapping"])   # 同じ株価なら、同じ指紋


def test_evaluate_matches_hand_calculation():
    day1 = {"key": "d001", "week": "w1", "returns": {"c1": 0.10, "c2": 0.02, "c3": -0.04, "c4": 0.00}, "rank": ["c1", "c3", "c2", "c4"],
            "buy": ["c1"], "view": {"c1": "上昇", "c3": "下降"}, "universe": 0.01}
    day2 = {"key": "d002", "week": "w1", "returns": {"c1": 0.00, "c2": 0.06, "c3": None}, "rank": ["c2", "c1", "c3"], "buy": [], "view": {}, "universe": None}
    day3 = {"key": "d003", "week": "w2", "returns": {"c1": -0.02, "c2": 0.01, "c3": 0.04}, "rank": ["c1", "c2", "c3"], "buy": ["c1", "c2", "c3"], "view": {}, "universe": 0.0}
    r = screen.evaluate([day1, day2, day3])
    a1 = (0.10 + 0.02 - 0.04 + 0.00) / 4
    assert r["days"][0]["top_half"] == pytest.approx((0.10 - 0.04) / 2 - a1)        # 上位2件 − 4件の平均
    assert r["days"][0]["top1"] == pytest.approx(0.10 - a1) and r["days"][0]["buy"] == pytest.approx(0.10 - a1)
    assert r["days"][0]["screen"] == pytest.approx(a1 - 0.01)
    assert "top_half" not in r["days"][1]                                            # 騰落のある候補が2件しかない日は、出さない
    a3 = 0.01
    assert r["days"][2]["top_half"] == pytest.approx(-0.02 - a3)                     # 3件なら上位1件
    assert "buy" not in r["days"][2]                                                 # 全部を買うとした日は、選ぶ力を出さない
    assert r["days"][2]["ic"] == pytest.approx(-1.0)                                 # 順位が逆
    assert r["top_half"]["day"]["n"] == 2 and r["top_half"]["week"]["n"] == 2
    assert r["top_half"]["day"]["mean"] == pytest.approx(((0.10 - 0.04) / 2 - a1 + (-0.02 - a3)) / 2)
    assert r["by_view"]["上昇"]["n"] == 1 and r["by_view"]["上昇"]["mean"] == pytest.approx(0.10 - a1)
    assert r["by_view"]["下降"]["mean"] == pytest.approx(-0.04 - a1)


def test_check_answer_and_mechanical_rank():
    ids = ["c1", "c2", "c3"]
    assert screen.check_answer({"rank": ["c2", "c1", "c3"], "buy": ["c2"], "view": {"c1": "上昇"}}, ids) == []
    assert screen.check_answer({"rank": ["c2", "c1"], "buy": []}, ids)
    assert screen.check_answer({"rank": ["c2", "c1", "c3"], "buy": ["c9"]}, ids)
    assert screen.check_answer({"rank": ["c2", "c1", "c3"], "view": {"c1": "強気"}}, ids)
    feats = {"c1": {"ret": {"r20": 0.05}, "range250_pos": 0.2}, "c2": {"ret": {"r20": -0.03}, "range250_pos": 0.9}, "c3": {"ret": {"r20": None}, "range250_pos": None}}
    assert screen.mechanical_rank(feats, "momentum") == ["c1", "c2", "c3"]
    assert screen.mechanical_rank(feats, "reversal")[:2] == ["c3", "c2"]
    assert screen.mechanical_rank(feats, "near_high")[0] == "c2"
    assert sorted(screen.mechanical_rank(feats, "random", "s", "d001")) == ids
