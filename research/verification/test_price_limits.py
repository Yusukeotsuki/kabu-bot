"""合成データでの確認（実際の株価は使わない）。"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("price_limits", Path(__file__).with_name("price_limits.py"))
pl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pl)


def fake(n=500, names=40, seed=1, start="2011-01-04", split=True):
    """円の値段を作り、ところどころ制限値幅いっぱいに動かす。分割も1回入れる。"""
    rng, days = np.random.default_rng(seed), pd.bdate_range(start, periods=n)
    codes = [str(1000 + j) for j in range(names)]
    yen, hit = np.zeros((n, names)), rng.random((n, names))
    yen[0] = rng.integers(300, 4000, names)
    for i in range(1, n):
        b = pl.bounds(yen[i - 1][None, :], days[[i]])
        step = np.round(np.clip(yen[i - 1] * (1 + rng.normal(0, .025, names)), b["down"][0] + 11, b["up"][0] - 11))
        yen[i] = np.where(hit[i] < .01, b["up"][0], np.where(hit[i] > .99, b["down"][0], step))
    yen = pd.DataFrame(np.maximum(yen, 60), days, codes)
    O = (yen.shift(1).fillna(yen) * (1 + rng.normal(0, .004, yen.shape))).round()
    S = pd.DataFrame(0.0, days, codes)
    if split:
        S.iloc[300, 0] = 2.0
    fac = pl.split_factor(S, days)
    C = yen / fac
    return {"O": O / fac, "C": C, "V": pd.DataFrame(1e5, days, codes), "yen": C * fac, "open_yen": O, "high_yen": yen, "special": S != 0, "factor": fac}


def cut(d, k):
    return {a: x.iloc[:k] for a, x in d.items()}


def test_official_examples():
    """表の境目と、端数の切り上げ。"""
    day = pd.to_datetime(["2009-12-30", "2010-01-04"])
    b = pl.bounds(np.array([[999, 1000, 699, 1993.0]] * 2), day)
    assert b["up"].tolist() == [[1099, 1200, 799, 2295], [1149, 1300, 799, 2393]]
    assert b["down"].tolist() == [[899, 800, 599, 1693], [849, 700, 599, 1593]]


def test_split_is_undone():
    days = pd.bdate_range("2019-12-02", periods=6)
    s = pd.DataFrame({"a": [0, 0, 2.0, 0, 3.0, 0]}, days)
    assert pl.split_factor(s, days)["a"].tolist() == [6, 6, 3, 3, 1, 1]           # 分割の日は、もう新しい単位の値段
    late = pd.DataFrame({"a": [5.0]}, pd.to_datetime(["2023-10-02"]))
    assert pl.split_factor(late, days)["a"].tolist() == [5] * 6                   # 2020年以降の分割も戻す


def test_future_does_not_change_earlier_signals():
    d, k = fake(), 400
    d2 = {a: x.copy() for a, x in d.items()}
    for a in ("O", "C", "yen", "open_yen"):
        d2[a].iloc[k:] *= 1.37
    a, b, c = (pl.classify(x["yen"], x["V"], x["special"]) for x in (d, d2, cut(d, k)))
    for side in ("up", "down"):
        assert a[side].iloc[:k].to_numpy().sum() > 20
        assert (a[side].iloc[:k] == b[side].iloc[:k]).all().all() and (a[side].iloc[:k] == c[side]).all().all()
    none = pd.Series(dtype=float)
    edge = d["C"].index[k - 20]
    for r in pl.RULES:
        x, y = (pl.run(z, none)[r][0] for z in (d, cut(d, k)))
        x, y = (t[t.day < edge].reset_index(drop=True) for t in (x, y))
        assert len(x) > 10
        pd.testing.assert_frame_equal(x, y)


def test_buys_next_open_and_pays_cost():
    d = fake()
    for r, (_, hold) in pl.RULES.items():
        t = pl.run(d, pd.Series(dtype=float))[r][0].iloc[3]
        i, e = d["C"].index.get_loc(t.day), d["C"].index.get_loc(t.sold)
        move = d["C"].iloc[e] / d["O"].iloc[i + 1] - 1
        assert e >= i + hold
        assert t.raw == pytest.approx(move[t.code] - 0.004) and t.ex == pytest.approx(move[t.code] - move.mean() - 0.004)


def test_locked_open_is_not_bought_and_locked_exit_is_delayed():
    d = fake()
    k = pl.classify(d["yen"], d["V"], d["special"])
    t, n = pl.simulate(d, k, k["up"].to_numpy(), "up", 1)
    e = t.iloc[0]
    i, j = d["C"].index.get_loc(e.day), d["C"].columns.get_loc(e.code)
    d["open_yen"].iloc[i + 1, j] = pl.bounds(d["yen"].iloc[[i]].to_numpy(), d["C"].index[[i + 1]])["up"][0, j]
    t2, n2 = pl.simulate(d, k, k["up"].to_numpy(), "up", 1)
    assert n2["翌朝も上限で買えない"] == n["翌朝も上限で買えない"] + 1
    assert not ((t2.day == e.day) & (t2.code == e.code)).any()
    f = t.iloc[-1]
    i, j = d["C"].index.get_loc(f.day), d["C"].columns.get_loc(f.code)
    d["V"].iloc[i + 2, j] = 0                                        # 買った日ではなく、延ばした先の日を売買なしにする
    k["down"].iloc[i + 1, j] = True                                  # 売る日がストップ安
    t3, _ = pl.simulate(d, k, k["up"].to_numpy(), "up", 1)
    g = t3[(t3.day == f.day) & (t3.code == f.code)].iloc[0]
    assert g.sold >= d["C"].index[i + 3]


def test_planted_effect_belongs_to_the_limit():
    """制限値幅で止まった銘柄だけ、翌日の日中に2%上がるようにすると、両方の物差しで正になる。何も入れなければ、費用の分だけ負ける。"""
    d, none = fake(n=900, split=False), pd.Series(dtype=float)
    t, o, _ = pl.run(d, none)["41-1"]
    before = pl.monthly(t)[1]
    k = pl.classify(d["yen"], d["V"], d["special"])
    up = k["up"].shift(1, fill_value=False).to_numpy()
    d["O"] = d["O"].where(~up, d["O"] / 1.02)
    t, o, _ = pl.run(d, none)["41-1"]
    assert pl.monthly(t)[1] - before == pytest.approx(.02, abs=.003)
    assert pl.monthly(pl.matched(t, o), "limit")[1] > .01


def test_old_high_prices_and_early_days_are_not_used():
    base = pd.DataFrame([[19999.0, 20000.0]] * 3)
    days = pd.to_datetime(["2000-07-14", "2005-01-04", "2010-01-04"])
    assert pl.known_table(base, days).tolist() == [[False, False], [True, False], [True, True]]
