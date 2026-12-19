"""きっかけの検出、きっかけで動く2つの口座、Claude の判断の確認と採点。株価と出来高は作り物。"""

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from kabu import accounts, decisions, signals
from kabu.runner import new_sim, run_paper

CFG = {
    "account": {"initial_cash": 3_000_000, "lot_size": 100},
    "costs": {"commission_bps": 10, "slippage_bps": 10},
    "risk": {"max_positions": 5, "max_position_weight": 0.25, "max_drawdown_stop": 0.25},
    "data": {"benchmark": "1306"},
    "paper": {"state_dir": "state"},
    "strategies": {},
    "accounts": {"trigger": {"hold_days": 20}, "claude": {"decisions_dir": "decisions"}},
}
CODES = ["A", "B", "C", "D", "E", "F"]
THEMES = {"A": "ロボ", "B": "ロボ", "C": "ロボ", "D": "ロボ"}
JST = timezone(timedelta(hours=9))


def frames(n=320, seed=0):
    """ほぼ横ばいで小さく揺れる株価。出来高は一定（1,000円 × 100万株 = 10億円で、売買は厚い）。"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end="2026-12-11", periods=n)
    cols = ["1306"] + CODES
    closes = pd.DataFrame(1000 * np.cumprod(1 + rng.normal(0, 0.005, (n, len(cols))), axis=0), index=idx, columns=cols)
    opens = closes.shift(1).fillna(1000.0)                    # 始値は前日の終値
    volumes = pd.DataFrame(1_000_000.0, index=idx, columns=cols)
    return opens, closes, volumes


def jump(opens, closes, code, i, factor):
    """i 番目の日に、終値を factor 倍にする（それ以降もその水準が続く）。"""
    closes, opens = closes.copy(), opens.copy()
    closes.iloc[i:, closes.columns.get_loc(code)] *= factor
    opens.iloc[i + 1:, opens.columns.get_loc(code)] *= factor
    return opens, closes


# ---- きっかけ ----

def test_detects_large_move_and_heavy_volume_only():
    opens, closes, volumes = frames()
    day = closes.index[-1]
    assert signals.detect(closes, volumes, CODES, day) == []   # ふだんの揺れでは出ない
    _, c2 = jump(opens, closes, "A", len(closes) - 1, 1.06)
    v2 = volumes.copy()
    v2.loc[day, "B"] = 5_000_000
    got = {s["code"]: s for s in signals.detect(c2, v2, CODES, day)}
    assert set(got) == {"A", "B"}
    assert got["A"]["kinds"] == ["値動き"] and got["A"]["z"] > 3 and got["A"]["liquid"]
    assert got["B"]["kinds"] == ["出来高"] and got["B"]["volume_mult"] == pytest.approx(5.0)


def test_signals_ignore_later_days_and_thin_stocks_are_flagged():
    opens, closes, volumes = frames()
    i = len(closes) - 30
    _, c2 = jump(opens, closes, "A", i, 1.06)
    base = signals.detect(c2, volumes, CODES, closes.index[i])
    later, later_v = c2.copy(), volumes.copy()
    later.iloc[i + 1:] *= 1.5                                 # あとの日の株価と出来高を変えても、結果は同じ
    later_v.iloc[i + 1:] *= 9
    assert signals.detect(later, later_v, CODES, closes.index[i]) == base
    assert [s["code"] for s in base] == ["A"]
    thin = volumes * 0.1                                      # 売買代金が1億円
    assert signals.detect(c2, thin, CODES, closes.index[i])[0]["liquid"] is False
    assert signals.liquid(c2, thin, "A", closes.index[i]) is False and signals.liquid(c2, volumes, "A", closes.index[i])


def test_bulk_detection_matches_the_daily_one():
    """過去の検証で使うまとめ計算が、日々の検出と同じ結果になること。"""
    rng = np.random.default_rng(4)
    opens, closes, volumes = frames(n=260, seed=4)
    closes = closes * np.exp(rng.standard_t(3, closes.shape) * 0.004)        # ときどき大きく動く
    volumes = volumes * np.exp(rng.normal(0, 0.9, volumes.shape))
    closes.iloc[100:104, 2] = np.nan                                          # 値のない日
    volumes.iloc[150, 3] = 0
    for lag in (0, 1):
        find = signals.lookup(closes, volumes, lag=lag)
        hits = 0
        for i in range(lag + 3, len(closes)):
            a = signals.detect(closes, volumes, CODES, closes.index[i - lag])
            b = find(None, None, CODES, closes.index[i])
            assert [x["code"] for x in a] == [x["code"] for x in b]
            for x, y in zip(a, b):
                assert x["kinds"] == y["kinds"] and x["liquid"] == y["liquid"]
                for k in ("ret", "z", "volume_mult", "turnover", "close"):
                    assert (x[k] is None and y[k] is None) or x[k] == pytest.approx(y[k], rel=1e-9)
            hits += len(a)
        assert hits > 20


def test_market_state_weak_below_200_day_average():
    idx = pd.bdate_range(end="2026-12-11", periods=260)
    up = pd.Series(np.linspace(1000, 1300, 260), index=idx)
    assert signals.market_state(up, idx[-1])["weak"] is False
    assert signals.market_state(up[::-1].set_axis(idx), idx[-1])["weak"] is True
    assert signals.market_state(up.iloc[:50], idx[49])["weak"] is None


# ---- きっかけに機械的に従う ----

def test_trigger_account_buys_next_open_after_an_up_trigger_and_sells_after_holding():
    opens, closes, volumes = frames()
    i = len(closes) - 40
    opens, closes = jump(opens, closes, "A", i, 1.06)         # 上がったきっかけ
    opens, closes = jump(opens, closes, "B", i, 0.94)         # 下がったきっかけ（買わない）
    sim = new_sim(CFG)
    accounts.advance_trigger(sim, closes.index[i - 1:], opens, closes, volumes, CODES, hold_days=20)
    trades = sim.state["trades"]
    assert [(t["code"], t["side"]) for t in trades] == [("A", "buy"), ("A", "sell")]
    assert trades[0]["date"] == closes.index[i + 1].strftime("%Y-%m-%d")      # きっかけの次の営業日
    assert trades[0]["price"] == pytest.approx(opens.iloc[i + 1]["A"] * 1.001, rel=1e-6)
    assert trades[1]["date"] == closes.index[i + 22].strftime("%Y-%m-%d")     # 20営業日持って、その次の始値
    unit = opens.iloc[i + 1]["A"] * 1.001 * 1.001 * 100                      # 100株の値段（ずれと手数料込み）
    assert trades[0]["shares"] == int(3_000_000 * 0.20 // unit) * 100        # 300万円 × 20% で買える分


# ---- 判断の形式 ----

def good(date="2026-12-10", **over):
    buy = {"code": "A", "action": "buy", "trigger": "値動き", "what_happened": "上方修正を発表",
           "reason": "受注が増えている", "break_condition": "次の決算で受注が減る", "review_on": "2027-02-10",
           "sources": ["https://example.com/ir.pdf"]}
    buy.update(over)
    return {"date": date, "decisions": [buy, {"code": "B", "action": "skip", "reason": "理由を確かめられない"}]}


def test_validate_requires_reasons_sources_and_known_codes():
    assert decisions.validate(good(), "2026-12-10", CODES) == []
    assert decisions.validate(good(), "2026-12-11", CODES)                     # 日付が違う
    assert decisions.validate(good(sources=[]), "2026-12-10", CODES)           # 資料なしの買い
    assert decisions.validate(good(break_condition=" "), "2026-12-10", CODES)  # 崩れる条件なし
    assert decisions.validate(good(code="ZZZ"), "2026-12-10", CODES)           # 対象外
    assert decisions.validate(good(review_on="来月"), "2026-12-10", CODES)
    assert decisions.validate(good(action="short"), "2026-12-10", CODES)
    dup = good()
    dup["decisions"].append({"code": "A", "action": "skip", "reason": "x"})
    assert decisions.validate(dup, "2026-12-10", CODES)


def test_on_time_only_before_the_open():
    before = lambda p: datetime(2026, 12, 11, 8, 59, tzinfo=JST)
    after = lambda p: datetime(2026, 12, 11, 9, 0, tzinfo=JST)
    assert decisions.on_time("x.json", "2026-12-11", before)[0] is True
    assert decisions.on_time("x.json", "2026-12-11", after)[0] is False
    assert decisions.on_time("x.json", "2026-12-11", lambda p: None)[0] is False
    utc = lambda p: datetime(2026, 12, 10, 23, 30, tzinfo=timezone.utc)        # 日本時間では 8:30
    assert decisions.on_time("x.json", "2026-12-11", utc)[0] is True


# ---- Claude の判断に従う ----

def claude_run(tmp_path, docs: dict, opens, closes, volumes, start, committed=None, **kw):
    ddir = tmp_path / "decisions"
    ddir.mkdir(exist_ok=True)
    for date, doc in docs.items():
        (ddir / f"{date}.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    early = lambda p: datetime(2000, 1, 1, tzinfo=JST)
    sim = new_sim(CFG)
    accounts.advance_claude(sim, closes.index[start:], opens, closes, volumes, CODES, THEMES, "1306", ddir,
                            committed=committed or early, **kw)
    return sim


def test_claude_buy_fills_next_open_and_keeps_the_reason(tmp_path):
    opens, closes, volumes = frames()
    i = len(closes) - 10
    day = closes.index[i].strftime("%Y-%m-%d")
    sim = claude_run(tmp_path, {day: good(day)}, opens, closes, volumes, i - 1)
    t = sim.state["trades"]
    assert [(x["code"], x["side"], x["date"]) for x in t] == [("A", "buy", closes.index[i + 1].strftime("%Y-%m-%d"))]
    assert t[0]["price"] == pytest.approx(opens.iloc[i + 1]["A"] * 1.001, rel=1e-6)
    thesis = sim.state["theses"]["A"]
    assert thesis["break_condition"] == "次の決算で受注が減る" and thesis["decided_on"] == day
    assert sim.state["entries"]["A"] == closes.index[i + 1].strftime("%Y-%m-%d")
    assert "B" not in sim.state["positions"]                  # 見送りは何もしない


def test_claude_decisions_written_after_the_open_are_not_applied(tmp_path):
    opens, closes, volumes = frames()
    i = len(closes) - 10
    day = closes.index[i].strftime("%Y-%m-%d")
    late = lambda p: datetime.combine(closes.index[i + 1].date(), datetime.min.time(), JST).replace(hour=9, minute=5)
    sim = claude_run(tmp_path, {day: good(day)}, opens, closes, volumes, i - 1, committed=late)
    assert sim.state["trades"] == [] and any("取引開始より後" in x["what"] for x in sim.state["log"])
    sim = claude_run(tmp_path, {day: good(day, sources=[])}, opens, closes, volumes, i - 1)
    assert sim.state["trades"] == [] and any("形式の誤り" in x["what"] for x in sim.state["log"])


def test_claude_rules_gap_theme_cap_thin_and_weak_market(tmp_path):
    opens, closes, volumes = frames()
    i = len(closes) - 10
    day = closes.index[i].strftime("%Y-%m-%d")
    # 追いかけない：次の営業日の始値が7%以上高い
    o2 = opens.copy()
    o2.iloc[i + 1, o2.columns.get_loc("A")] = closes.iloc[i]["A"] * 1.08
    sim = claude_run(tmp_path, {day: good(day)}, o2, closes, volumes, i - 1)
    assert sim.state["trades"] == [] and any("追いかけない" in x["what"] for x in sim.state["log"])
    # 売買が薄い
    sim = claude_run(tmp_path, {day: good(day)}, opens, closes, volumes * 0.1, i - 1)
    assert sim.state["trades"] == [] and any("売買が薄い" in x["what"] for x in sim.state["log"])
    # 同じテーマは3つまで
    four = {"date": day, "decisions": [dict(good(day)["decisions"][0], code=c) for c in "ABCD"]}
    sim = claude_run(tmp_path, {day: four}, opens, closes, volumes, i - 1)
    assert sorted(sim.state["positions"]) == ["A", "B", "C"] and any("同じテーマ" in x["what"] for x in sim.state["log"])
    # 相場全体が弱い間は、金額を半分にする
    weak, strong = closes.copy(), closes.copy()
    weak["1306"] = np.linspace(2000, 1000, len(weak))
    strong["1306"] = np.linspace(1000, 2000, len(strong))
    sim = claude_run(tmp_path, {day: good(day)}, opens, weak, volumes, i - 1)
    full = claude_run(tmp_path, {day: good(day)}, opens, strong, volumes, i - 1)
    assert 0 < sim.state["positions"]["A"]["shares"] < full.state["positions"]["A"]["shares"]


def test_claude_sell_decision_and_safety_stop(tmp_path):
    opens, closes, volumes = frames()
    i = len(closes) - 12
    d0, d3 = (closes.index[k].strftime("%Y-%m-%d") for k in (i, i + 3))
    sell = {"date": d3, "decisions": [{"code": "A", "action": "sell", "reason": "崩れる条件に当たった"}]}
    sim = claude_run(tmp_path, {d0: good(d0), d3: sell}, opens, closes, volumes, i - 1)
    assert [(t["side"], t["date"]) for t in sim.state["trades"]] == [
        ("buy", closes.index[i + 1].strftime("%Y-%m-%d")), ("sell", closes.index[i + 4].strftime("%Y-%m-%d"))]
    assert sim.state["theses"] == {} and sim.state["entries"] == {}
    # 安全網：買ったあと12%下がって引けたら、次の営業日の始値で売る
    o2, c2 = jump(opens, closes, "A", i + 5, 0.88)
    (tmp_path / "decisions" / f"{d3}.json").unlink()
    sim = claude_run(tmp_path, {d0: good(d0)}, o2, c2, volumes, i - 1)
    assert [(t["side"], t["date"]) for t in sim.state["trades"]] == [
        ("buy", closes.index[i + 1].strftime("%Y-%m-%d")), ("sell", closes.index[i + 6].strftime("%Y-%m-%d"))]
    assert any("安全網" in x["what"] for x in sim.state["log"])


def test_claude_account_ignores_prices_after_the_day_it_processes(tmp_path):
    opens, closes, volumes = frames()
    i = len(closes) - 10
    day = closes.index[i].strftime("%Y-%m-%d")
    full = claude_run(tmp_path, {day: good(day)}, opens, closes, volumes, i - 1)
    k = i + 4
    part = claude_run(tmp_path, {day: good(day)}, opens.iloc[:k], closes.iloc[:k], volumes.iloc[:k], i - 1)
    assert part.state["history"] == full.state["history"][:len(part.state["history"])]


# ---- 日々の模擬売買への組み込み ----

def test_paper_runs_both_accounts_writes_signals_and_is_idempotent(tmp_path):
    opens, closes, volumes = frames()
    opens, closes = jump(opens, closes, "A", len(closes) - 2, 1.06)
    cfg = {**CFG, "paper": {"state_dir": str(tmp_path / "state")},
           "accounts": {"trigger": {"hold_days": 20}, "claude": {"decisions_dir": str(tmp_path / "decisions")}}}
    names = {c: f"銘柄{c}" for c in CODES}
    now = datetime(2026, 12, 10, 18, 0, tzinfo=JST)           # 最後から2番目の日まで確定
    early = lambda p: datetime(2000, 1, 1, tzinfo=JST)
    kw = dict(volumes=volumes, themes=THEMES, committed=early)
    first = run_paper(cfg, opens, closes, CODES, names, "合成", True, now=now, **kw)
    assert [s["name"] for s in first["strategies"]] == ["trigger", "claude"]
    assert first["benchmark_equal"]["label"].startswith("参考（対象の6銘柄") and first["benchmark_equal"]["history"]
    sig = first["signals"]
    assert sig["date"] == "2026-12-10" and [t["code"] for t in sig["triggers"]] == ["A"]
    assert sig["triggers"][0]["name"] == "銘柄A" and sig["triggers"][0]["theme"] == "ロボ"
    assert sig["claude_account"]["holdings"] == [] and sig["market"]["weak"] in (True, False)
    # きっかけを見て Claude が買いを書く → 次の日の実行で約定し、理由が保有に付く
    (tmp_path / "decisions").mkdir()
    (tmp_path / "decisions" / "2026-12-10.json").write_text(json.dumps(good("2026-12-10")), encoding="utf-8")
    nxt = datetime(2026, 12, 11, 18, 0, tzinfo=JST)
    second = run_paper(cfg, opens, closes, CODES, names, "合成", True, now=nxt, **kw)
    again = run_paper(cfg, opens, closes, CODES, names, "合成", True, now=nxt, **kw)
    assert json.dumps(second, sort_keys=True, default=str) == json.dumps(again, sort_keys=True, default=str)
    held = second["signals"]["claude_account"]["holdings"]
    assert [h["code"] for h in held] == ["A"] and held[0]["break_condition"] and held[0]["bought_on"] == "2026-12-11"
    trig = next(s for s in second["strategies"] if s["name"] == "trigger")
    assert [p["code"] for p in trig["positions"]] == ["A"]    # 機械的な口座も、同じきっかけで買っている


def test_score_compares_buys_and_skips_with_the_benchmark(tmp_path):
    opens, closes, volumes = frames()
    i = len(closes) - 30
    day = closes.index[i].strftime("%Y-%m-%d")
    (tmp_path / f"{day}.json").write_text(json.dumps(good(day)), encoding="utf-8")
    sc = decisions.score(tmp_path, opens, closes, "1306")
    buy = next(r for r in sc["rows"] if r["action"] == "buy")
    assert buy["r5"] == pytest.approx(closes.iloc[i + 5]["A"] / opens.iloc[i + 1]["A"] - 1)
    assert buy["x20"] == pytest.approx(closes.iloc[i + 20]["A"] / opens.iloc[i + 1]["A"]
                                       - closes.iloc[i + 20]["1306"] / opens.iloc[i + 1]["1306"])
    assert sc["summary"]["buy"]["n"] == 1 and sc["summary"]["skip"]["h5"]["n"] == 1
    assert "e5" not in buy                                    # 対象を渡さなければ、全銘柄との差は出さない
    wide = pd.concat([opens] + [opens[CODES].add_suffix(str(k)) for k in range(2)], axis=1)
    widec = pd.concat([closes] + [closes[CODES].add_suffix(str(k)) for k in range(2)], axis=1)
    uni = [c for c in wide.columns if c != "1306"]
    sc2 = decisions.score(tmp_path, wide, widec, "1306", universe=uni)
    b2 = next(r for r in sc2["rows"] if r["action"] == "buy")
    every = (widec.iloc[i + 5][uni] / wide.iloc[i + 1][uni] - 1).mean()
    assert b2["e5"] == pytest.approx(b2["r5"] - every) and sc2["summary"]["buy"]["h5"]["excess_equal"] is not None
    assert "見送る" in decisions.score_markdown(sc, {})
    # まだ日数がたっていない判断は、結果なしとして数える
    last = closes.index[-2].strftime("%Y-%m-%d")
    (tmp_path / f"{last}.json").write_text(json.dumps(good(last)), encoding="utf-8")
    assert decisions.score(tmp_path, opens, closes, "1306")["summary"]["buy"]["h5"]["n"] == 1


# ---- 採点：日ごとのまとめ、寄りまでの飛び、売ったあと、調べなかったきっかけ ----

def _scoring_setup(tmp_path):
    """4銘柄＋基準。判断の日は 2026-06-10 と 06-11。始値と終値を手で決めて、採点を手計算と照らす。"""
    import json
    idx = pd.bdate_range("2026-06-08", periods=40)
    codes = ["A", "B", "C", "D", "E"] + [f"U{i}" for i in range(10)] + ["1306"]
    closes = pd.DataFrame(100.0, index=idx, columns=codes)
    opens = pd.DataFrame(100.0, index=idx, columns=codes)
    d1 = idx.get_loc(pd.Timestamp("2026-06-10"))
    opens.iloc[d1 + 1, opens.columns.get_loc("A")] = 108.0           # 寄りで +8% 飛んだ（買えない）
    closes.iloc[d1 + 5:, closes.columns.get_loc("A")] = 118.8        # 始値 108 から +10%
    closes.iloc[d1 + 5:, closes.columns.get_loc("B")] = 104.0        # +4%
    closes.iloc[d1 + 5:, closes.columns.get_loc("C")] = 98.0         # -2%
    closes.iloc[d1 + 5:, closes.columns.get_loc("D")] = 95.0         # -5%（調べなかったきっかけ）
    closes.iloc[d1 + 6:, closes.columns.get_loc("E")] = 90.0         # 売ったあと -10%
    ddir, sdir = tmp_path / "decisions", tmp_path / "signals"
    ddir.mkdir(), sdir.mkdir()
    (ddir / "2026-06-10.json").write_text(json.dumps({"date": "2026-06-10", "decisions": [
        {"code": "A", "action": "buy"}, {"code": "B", "action": "skip"}, {"code": "C", "action": "skip"}]}))
    (sdir / "2026-06-10.json").write_text(json.dumps({"date": "2026-06-10", "triggers": [{"code": "A"}, {"code": "B"}, {"code": "D"}]}))
    (ddir / "2026-06-11.json").write_text(json.dumps({"date": "2026-06-11", "technical_table": {"seen": True, "asof": "2026-06-11", "codes": ["B"]},
                                                      "decisions": [{"code": "B", "action": "skip"}, {"code": "E", "action": "sell"}]}))
    universe = [c for c in codes if c != "1306"]
    return ddir, sdir, opens, closes, universe


def test_scoring_reports_selection_skill_per_day_and_separates_cash(tmp_path):
    ddir, sdir, opens, closes, universe = _scoring_setup(tmp_path)
    sc = decisions.score(ddir, opens, closes, "1306", horizons=(5,), universe=universe, signals_dir=sdir, gap_limit=0.07)
    day = sc["by_day"][0]
    assert (day["date"], day["n"], day["k"], day["seen_table"]) == ("2026-06-10", 3, 1, None)
    v = day["h5"]
    a = (0.10 + 0.04 - 0.02) / 3
    assert abs(v["all"] - a) < 1e-12 and abs(v["bought"] - 0.10) < 1e-12
    assert abs(v["selection"] - (0.10 - a)) < 1e-12                          # 選ぶ力 B − A
    assert abs(v["selection_part"] - (0.10 - a) / 3) < 1e-12                 # (K/N)(B − A)
    assert abs(v["cash_part"] - (1 / 3 - 1) * a) < 1e-12                     # (K/N − 1)A
    assert abs(v["selection_part"] + v["cash_part"] - (0.10 / 3 - a)) < 1e-12  # 2つを足すと、資金全体の差（Σ買ったr/N − A）
    assert abs(v["buy_minus_skip"] - (0.10 - 0.01)) < 1e-12
    second = sc["by_day"][1]
    assert second["n"] == 1 and second["k"] == 0 and second["seen_table"] is True and "selection" not in second["h5"]
    assert sc["days"]["h5"]["selection"]["days"] == 1 and sc["days"]["h5"]["selection"]["t"] is None


def test_scoring_reports_gap_chased_buys_sells_and_unexamined_triggers(tmp_path):
    ddir, sdir, opens, closes, universe = _scoring_setup(tmp_path)
    sc = decisions.score(ddir, opens, closes, "1306", horizons=(5,), universe=universe, signals_dir=sdir, gap_limit=0.07)
    buy = [r for r in sc["rows"] if r["action"] == "buy"][0]
    assert abs(buy["gap"] - 0.08) < 1e-12 and buy["chased"] is True and sc["extra"]["chased"] == 1
    assert [r["code"] for r in sc["unexamined"]] == ["D"] and abs(sc["unexamined"][0]["r5"] + 0.05) < 1e-12
    assert sc["extra"]["unexamined"]["h5"]["done"] == 1 and sc["extra"]["examined"]["h5"]["n"] == 4
    sell = sc["sells"][0]
    assert (sell["code"], sell["action"]) == ("E", "sell") and abs(sell["r5"] + 0.10) < 1e-12
    assert sc["extra"]["sell"]["h5"]["excess_equal"] < 0
    assert sc["extra"]["by_table"]["seen"]["skip"]["h5"]["n"] == 1 and sc["extra"]["by_table"]["before"]["skip"]["h5"]["n"] == 2
    assert sc["summary"]["buy"]["n"] == 1 and sc["summary"]["skip"]["n"] == 3   # 売りは、買い・見送りの件数に入れない
    md = decisions.score_markdown(sc, {})
    for text in ("日ごとのまとめ（選ぶ力）", "現金で持ったぶん", "寄りまでの飛び", "調べなかった", "テクニカルの状態の表を見た判断"):
        assert text in md


def test_scoring_waits_until_every_candidate_of_the_day_has_a_result(tmp_path):
    ddir, sdir, opens, closes, universe = _scoring_setup(tmp_path)
    cut = closes.index[closes.index.get_loc(pd.Timestamp("2026-06-10")) + 3]    # まだ5営業日たっていない
    sc = decisions.score(ddir, opens[opens.index <= cut], closes[closes.index <= cut], "1306", horizons=(5,), universe=universe)
    assert all("h5" not in d for d in sc["by_day"]) and sc["days"]["h5"]["selection"]["days"] == 0
    assert "| 2026-06-10 | 3 | 1 | – | – | – | – | – |" in decisions.score_markdown(sc, {})


def test_scoring_splits_by_trend_view_and_ignores_unknown_values(tmp_path):
    """トレンドの見立て（trend.view）ごとに分ける。決めた4つ以外の値は「書いていない」に入れる（判断そのものは無効にしない）。"""
    ddir, sdir, opens, closes, universe = _scoring_setup(tmp_path)
    (ddir / "2026-06-10.json").write_text(json.dumps({"date": "2026-06-10", "decisions": [
        {"code": "A", "action": "buy", "trend": {"view": "上昇", "basis": "中期の支持線の上"}},
        {"code": "B", "action": "skip", "trend": {"view": "下降"}},
        {"code": "C", "action": "skip", "trend": {"view": "強気"}}]}))                     # 決めた値ではない
    sc = decisions.score(ddir, opens, closes, "1306", horizons=(5,), universe=universe, signals_dir=sdir, gap_limit=0.07)
    bt = sc["extra"]["by_trend"]
    assert bt["上昇"]["buy"]["h5"]["n"] == 1 and bt["下降"]["skip"]["h5"]["n"] == 1
    assert bt["None"]["skip"]["h5"]["n"] == 2                                              # C（決めた値でない）と、翌日の B（書いていない）
    row = next(r for r in sc["rows"] if r["code"] == "A")
    assert abs(bt["上昇"]["buy"]["h5"]["excess_equal"] - row["e5"]) < 1e-12
    doc = {"date": "2026-06-10", "decisions": [{"code": "B", "action": "skip", "reason": "理由", "trend": {"view": "強気"}}]}
    assert decisions.validate(doc, "2026-06-10", universe) == []                           # 見立ての書き方で、判断を無効にしない
    text = decisions.score_markdown(sc, {})
    assert "トレンドの見立てごと" in text and "| 上昇 | " in text


# ---- テクニカルの候補から Claude が選ぶ口座（2026-12-19〜） ----

def test_hold_days_sells_without_a_decision(tmp_path):
    """hold_days を渡した口座は、買ってからその営業日数で、判断がなくても売る。渡さない口座（これまでの口座）は売らない。"""
    opens, closes, volumes = frames()
    i = len(closes) - 12
    day = closes.index[i].strftime("%Y-%m-%d")
    sim = claude_run(tmp_path, {day: good(day)}, opens, closes, volumes, i - 1, hold_days=5)
    t = [(x["code"], x["side"], x["date"]) for x in sim.state["trades"]]
    bought = closes.index[i + 1]
    assert t == [("A", "buy", bought.strftime("%Y-%m-%d")), ("A", "sell", closes.index[i + 7].strftime("%Y-%m-%d"))]   # 買った日の5営業日あとに決まり、次の営業日に売る
    assert any("5営業日を持ったので" in x["what"] for x in sim.state["log"])
    keep = claude_run(tmp_path, {day: good(day)}, opens, closes, volumes, i - 1)
    assert [x["side"] for x in keep.state["trades"]] == ["buy"]


def test_paper_writes_technical_candidates_for_the_new_account(tmp_path):
    """毎日の実行が、テクニカルの候補と材料を出す。これまでの口座の材料（signals）は変わらない。"""
    opens, closes, volumes = frames()
    last = len(closes) - 2
    opens, closes = jump(opens, closes, "B", last, 1.04)                 # B が、最後から2番目の日に大きく上がる（線や平均を上に抜ける）
    base_cfg = {**CFG, "paper": {"state_dir": str(tmp_path / "s1")},
                "accounts": {"trigger": {"hold_days": 20}, "claude": {"decisions_dir": str(tmp_path / "decisions")}}}
    cfg = {**CFG, "paper": {"state_dir": str(tmp_path / "s2")},
           "accounts": {**base_cfg["accounts"], "claude_tech": {"decisions_dir": str(tmp_path / "decisions_tech"), "hold_days": 20, "seed": "t"}}}
    names = {c: f"銘柄{c}" for c in CODES}
    now = datetime(2026, 12, 10, 18, 0, tzinfo=JST)
    kw = dict(volumes=volumes, themes=THEMES, committed=lambda p: datetime(2000, 1, 1, tzinfo=JST))
    before = run_paper(base_cfg, opens, closes, CODES, names, "合成", True, now=now, **kw)
    after = run_paper(cfg, opens, closes, CODES, names, "合成", True, now=now, **kw)
    assert "signals_tech" not in before and after["signals"] == before["signals"]
    assert [s["name"] for s in after["strategies"]] == ["trigger", "claude", "claude_tech"]
    tech = after["signals_tech"]
    assert tech["date"] == "2026-12-10" and "B" in [c["code"] for c in tech["candidates"]]
    b = next(c for c in tech["candidates"] if c["code"] == "B")
    from research.replay import screen
    assert b["signals"] and set(b["signals"]) <= set(screen.SIGNALS) and b["name"] == "銘柄B"
    assert "### B 銘柄B" in tech["materials_md"] and tech["account"]["holdings"] == []
    assert tech["rules"]["hold_days"] == 20 and "seed" not in tech["rules"]


def test_rank_check_for_the_technical_account():
    doc = {"rank": ["B", "A"], "decisions": [{"code": "A", "action": "skip"}, {"code": "B", "action": "buy"}]}
    assert decisions.check_rank(doc, ["A", "B"]) == []
    assert decisions.check_rank({**doc, "rank": ["B"]}, ["A", "B"])                        # 順位が全部そろっていない
    assert decisions.check_rank({"rank": ["B", "A"], "decisions": [{"code": "B", "action": "buy"}]}, ["A", "B"])   # 判断に出ていない候補がある
    assert decisions.check_rank({"decisions": []}, []) and decisions.check_rank({"rank": [], "decisions": []}, []) == []
