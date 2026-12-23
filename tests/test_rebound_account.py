"""急落リバウンドの口座（提案011）。株価は作り物。"""

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from kabu import rebound
from kabu.runner import new_sim, run_paper
from research.verification import rebound as study

JST = timezone(timedelta(hours=9))
CODES = [f"{k:04d}" for k in range(1001, 1025)]
CFG = {"account": {"initial_cash": 3_000_000, "lot_size": 100}, "costs": {"commission_bps": 10, "slippage_bps": 10},
       "risk": {"max_positions": 5, "max_position_weight": 0.25, "max_drawdown_stop": 0.25}, "data": {"benchmark": "1306"}, "strategies": {}}
EARLY = lambda p: datetime(2000, 1, 1, tzinfo=JST)
N, FALL = 400, 300


def market(back=20, seed=3):
    """FALL の日までの5営業日で、市場が20%下げる（全銘柄が外の原因で急落）。1024 だけは、その前に自分の都合で25%下げる。back 日かけて元に戻る。"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end="2026-12-11", periods=N)
    m = rng.normal(0, 0.008, N)
    m[FALL - 4:FALL + 1] = 0.8 ** 0.2 - 1
    m[FALL + 1:FALL + 1 + back] = 1.3 ** (1 / back) - 1
    m[FALL + 1 + back:] = rng.normal(0, 0.002, N - FALL - 1 - back)
    R = m[:, None] + rng.normal(0, 0.004, (N, len(CODES)))
    R[FALL - 4:FALL + 1, -1] = -0.004
    R[FALL - 34:FALL - 29, -1] = 0.75 ** 0.2 - 1
    C = pd.DataFrame(1000 * np.cumprod(1 + R, axis=0), index=idx, columns=CODES)
    index = pd.Series(30000 * np.cumprod(1 + m), index=idx)
    C["1306"] = index / 10
    O = C.shift(1).fillna(1000.0)
    return O, C, pd.DataFrame(2e6, index=idx, columns=C.columns), index


def day(C, i):
    return C.index[i].strftime("%Y-%m-%d")


def buy(code, ratio=1.0, **kw):
    return {"code": code, "action": "buy", "what_happened": "関税の発表で市場全体が下げた", "sources": ["https://example.com/a"], "reason": "会社の利益に影響しない",
            "break_condition": "下方修正", "review_on": "2026-12-31", "target_ratio": ratio, "forecast_checked": True, **kw}


def write(d, date, items, outside=()):
    d.mkdir(parents=True, exist_ok=True)
    done = {x["code"] for x in items}
    rest = [{"code": c, "action": "skip", "reason": "枠がない", "skip_type": "枠がない"} for c in outside if c not in done]
    (d / f"{date}.json").write_text(json.dumps({"date": date, "decisions": items + rest}), encoding="utf-8")


def outside(found, date):
    return [r["code"] for r in found[date] if r["cause"] == "ext"]


def run(tmp_path, O, C, V, found, first=FALL, last=N, sim=None, **kw):
    sim = sim or new_sim(CFG)
    rebound.advance(sim, C.index[first:last], O, C, V, CODES, found, tmp_path / "d", committed=kw.pop("committed", EARLY), **kw)
    return sim


def test_rules_are_the_ones_that_were_tested():
    """検証（F-039・F-040）と口座で決まりがずれないように、値を留めておく。変えるときは、別の口座として足す。"""
    assert (study.PRE, study.LOOK, study.PEERS, study.BLACKOUT, study.ROOM) == (5, 250, 5, 20, 0.05)
    assert study.CHOSEN == (-0.15, "A", "full60") == (rebound.DEPTH, "A", f"full{rebound.HOLD_DAYS}") and rebound.ROOM == study.ROOM


def test_find_splits_causes_and_does_not_look_ahead():
    O, C, V, M = market()
    found = rebound.find(C, M, CODES)
    when = [d for d in found if outside(found, d)]
    assert when and all(day(C, FALL - 4) <= d <= day(C, FALL) for d in when) and sum(len(outside(found, d)) for d in when) >= 20
    own = [r for rows in found.values() for r in rows if r["code"] == "1024"]
    assert own and own[0]["cause"] == "own"
    shares = [r["share"] for r in found[when[0]]]
    assert shares == sorted(shares, reverse=True)
    for d in found:                                                       # その日までの株価だけで計算しても、同じ答え
        upto = C[C.index <= d]
        assert rebound.find(upto, M[M.index <= d], CODES)[d] == found[d]
    assert rebound.find(C, None, CODES) == {}                             # 日経平均が取れなければ、何も出さない


def test_account_matches_the_tested_trades(tmp_path):
    """口座の売買の日と損益が、検証のコードの売買と一致する。"""
    O, C, V, M = market()
    found = rebound.find(C, M, CODES)
    d = max(found, key=lambda x: len(outside(found, x)))
    i, picks = C.index.get_loc(pd.Timestamp(d)), outside(found, d)[:5]
    write(tmp_path / "d", d, [buy(c) for c in picks], outside(found, d))
    sim = run(tmp_path, O, C, V, found, first=i)
    cost = (1 + .001) * (1 + .001) - 1
    for c in picks:
        ref = study.trades(C[CODES].to_numpy(), O[CODES].to_numpy(), C.index, [(i, CODES.index(c), "ext")], "A", "full60", cost).iloc[0]
        b, s = [t for t in sim.state["trades"] if t["code"] == c]
        assert (b["date"], s["date"]) == (day(C, i + 1), day(C, i + ref["held"] + 1))
        assert s["price"] * .999 / (b["price"] * 1.001) - 1 == pytest.approx(ref["ret"], abs=1e-4)
    row = next(r for r in rebound.score(tmp_path / "d", found, O, C, "1306", d, cost) if r["code"] == picks[0] and r["date"] == d)
    ref = study.trades(C[CODES].to_numpy(), O[CODES].to_numpy(), C.index, [(i, CODES.index(picks[0]), "ext")], "A", "full60", cost).iloc[0]
    assert row["done"] and row["ret"] == pytest.approx(ref["ret"]) and row["days"] == ref["held"] and row["action"] == "buy"


def test_resume_gives_the_same_state(tmp_path):
    O, C, V, M = market()
    found = rebound.find(C, M, CODES)
    d = max(found, key=lambda x: len(outside(found, x)))
    i = C.index.get_loc(pd.Timestamp(d))
    write(tmp_path / "d", d, [buy(c) for c in outside(found, d)[:3]], outside(found, d))
    whole = run(tmp_path, O, C, V, found, first=i)
    sim = None
    for k in range(i, N):                                                 # 1日ずつ、その日までの株価だけで進め、毎回保存して読み直す
        c = C.iloc[:k + 1]
        sim = run(tmp_path, O.iloc[:k + 1], c, V, rebound.find(c, M.iloc[:k + 1], CODES) if k < i + 2 else found, first=k, last=k + 1, sim=sim)
        sim = new_sim(CFG, json.loads(json.dumps(sim.state)))
    assert sim.state == json.loads(json.dumps(whole.state)) and len(whole.state["trades"]) == 6


def test_exits_lower_target_time_limit_and_claude_sell(tmp_path):
    O, C, V, M = market(back=75)                                          # 60営業日では戻らない
    found = rebound.find(C, M, CODES)
    d = max(found, key=lambda x: len(outside(found, x)))
    i, (a, b, c) = C.index.get_loc(pd.Timestamp(d)), outside(found, d)[:3]
    write(tmp_path / "d", d, [buy(a), buy(b, ratio=0.9), buy(c)], outside(found, d))
    write(tmp_path / "d", day(C, i + 4), [{"code": c, "action": "sell", "reason": "下方修正が出た"}])
    log = run(tmp_path, O, C, V, found, first=i).state
    sold = {t["code"]: t["date"] for t in log["trades"] if t["side"] == "sell"}
    assert sold[c] == day(C, i + 5) and sold[a] == day(C, i + 61)
    goal = rebound.target(C, b, d, 0.9)
    first = next(k for k in range(i + 1, N) if C[b].iloc[k] >= goal)
    assert sold[b] == day(C, first + 1) and sold[b] < sold[a]


def test_no_stop_loss_and_bad_decisions_are_not_applied(tmp_path):
    O, C, V, M = market(back=75)
    found = rebound.find(C, M, CODES)
    d = max(found, key=lambda x: len(outside(found, x)))
    i, pool = C.index.get_loc(pd.Timestamp(d)), outside(found, d)
    C2, O2 = C.copy(), O.copy()
    C2.iloc[i + 3:, C2.columns.get_loc(pool[0])] *= 0.8                   # 買ったあとに、さらに20%下がる
    O2.iloc[i + 4:, O2.columns.get_loc(pool[0])] *= 0.8
    write(tmp_path / "d", d, [buy(pool[0])], pool)
    assert pool[0] in run(tmp_path, O2, C2, V, found, first=i, last=i + 30).state["positions"]
    late = run(tmp_path, O, C, V, found, first=i, last=i + 5, committed=lambda p: datetime(2030, 1, 1, tzinfo=JST))
    assert not late.state["trades"] and "取引開始より後" in late.state["log"][0]["what"]
    write(tmp_path / "d", d, [buy("1024")], pool)                         # 外の原因の候補ではない
    bad = run(tmp_path, O, C, V, found, first=i, last=i + 5)
    assert not bad.state["trades"] and "適用しない" in bad.state["log"][0]["what"]


def test_recorded_candidates_are_used_when_the_index_is_missing_later(tmp_path):
    O, C, V, M = market()
    found = rebound.find(C, M, CODES)
    d = max(found, key=lambda x: len(outside(found, x)))
    i, pool = C.index.get_loc(pd.Timestamp(d)), outside(found, d)
    write(tmp_path / "d", d, [buy(pool[0])], pool)
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / f"{d}.json").write_text(json.dumps({"candidates": found[d]}), encoding="utf-8")
    assert pool[0] in run(tmp_path, O, C, V, {}, first=i, last=i + 2, signals_dir=tmp_path / "s").state["positions"]


def test_check_messages():
    cand = [{"code": "A", "cause": "ext"}, {"code": "B", "cause": "ext"}, {"code": "C", "cause": "own"}]
    skip = {"code": "B", "action": "skip", "reason": "x", "skip_type": "会社の悪い発表"}
    assert rebound.check({"decisions": [buy("A"), skip]}, cand, []) == []
    for bad in ([buy("A")], [buy("A"), {**skip, "skip_type": "なんとなく"}], [buy("A", ratio=1.2), skip], [buy("A", forecast_checked=None), skip], [buy("A"), skip, buy("C")]):
        assert rebound.check({"decisions": bad}, cand, [])
    assert "hold も sell も" in rebound.check({"decisions": [buy("A"), skip]}, cand, ["D"])[0]


def test_paper_adds_the_account_without_touching_the_others(tmp_path):
    O, C, V, M = market()
    others = {"trigger": {"hold_days": 20}, "claude": {"decisions_dir": str(tmp_path / "decisions")}}
    cfg = lambda s, acc: {**CFG, "paper": {"state_dir": str(tmp_path / s)}, "accounts": acc}
    kw = dict(volumes=V, themes={}, committed=EARLY, now=datetime(2026, 12, 11, 18, 0, tzinfo=JST))
    names = {c: c for c in CODES}
    before = run_paper(cfg("s1", others), O, C, CODES, names, "合成", True, **kw)
    acc = {**others, "claude_rebound": {"decisions_dir": str(tmp_path / "d"), "signals_dir": str(tmp_path / "s"), "hold_days": 60}}
    after = run_paper(cfg("s2", acc), O, C, CODES, names, "合成", True, index=M, **kw)
    assert after["strategies"][:2] == before["strategies"] and after["signals"] == before["signals"]
    for n in ("trigger", "claude"):
        assert (tmp_path / "s1" / f"{n}.json").read_text() == (tmp_path / "s2" / f"{n}.json").read_text()
    new = after["strategies"][2]
    assert new["name"] == "claude_rebound" and new["history"] == [["2026-12-11", 3_000_000.0, 3_000_000.0]]
    assert after["signals_rebound"]["index_ready"] and after["signals_rebound"]["candidates"] == [] and "まだ急落は起きていない" in after["rebound_score_md"]
    gone = run_paper(cfg("s3", acc), O, C, CODES, names, "合成", True, index=None, **kw)["signals_rebound"]
    assert not gone["index_ready"] and "取れなかった" in gone["note"]


def test_document_and_score_text(tmp_path):
    O, C, V, M = market()
    found = rebound.find(C, M, CODES)
    d = max(found, key=lambda x: len(outside(found, x)))
    i, pool = C.index.get_loc(pd.Timestamp(d)), outside(found, d)
    write(tmp_path / "d", d, [buy(pool[0])], pool)
    sim = run(tmp_path, O, C, V, found, first=i, last=i + 3)
    c = C.iloc[:i + 3]
    hold = [{"code": pool[0], "close": 1.0}]
    doc = rebound.document(c, V, found, M, sim.state, {}, {}, hold)
    h = doc["account"]["holdings"][0]
    assert h["target"] == round(C[pool[0]].iloc[i - 5], 1) and h["days_left"] == 58 and json.dumps(doc)
    today = rebound.document(C.iloc[:i + 1], V, found, M, None, {}, {}, [])
    assert [x["code"] for x in today["candidates"]] == [r["code"] for r in found[d]] and today["mechanical"] == pool[:5] and all(x["liquid"] for x in today["candidates"])
    text = rebound.score_markdown(rebound.score(tmp_path / "d", found, O, C, "1306", day(C, 0), 0.002), {}, C.index, day(C, 0))
    assert "| Claude が買うと決めた | 1 | 1 |" in text and "別々の急落の時期：1。" in text
