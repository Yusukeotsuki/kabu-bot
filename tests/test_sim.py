import copy
import json
import math

import pandas as pd
import pytest

from kabu import data
from kabu.metrics import compute_metrics
from kabu.runner import new_sim, run_backtest, run_dates, run_paper
from kabu.sim import Costs, Risk, Simulator
from kabu.strategies import LowVol, Momentum, Reversal, Strategy, TrendMomentum

CFG = {
    "account": {"initial_cash": 1_500_000, "lot_size": 100},
    "costs": {"commission_bps": 10, "slippage_bps": 10},
    "risk": {"max_positions": 5, "max_position_weight": 0.25, "max_drawdown_stop": 0.25},
    "data": {"benchmark": "1306"},
    "paper": {"state_dir": "state"},
    "strategies": {
        "momentum": {"lookback": 126, "skip": 21, "rebalance": "monthly"},
        "reversal": {"lookback": 5, "rebalance": "weekly"},
        "lowvol": {"lookback": 60, "rebalance": "monthly"},
        "trend_momentum": {"lookback": 126, "skip": 21, "trend_window": 200, "rebalance": "monthly"},
    },
}
CODES = [str(1000 + i) for i in range(40)]


@pytest.fixture(scope="module")
def market():
    opens, closes = data.make_synthetic(CODES, "1306", n_days=700, seed=3)
    return opens, closes


def sim(cash=1_000_000, lot=100, comm=10, slip=10, n=5, stop=0.25):
    return Simulator(cash, lot, Costs(comm, slip), Risk(n, 0.25, stop))


def test_order_fills_next_day_at_open_not_same_day():
    s = sim()
    s.step("2026-01-05", {"A": 1000}, {"A": 1000}, ranked=["A"])
    assert s.state["positions"] == {}                 # 決めた当日は約定しない
    assert s.state["pending_buys"][0][0] == "A"
    s.step("2026-01-06", {"A": 1100}, {"A": 1200}, ranked=None)
    pos = s.state["positions"]["A"]
    unit = 1100 * 1.001 * 1.001                       # 翌日の始値にずれと手数料を上乗せ
    assert pos["avg_cost"] == pytest.approx(unit)
    assert pos["shares"] == math.floor(200_000 / (unit * 100)) * 100 == 100


def test_lot_rounding_and_unaffordable_names_are_skipped():
    s = sim()
    # 目標額は 100万円 × 20% = 20万円。5,000円の銘柄は100株で50万円なので買えない
    s.step("2026-01-05", {}, {"EXP": 5000, "OK": 900}, ranked=["EXP", "OK"])
    assert [c for c, _ in s.state["pending_buys"]] == ["OK"]
    s.step("2026-01-06", {"OK": 900}, {"OK": 900})
    assert s.state["positions"]["OK"]["shares"] % 100 == 0


def test_cash_never_negative_and_costs_reduce_equity():
    s = sim()
    s.step("2026-01-05", {}, {c: 1000 for c in "ABCDE"}, ranked=list("ABCDE"))
    eq = s.step("2026-01-06", {c: 1000 for c in "ABCDE"}, {c: 1000 for c in "ABCDE"})
    assert s.state["cash"] >= 0
    assert eq < 1_000_000                              # 値動きゼロでもコスト分は減る
    assert s.state["costs_paid"] == pytest.approx(1_000_000 - eq)


def test_sell_then_pnl_and_roundtrip_cost():
    s = sim()
    s.step("2026-01-05", {}, {"A": 1000}, ranked=["A"])
    s.step("2026-01-06", {"A": 1000}, {"A": 1000}, ranked=[])     # 空の順位表 = 全部売る
    assert s.state["pending_sells"] == ["A"]
    s.step("2026-01-07", {"A": 1000}, {"A": 1000})
    assert s.state["positions"] == {}
    sell = s.state["trades"][-1]
    assert sell["side"] == "sell" and sell["pnl"] < 0              # 往復コストの分だけ損
    assert s.state["cash"] == pytest.approx(1_000_000 + sell["pnl"])


def test_missing_price_keeps_sell_pending_and_cancels_buy():
    s = sim()
    s.step("2026-01-05", {}, {"A": 1000}, ranked=["A"])
    s.step("2026-01-06", {"A": float("nan")}, {"A": float("nan")})
    assert s.state["positions"] == {} and s.state["pending_buys"] == []
    s.step("2026-01-07", {}, {"A": 1000}, ranked=["A"])
    s.step("2026-01-08", {"A": 1000}, {"A": 1000}, ranked=[])
    s.step("2026-01-09", {}, {})                                    # 値段なし → 売りは持ち越し
    assert "A" in s.state["positions"] and s.state["pending_sells"] == ["A"]
    s.step("2026-01-13", {"A": 990}, {"A": 990})
    assert s.state["positions"] == {}


def test_drawdown_stop_liquidates_and_halts():
    s = sim(stop=0.10)
    s.step("2026-01-05", {}, {c: 1000 for c in "ABCDE"}, ranked=list("ABCDE"))
    s.step("2026-01-06", {c: 1000 for c in "ABCDE"}, {c: 1000 for c in "ABCDE"})
    s.step("2026-01-07", {}, {c: 800 for c in "ABCDE"}, ranked=list("ABCDE"))   # 約20%下落
    assert s.halted and s.state["pending_buys"] == []
    s.step("2026-01-08", {c: 800 for c in "ABCDE"}, {c: 800 for c in "ABCDE"}, ranked=list("ABCDE"))
    assert s.state["positions"] == {} and s.state["pending_buys"] == []        # 停止後は買わない


def test_same_date_cannot_be_processed_twice():
    s = sim()
    s.step("2026-01-05", {}, {})
    with pytest.raises(ValueError):
        s.step("2026-01-05", {}, {})


def test_rebalance_calendar():
    m, w = Strategy(rebalance="monthly"), Strategy(rebalance="weekly")
    assert m.is_rebalance_day(None, "2026-01-05")
    assert not m.is_rebalance_day("2026-01-05", "2026-01-06")
    assert m.is_rebalance_day("2026-01-30", "2026-02-02")
    assert not w.is_rebalance_day("2026-01-05", "2026-01-09")
    assert w.is_rebalance_day("2026-01-09", "2026-01-13")


def test_strategy_rankings_use_expected_direction():
    idx = pd.bdate_range("2025-01-01", periods=220)
    up = pd.Series([100 * 1.002 ** i for i in range(220)], index=idx)
    down = pd.Series([100 * 0.998 ** i for i in range(220)], index=idx)
    flat = pd.Series([100 + (i % 2) * 0.01 for i in range(220)], index=idx)
    closes = pd.DataFrame({"UP": up, "DOWN": down, "FLAT": flat})
    assert Momentum(lookback=126, skip=21).rank(closes, up)[0] == "UP"
    assert Reversal(lookback=5).rank(closes, up)[0] == "DOWN"
    wobble = pd.Series([1 + 0.02 * (i % 2) for i in range(220)], index=idx)
    noisy = pd.DataFrame({"UP": up * wobble, "DOWN": down * wobble, "FLAT": flat})
    assert LowVol(lookback=60).rank(noisy, up)[0] == "FLAT"
    assert TrendMomentum(lookback=126, skip=21, trend_window=200).rank(closes, down) == []
    assert TrendMomentum(lookback=126, skip=21, trend_window=200).rank(closes, up)[0] == "UP"


def test_no_lookahead_future_prices_do_not_change_past_results(market):
    """ある日以降の株価を書き換えても、その日までの結果は1円も変わらない。"""
    opens, closes = market
    cut = 500
    opens2, closes2 = opens.copy(), closes.copy()
    opens2.iloc[cut + 1:] *= 3.0
    closes2.iloc[cut + 1:] *= 0.2
    st = Momentum(lookback=126, skip=21)
    a, b = new_sim(CFG), new_sim(CFG)
    run_dates(a, st, opens, closes, CODES, "1306", closes.index[200:])
    run_dates(b, st, opens2, closes2, CODES, "1306", closes.index[200:])
    n = cut - 200 + 1
    assert a.state["history"][:n] == b.state["history"][:n]


def test_chunked_run_with_saved_state_equals_single_run(market):
    """途中で状態を保存して再開しても、一括で実行した結果と完全に一致する。"""
    opens, closes = market
    for st in (Momentum(lookback=126, skip=21), Reversal(lookback=5)):
        one = new_sim(CFG)
        run_dates(one, st, opens, closes, CODES, "1306", closes.index[200:])
        part = new_sim(CFG)
        run_dates(part, st, opens, closes, CODES, "1306", closes.index[200:450])
        resumed = new_sim(CFG, json.loads(json.dumps(part.state)))
        run_dates(resumed, st, opens, closes, CODES, "1306", closes.index[450:])
        assert resumed.state == one.state


def test_backtest_result_shape_and_invariants(market):
    opens, closes = market
    res = run_backtest(CFG, opens, closes, CODES, {}, "合成", True)
    assert [s["name"] for s in res["strategies"]] == list(CFG["strategies"])
    for s in res["strategies"]:
        assert len(s["history"]) == len(res["benchmark"]["history"])
        assert all(h[2] >= -1e-6 for h in s["history"])            # 現金は常に0以上
        assert s["metrics"]["n_trades"] > 0
    assert res["benchmark"]["history"][0][1] == pytest.approx(1_500_000)


def test_paper_is_idempotent_and_advances(market, tmp_path):
    opens, closes = market
    cfg = copy.deepcopy(CFG)
    cfg["paper"]["state_dir"] = str(tmp_path / "state")
    r1 = run_paper(cfg, opens.iloc[:650], closes.iloc[:650], CODES, {}, "合成", True)
    assert all(len(s["history"]) == 1 for s in r1["strategies"])     # 初回は最新日だけ
    r2 = run_paper(cfg, opens.iloc[:650], closes.iloc[:650], CODES, {}, "合成", True)
    assert [s["history"] for s in r2["strategies"]] == [s["history"] for s in r1["strategies"]]
    r3 = run_paper(cfg, opens.iloc[:660], closes.iloc[:660], CODES, {}, "合成", True)
    assert all(len(s["history"]) == 11 for s in r3["strategies"])
    assert any(s["positions"] for s in r3["strategies"])


def test_metrics_known_values():
    hist = [[f"2025-01-{d:02d}", v, 0] for d, v in zip(range(1, 31), [100 + i for i in range(30)])]
    hist[10][1] = 90                                                 # 一時的な下落
    m = compute_metrics(hist, [{"side": "sell", "pnl": 5}, {"side": "sell", "pnl": -1},
                               {"side": "buy", "pnl": None}], 3.0, 100)
    assert m["total_return"] == pytest.approx(0.29)
    assert m["max_drawdown"] == pytest.approx(1 - 90 / 109)
    assert m["win_rate"] == pytest.approx(0.5) and m["n_trades"] == 3 and m["n_closed"] == 2


def test_yfinance_frame_is_parsed_into_code_columns(monkeypatch):
    """yfinanceが返す表（列が2段、時刻つき日付）を、銘柄コードの列に直せること。"""
    import sys
    import types

    import numpy as np

    idx = pd.date_range("2026-12-01", periods=3, tz="Asia/Tokyo")

    def fake_download(tickers, **kw):
        cols = pd.MultiIndex.from_product([["Close", "Open", "Volume"], tickers],
                                          names=["Price", "Ticker"])
        df = pd.DataFrame(np.arange(len(idx) * len(cols), dtype=float).reshape(len(idx), -1) + 1,
                          index=idx, columns=cols)
        df[("Close", "9999.T")] = np.nan
        df[("Open", "9999.T")] = np.nan
        return df

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=fake_download))
    opens, closes, missing = data.fetch_yfinance(["1306", "7203", "9999"], "2026-12-01")
    assert list(closes.columns) == ["1306", "7203"] and missing == ["9999"]
    assert closes.index.tz is None and str(closes.index[0].date()) == "2026-12-01"
    assert opens.shape == closes.shape == (3, 2)


def test_paper_ignores_todays_unsettled_bar(market, tmp_path):
    """取引時間中に実行しても、その日の途中の株価は終値として記録しない。"""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from kabu.runner import settled_cutoff

    jst = ZoneInfo("Asia/Tokyo")
    assert str(settled_cutoff(datetime(2026, 12, 17, 10, 0, tzinfo=jst)).date()) == "2026-12-16"
    assert str(settled_cutoff(datetime(2026, 12, 17, 16, 37, tzinfo=jst)).date()) == "2026-12-17"
    assert str(settled_cutoff(datetime(2026, 12, 17, 7, 37, tzinfo=ZoneInfo("UTC"))).date()) == "2026-12-17"

    opens, closes = market
    cfg = copy.deepcopy(CFG)
    cfg["paper"]["state_dir"] = str(tmp_path / "state")
    last = closes.index[649]
    midday = datetime(last.year, last.month, last.day, 11, 0, tzinfo=jst)
    r = run_paper(cfg, opens.iloc[:650], closes.iloc[:650], CODES, {}, "合成", True, now=midday)
    assert r["period"][1] == closes.index[648].strftime("%Y-%m-%d")     # 当日分は使わない
    evening = datetime(last.year, last.month, last.day, 16, 37, tzinfo=jst)
    r = run_paper(cfg, opens.iloc[:650], closes.iloc[:650], CODES, {}, "合成", True, now=evening)
    assert r["period"][1] == last.strftime("%Y-%m-%d")
    assert all(len(s["history"]) == 2 for s in r["strategies"])


def test_quality_filter_masks_spikes_and_excludes_level_shifts():
    """値幅制限を超える動き：戻るものはその日だけ欠損、戻らないものは銘柄ごと外す。値は作らない。"""
    import numpy as np

    idx = pd.bdate_range("2026-01-05", periods=60)
    base = pd.Series(1000.0, index=idx)
    spike = base.copy(); spike.iloc[30:32] = 100.0            # 2日だけ1/10になって戻る
    shift = base.copy(); shift.iloc[30:] = 100.0              # 1/10になったまま
    recent = base.copy(); recent.iloc[-2:] = 100.0            # 直近2日。まだ判定できない
    normal = pd.Series(1000.0 * 1.01 ** np.arange(60), index=idx)
    limit = base.copy(); limit.iloc[30:] = 1300.0             # +30%は値幅制限の範囲内
    closes = pd.DataFrame({"SPIKE": spike, "SHIFT": shift, "RECENT": recent,
                           "NORMAL": normal, "LIMIT": limit})
    opens = closes.copy()
    opens.loc[idx[10], "NORMAL"] = closes.loc[idx[10], "NORMAL"] * 10   # 始値だけ10倍
    o, c, issues = data.quality_filter(opens, closes)

    assert issues["excluded"] == ["SHIFT"]
    masked = {m["code"]: m["days"] for m in issues["masked"]}
    assert masked["SPIKE"] == [idx[30].strftime("%Y-%m-%d"), idx[31].strftime("%Y-%m-%d")]
    assert masked["RECENT"] == [idx[-2].strftime("%Y-%m-%d"), idx[-1].strftime("%Y-%m-%d")]
    assert masked["NORMAL"] == [idx[10].strftime("%Y-%m-%d")]
    assert "LIMIT" not in masked
    assert c["SPIKE"].isna().sum() == 2 and o["SPIKE"].isna().sum() == 2
    assert c["SPIKE"].dropna().eq(1000.0).all()               # 残った値は元のまま
    assert c["LIMIT"].notna().all() and c["NORMAL"].isna().sum() == 1
    assert closes["SPIKE"].iloc[30] == 100.0                  # 元の表は書き換えない
