"""研究用の「勢い」の計算（kabu/timing.py、kabu/research.py）の確認。株価はすべて乱数で作ったもの。"""

from statistics import fmean

import numpy as np
import pandas as pd
import pytest

from kabu import data, research, timing


def _prices(n=900, seed=1):
    rng = np.random.default_rng(seed)
    close = 1000 * np.cumprod(1 + rng.normal(0.0003, 0.012, n))
    prev = np.concatenate([[1000.0], close[:-1]])
    open_ = prev * (1 + rng.normal(0, 0.004, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
    return open_, high, close


# crypto-bot の cbot/momentum.py と同じ書き方（リストで1日ずつ）。速い実装と結果が一致することを確かめる。
def _ref_momentum_on(closes, lookback, window, top):
    n = len(closes)
    r = [None] * n
    for t in range(lookback, n):
        r[t] = closes[t] / closes[t - lookback] - 1
    on = [None] * n
    for t in range(lookback + window - 1, n):
        hist = sorted(r[t - window + 1:t + 1])
        on[t] = r[t] >= hist[int(len(hist) * (1 - top))]
    return on


def _ref_regime(closes, ma_days, lookback):
    out = [None] * len(closes)
    for t in range(max(ma_days - 1, lookback), len(closes)):
        avg, past = fmean(closes[t - ma_days + 1:t + 1]), closes[t - lookback]
        out[t] = 1 if closes[t] > max(avg, past) else -1 if closes[t] < min(avg, past) else 0
    return out


def _same(fast, ref):
    assert len(fast) == len(ref)
    for a, b in zip(fast, ref):
        assert (np.isnan(a) and b is None) or (b is not None and a == float(b))


@pytest.mark.parametrize("lookback,window,top", [(20, 245, 1 / 3), (10, 245, 1 / 2), (60, 245, 1 / 3), (5, 30, 1 / 3)])
def test_momentum_matches_the_crypto_definition(lookback, window, top):
    _, _, c = _prices()
    _same(timing.momentum_on(c, lookback, window, top), _ref_momentum_on(c.tolist(), lookback, window, top))


def test_regime_and_tranches_match_the_crypto_definition():
    _, _, c = _prices()
    _same(timing.regime_on(c, 200, 20), _ref_regime(c.tolist(), 200, 20))
    on = timing.momentum_on(c)
    w = timing.tranche_weights(on, 5)
    for t in range(len(c)):
        last = on[max(0, t - 4):t + 1]
        if t < 4 or np.isnan(last).any():
            assert np.isnan(w[t])
        else:
            assert w[t] == pytest.approx(last.sum() / 5)


def test_signals_do_not_change_when_later_prices_change():
    _, _, c = _prices()
    cut = 700
    changed = c.copy()
    changed[cut:] *= 3.0
    for fn in (timing.momentum_on, timing.ensemble_weights, timing.sma_on, timing.regime_on):
        a, b = fn(c)[:cut], fn(changed)[:cut]
        assert np.array_equal(a, b, equal_nan=True)


def test_trades_fill_at_next_open_and_past_equity_is_fixed():
    o, _, c = _prices()
    w = timing.ensemble_weights(c)
    start = int(np.flatnonzero(~np.isnan(w))[0]) + 1
    full = timing.simulate(o, c, w, 0.002, start)["equity"]
    cut = 700
    o2, c2 = o.copy(), c.copy()
    o2[cut + 1:] *= 0.5                                       # cut 日より後の値段だけを変える
    c2[cut:] *= 0.5                                           # cut 日の終値は、cut 日の売買には使われない
    part = timing.simulate(o2, c2, timing.ensemble_weights(c2), 0.002, start)["equity"]
    assert part[:cut - start] == pytest.approx(full[:cut - start])


def test_hold_pays_cost_once_and_tracks_the_price():
    o, _, c = _prices(300)
    sim = timing.simulate(o, c, np.ones(len(c)), 0.002, 1)
    assert sim["trades"] == 1
    assert sim["equity"][-1] == pytest.approx(c[-1] / o[1] / 1.002)
    assert sim["exposure"] == pytest.approx(1.0)


def test_higher_cost_never_helps():
    o, _, c = _prices()
    w = timing.tranche_weights(timing.momentum_on(c))
    start = int(np.flatnonzero(~np.isnan(w))[0]) + 1
    cheap = timing.simulate(o, c, w, 0.002, start)
    dear = timing.simulate(o, c, w, 0.004, start)
    assert cheap["trades"] > 10 and dear["equity"][-1] < cheap["equity"][-1]


def test_short_profits_when_price_falls_and_stops_when_it_rises():
    n = 40
    fall = np.linspace(100, 80, n)
    reg, w = np.full(n, -1.0), np.zeros(n)
    s = timing.switching(fall, fall, fall, reg, w, 0.0, 1, buy=0.0, sell=1.0, gate=True, interest=0.0)
    assert s["stops"] == 0 and s["equity"][-1] == pytest.approx(1 + (fall[1] - fall[-1]) / fall[1])
    rise = np.linspace(100, 130, n)
    s = timing.switching(rise, rise, rise, reg, w, 0.0, 1, buy=0.0, sell=1.0, gate=True, interest=0.0)
    assert s["stops"] >= 1 and s["equity"][-1] < 1
    # 1回の損切りの損は、建値のおよそ5%まで（始値で飛び越えた分は除く）
    first_loss = 1 - min(s["equity"][:8])
    assert first_loss == pytest.approx(0.05, abs=0.01)


def test_metrics():
    m = timing.metrics([1.1, 0.99, 1.21])
    assert m["return_pct"] == 21.0 and m["max_dd_pct"] == 10.0


def test_research_runs_end_to_end_on_synthetic_prices(tmp_path):
    codes = [str(1000 + i) for i in range(8)]
    opens, closes = data.make_synthetic(codes + ["1321"], "1306", n_days=1300, seed=5)
    frames = {"Open": opens, "High": np.maximum(opens, closes) * 1.002, "Close": closes}
    uni = tmp_path / "u.csv"
    uni.write_text("code,name\n" + "\n".join(f"{c},銘柄{c}" for c in codes), encoding="utf-8")
    cfg = {"costs": {"commission_bps": 10, "slippage_bps": 10},
           "data": {"benchmark": "1306", "universe_file": str(uni)},
           "research": {"extra": ["1321"], "windows": [["全期間", "2025-01-01", ""], ["後半", "2025-09-01", ""]]}}
    meta = {"fetched_on": "合成", "start": "x", "end": "y", "missing": []}
    res = research.run(frames, meta, cfg)
    assert set(res["indices"]) == {"1306", "1321"}
    first = res["windows"][0]
    assert first["n"] == 8 and len(first["grid"]) == 16 and first["cost_x2"] and first["delay"]
    # 同額を配って持ち続けた場合は、各銘柄の持ち続けの平均になる
    assert first["rules"]["持ち続ける"]["exposure_pct"] == 100
    # コストを上げて成績が良くなることはない
    for r in research.TIMED:
        assert first["cost_x2"][r]["return_pct"] <= first["rules"][r]["return_pct"]
    fu = res["followup"]
    assert set(fu) == {"1306", "1321", "universe"} and fu["universe"]["n"] == 8
    assert all(t["base"] and t["cost_x2"] and t["delay"] for t in fu["1306"]["rows"].values())
    text = research.to_markdown(res, {})
    assert "追加の確認" in text
    assert "合成" in text and "| 全期間 | 8 |" in text
    research.write(res, {}, tmp_path)
    assert (tmp_path / "research_timing.json").exists()


def test_adjustment_break_trims_older_history_instead_of_dropping_the_stock():
    opens, closes = data.make_synthetic(["1001", "1002"], "1306", n_days=400, seed=2)
    opens, closes = opens.copy(), closes.copy()
    day = closes.index[150]
    opens.loc[opens.index < day, "1001"] *= 10                # 調整の切れ目：それより前だけ10倍
    closes.loc[closes.index < day, "1001"] *= 10
    closes.iloc[5, closes.columns.get_loc("1002")] = -3.0     # 0以下の値
    out, issues = research.assets({"Open": opens, "High": opens * np.nan, "Close": closes}, None)
    assert issues["trimmed"] == {"1001": str(day.date())}
    assert out["1001"].index[0] == day and len(out["1002"]) == 399 and len(out["1306"]) == 400
    assert out["1306"]["h_missing"].all() and (out["1306"]["h"] >= out["1306"]["c"]).all()
