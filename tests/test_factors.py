"""論文にもとづく銘柄選びの候補（kabu/factors.py）の確認。株価と配当は作り物。"""

import numpy as np
import pandas as pd

from kabu import factors

CFG = {
    "account": {"initial_cash": 3_000_000, "lot_size": 100},
    "costs": {"commission_bps": 10, "slippage_bps": 10},
    "risk": {"max_positions": 5, "max_position_weight": 0.25, "max_drawdown_stop": 0.25},
    "data": {"benchmark": "1306"},
}
CODES = [f"S{i:02d}" for i in range(40)]


def market(n=1700, seed=3, edge=0.0):
    """作り物の株価。edge を入れると、番号の小さい銘柄ほど毎日少しずつ多く上がる。"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end="2026-12-11", periods=n)
    rets = rng.normal(0.0002, 0.01, (n, len(CODES))) + rng.normal(0, 0.006, (n, 1))
    rets += edge * (len(CODES) - np.arange(len(CODES))) / len(CODES)
    closes = pd.DataFrame(1000 * np.cumprod(1 + rets, axis=0), index=idx, columns=CODES)
    opens = closes.shift(1).fillna(1000.0)
    return opens, closes


def test_month_starts_are_the_first_trading_day_of_each_month():
    idx = pd.bdate_range("2026-01-01", "2026-03-31")
    assert [d.strftime("%Y-%m-%d") for d in factors.month_starts(idx)] == ["2026-01-01", "2026-02-02", "2026-03-02"]


def test_dividend_yield_uses_the_last_365_days_and_skips_stocks_with_no_record():
    idx = pd.bdate_range("2023-01-02", "2026-06-30")
    prices = pd.DataFrame({"A": 1000.0, "B": 2000.0}, index=idx)
    div = pd.DataFrame(0.0, index=idx, columns=["A", "B"])
    div.loc["2024-03-28", "A"] = 20.0
    div.loc["2024-09-27", "A"] = 30.0
    y = factors.dividend_yield(prices, div)
    assert np.isnan(y.loc["2024-03-27", "A"])                      # まだ配当の記録がない日は、順位を付けない
    assert y.loc["2024-03-28", "A"] == 20.0 / 1000
    assert y.loc["2024-10-01", "A"] == 50.0 / 1000
    assert y.loc["2025-06-02", "A"] == 30.0 / 1000                 # 365日より前の配当は数えない
    assert y.loc["2025-12-01", "A"] == 0.0                         # 直近730日に記録はあるが、直近365日は無配
    assert np.isnan(y.loc["2026-12-01":, "A"]).all() and np.isnan(y.loc["2026-06-30", "B"])
    assert np.isnan(y["B"]).all()


def test_signals_do_not_change_when_later_prices_change():
    opens, closes = market()
    div = pd.DataFrame(0.0, index=closes.index, columns=CODES)
    div.iloc[::120] = 10.0
    day = closes.index[1400]
    a = factors.signals(closes, closes, div, [day])
    changed = closes.copy()
    changed.iloc[1401:] *= 3.0
    div2 = div.copy()
    div2.iloc[1401:] = 99.0
    b = factors.signals(changed, changed, div2, [day])
    for key in factors.LABELS:
        assert a[key].loc[day].notna().sum() >= 30, key
        pd.testing.assert_series_equal(a[key].loc[day], b[key].loc[day])


def test_each_signal_ranks_in_the_direction_the_proposal_says():
    idx = pd.bdate_range(end="2026-12-11", periods=1400)
    rng = np.random.default_rng(0)
    base = rng.normal(0, 0.004, (1400, 3))
    c = pd.DataFrame(1000 * np.cumprod(1 + base, axis=0), index=idx, columns=["calm", "wild", "dip"])
    c["wild"] = 1000 * np.cumprod(1 + rng.normal(0, 0.03, 1400))
    c.loc[idx[-21:], "dip"] = c["dip"].iloc[-22] * np.linspace(0.99, 0.80, 21)      # 直近1か月に下げた
    div = pd.DataFrame(0.0, index=idx, columns=c.columns)
    s = factors.signals(c, c, div, [idx[-1]])
    last = {k: v.loc[idx[-1]] for k, v in s.items()}
    assert last["B"]["calm"] > last["B"]["wild"]                   # 値動きの小さい銘柄が上位
    assert last["C"]["dip"] == last["C"].max()                     # 直近に下げた銘柄が上位
    assert last["G"]["dip"] == last["G"].min()                     # 高値から遠い銘柄が下位
    d = c["calm"].iloc[-22] / c["calm"].iloc[-253] - 1
    assert abs(last["D"]["calm"] - d) < 1e-12                      # 直近1か月を除いた12か月の騰落


def test_residual_momentum_removes_the_market_move():
    idx = pd.bdate_range(end="2026-12-11", periods=900)
    rng = np.random.default_rng(5)
    mkt = rng.normal(0.0005, 0.01, 900)
    cols = {f"N{i}": mkt * rng.uniform(0.5, 1.5) + rng.normal(0, 0.004, 900) for i in range(30)}
    cols["HIGHBETA"] = mkt * 2.0 + rng.normal(0, 0.004, 900)       # 相場に連れて大きく動くだけ
    own = rng.normal(0, 0.004, 900)
    own[-252:-21] += 0.002                                          # この銘柄だけの上昇
    cols["OWN"] = mkt + own
    c = pd.DataFrame({k: 1000 * np.cumprod(1 + v) for k, v in cols.items()}, index=idx)
    e = factors.residual_momentum(c, [idx[-1]]).loc[idx[-1]]
    assert e.idxmax() == "OWN"
    assert e.rank(pct=True)["HIGHBETA"] < 0.95


def test_study_enters_at_the_next_open_and_charges_cost_on_turnover():
    opens, closes = market(edge=0.001)
    starts = factors.month_starts(closes.index)
    sig = pd.DataFrame(np.tile(-np.arange(len(CODES), dtype=float), (len(starts), 1)), index=starts, columns=CODES)
    res = factors.study(sig, opens, 0.002)
    m = res["months"][5]
    a = pd.Timestamp(m["date"])
    ia = closes.index.get_loc(a) + 1
    ib = closes.index.get_loc(starts[starts.index(a) + 1]) + 1
    top = CODES[:8]
    assert abs(m["top"] - (opens.iloc[ib][top] / opens.iloc[ia][top] - 1).mean()) < 1e-12
    assert res["months"][0]["turnover"] == 1.0 and m["turnover"] == 0.0     # 最初の月だけ、全部買う
    assert res["top_ann"] > res["all_ann"] > res["bottom_ann"]
    assert res["t_net"] > 2 and res["excess_net_x2_ann"] > 0
    assert factors.passes(res)


def test_random_signal_does_not_pass():
    opens, closes = market()
    starts = factors.month_starts(closes.index)
    rng = np.random.default_rng(9)
    sig = pd.DataFrame(rng.normal(size=(len(starts), len(CODES))), index=starts, columns=CODES)
    res = factors.study(sig, opens, 0.002)
    assert res["turnover"] > 0.6
    assert res["excess_net_ann"] < res["excess_ann"]                        # コストは、入れ替えた分だけ引かれる
    assert not factors.passes(res)


def test_since_and_until_split_the_months_without_overlap():
    opens, closes = market()
    starts = factors.month_starts(closes.index)
    sig = pd.DataFrame(np.tile(np.arange(len(CODES), dtype=float), (len(starts), 1)), index=starts, columns=CODES)
    dev = factors.study(sig, opens, 0.002, until="2024-12-31")
    hold = factors.study(sig, opens, 0.002, since="2025-01-01")
    assert dev["months"][-1]["date"] < "2025-01-01" <= hold["months"][0]["date"]
    assert dev["n_months"] + hold["n_months"] == factors.study(sig, opens, 0.002)["n_months"]


def test_run_reports_every_candidate_and_simulates_only_those_that_pass():
    opens, closes = market(n=4200, edge=0.0)
    frames = {"Open": opens, "High": closes * 1.01, "Close": closes,
              "Volume": pd.DataFrame(1e6, index=closes.index, columns=CODES)}
    div = pd.DataFrame(0.0, index=closes.index, columns=CODES)
    div.iloc[::120] = 10.0
    res = factors.run(frames, closes, div, {"fetched_on": "2026-12-12", "provider": "test"}, CFG, CODES, [])
    assert list(res["candidates"]) == list(factors.LABELS)
    for c in res["candidates"].values():
        assert c["dev"]["n_months"] > 0 and c["holdout"]["n_months"] > 0
        assert ("account_dev" in c) == c["passed"]
    md = factors.to_markdown(res)
    assert "取り分けた年" in md and "合格した候補" in md
