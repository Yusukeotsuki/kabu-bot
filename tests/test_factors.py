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


def test_dividend_next_to_a_split_makes_the_yield_unknown_for_a_year():
    idx = pd.bdate_range("2023-01-02", "2026-06-30")
    prices = pd.DataFrame({"A": 1000.0, "B": 1000.0}, index=idx)
    div = pd.DataFrame(0.0, index=idx, columns=["A", "B"])
    div.loc[["2024-03-28", "2024-09-27", "2025-03-28", "2025-09-29"], :] = 20.0
    splits = pd.DataFrame(0.0, index=idx, columns=["A", "B"])
    splits.loc["2024-09-27", "A"] = 5.0                              # A は、配当の権利落ちと同じ日に分割
    y = factors.dividend_yield(prices, div, splits)
    assert y.loc["2024-09-26", "A"] == 20.0 / 1000                 # 分割より前の日には、あとの分割は影響しない（先読みなし）
    assert np.isnan(y.loc["2024-09-27":"2025-09-26", "A"]).all()   # その配当が直近365日に入っている間は「分からない」
    assert y.loc["2025-09-29", "A"] == 40.0 / 1000
    assert y["B"].loc["2024-09-27":].notna().all()                 # 分割のない銘柄は、そのまま
    later = splits.copy()
    later.loc["2024-09-27", "A"] = 0.0
    later.loc["2024-10-01", "A"] = 5.0                               # 配当の2営業日あとに分割：分割の日から「分からない」
    z = factors.dividend_yield(prices, div, later)
    assert z.loc["2024-09-30", "A"] == 40.0 / 1000 and np.isnan(z.loc["2024-10-01", "A"])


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
    splits = pd.DataFrame(0.0, index=closes.index, columns=CODES)
    splits.iloc[1401:1410] = 2.0                                     # あとの日の分割も、その日の指標を変えない
    b = factors.signals(changed, changed, div2, [day], splits)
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


def test_lagged_dividend_yield_uses_only_records_from_before_the_lag():
    idx = pd.bdate_range("2023-01-02", "2026-06-30")
    prices = pd.DataFrame({"A": 1000.0}, index=idx)
    div = pd.DataFrame(0.0, index=idx, columns=["A"])
    div.loc["2024-03-28", "A"] = 20.0
    y = factors.dividend_yield(prices, div, None, lag=63)
    i = idx.get_loc(pd.Timestamp("2024-03-28"))
    assert np.isnan(y.iloc[i + 62, 0]) and y.iloc[i + 63, 0] == 20.0 / 1000      # 63営業日たつまで、その配当を知らない


def test_posthoc_checks_run_only_when_dividend_yield_passes_and_do_not_change_the_verdict():
    opens, closes = market(n=4200, edge=0.0)
    div = pd.DataFrame(0.0, index=closes.index, columns=CODES)
    div.iloc[::120] = 10.0 * (len(CODES) - np.arange(len(CODES)))               # 番号の小さい銘柄ほど配当が多い
    edge = 1 + 0.0012 * (len(CODES) - np.arange(len(CODES))) / len(CODES)       # そして、毎日少しずつ多く上がる
    closes = closes * np.cumprod(np.tile(edge, (len(closes), 1)), axis=0) / closes.iloc[0] * 1000
    opens = closes.shift(1).fillna(1000.0)
    frames = {"Open": opens, "High": closes * 1.01, "Close": closes,
              "Volume": pd.DataFrame(1e6, index=closes.index, columns=CODES)}
    flat = pd.DataFrame(1000.0, index=closes.index, columns=CODES)              # 利回りの順位が配当の額だけで決まるように
    res = factors.run(frames, flat, div, {"fetched_on": "2026-12-12", "provider": "test"}, CFG, CODES, [])
    assert res["candidates"]["A"]["passed"] and "posthoc_A" in res
    ph = res["posthoc_A"]
    assert set(ph["periods"]) == {"2000〜2009年", "2010〜2019年", "2020年以降"}
    assert ph["lag_dev"]["n_months"] > 0 and ph["account10_holdout"]["metrics"]["n_trades"] > 0
    assert "事後の確認" in factors.to_markdown(res)
