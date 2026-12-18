"""時系列モメンタムの検証（kabu/tsmom.py）の確認。株価は作り物。"""

import numpy as np
import pandas as pd
import pytest

from kabu import tsmom

CFG = {"costs": {"commission_bps": 10, "slippage_bps": 10}, "data": {}}
CODES = ["A", "B", "C", "D", "E", "F"]


def market(n=1900, seed=2, trend=False):
    """6つの資産。trend=True なら、2〜3年続く上げと下げを繰り返す（勢いが続く相場）。"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end="2026-12-11", periods=n)
    vols = np.array([0.004, 0.006, 0.008, 0.010, 0.014, 0.020])
    rets = rng.normal(0.0002, 1, (n, 6)) * vols
    if trend:
        phase = rng.uniform(0, 2 * np.pi, 6)
        rets += 0.10 * vols * np.sign(np.sin(np.arange(n)[:, None] / 1300 * 2 * np.pi + phase))
    closes = pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=idx, columns=CODES)
    opens = closes.shift(1).fillna(100.0)
    return opens, closes


def test_weights_follow_inverse_volatility_and_the_sign_of_the_past_year():
    _, closes = market()
    day = closes.index[1200]
    hold = tsmom.weights_at(closes, day, "hold_invvol")
    assert hold.sum() == pytest.approx(1.0) and hold["A"] > hold["F"]          # 穏やかな資産ほど多く持つ
    w = tsmom.weights_at(closes, day, "tsmom")
    past = closes.iloc[1200] / closes.iloc[1200 - tsmom.LOOKBACK] - 1
    for code in CODES:
        assert w[code] == pytest.approx(hold[code] if past[code] > 0 else 0.0)
    ls = tsmom.weights_at(closes, day, "tsmom_ls")
    assert ls.abs().sum() == pytest.approx(1.0) and (np.sign(ls) == np.sign(past)).all()
    assert tsmom.weights_at(closes, day, "hold_equal").tolist() == pytest.approx([1 / 6] * 6)
    assert tsmom.weights_at(closes.iloc[:200], closes.index[199]).empty        # 日数が足りなければ判定しない


def test_weights_ignore_later_prices():
    _, closes = market()
    day = closes.index[1200]
    later = closes.copy()
    later.iloc[1201:] *= 3
    pd.testing.assert_series_equal(tsmom.weights_at(closes, day), tsmom.weights_at(later, day))


def test_simulate_trades_at_the_next_open_and_charges_costs():
    idx = pd.bdate_range("2026-01-05", periods=6)
    closes = pd.DataFrame({"A": [100, 100, 110, 121, 121, 121.0]}, index=idx)
    opens = pd.DataFrame({"A": [100, 100, 100, 110, 121, 121.0]}, index=idx)
    plan = {idx[1]: pd.Series({"A": 1.0})}                    # 2日目の終値で決めて、3日目の始値（100）で買う
    free = tsmom.simulate(opens, closes, plan, 0.0, idx[0])
    w = 1 - tsmom.CASH_BUFFER
    assert free["equity"][:2] == [1.0, 1.0]
    assert free["equity"][2] == pytest.approx(1 + w * 0.10) and free["equity"][3] == pytest.approx(1 + w * 0.21)
    paid = tsmom.simulate(opens, closes, plan, 0.002, idx[0])
    assert paid["equity"][3] == pytest.approx(free["equity"][3] - w * 0.002) and paid["trades"] == 1
    late = tsmom.simulate(opens, closes, plan, 0.0, idx[0], delay=2)          # 1日遅れると、4日目の始値（110）で買う
    assert late["equity"][3] == pytest.approx(1 + w * 0.10)
    short = tsmom.simulate(opens, closes, {idx[1]: pd.Series({"A": -1.0})}, 0.0, idx[0], borrow=0.0)
    assert short["equity"][3] == pytest.approx(1 - w * 0.21)
    gap = opens.copy()
    gap.iloc[2, 0] = np.nan                                   # 値段のない日は売買しない
    assert tsmom.simulate(gap, closes, plan, 0.0, idx[0])["trades"] == 0


def test_timing_helps_in_trending_markets_and_past_equity_is_fixed():
    opens, closes = market(trend=True)
    res = tsmom.study(opens, closes, 0.002, "2021-06-01", None)
    assert res["tsmom"]["sharpe"] > res["hold_invvol"]["sharpe"]              # 勢いが続くように作った相場では効く
    assert res["tsmom"]["start"] == res["hold_equal"]["start"] and res["tsmom"]["invested_pct"] < 99
    dear = tsmom.study(opens, closes, 0.004, "2021-06-01", None, rules=("tsmom",))
    assert dear["tsmom"]["return_pct"] < res["tsmom"]["return_pct"]
    cut = closes.index[1700]
    o2, c2 = opens.copy(), closes.copy()
    c2.loc[c2.index >= cut] *= 0.5
    o2.loc[o2.index > cut] *= 0.5
    before = str((cut - pd.Timedelta(days=1)).date())
    a = tsmom.study(opens, closes, 0.002, "2021-06-01", before, rules=("tsmom",))
    b = tsmom.study(o2, c2, 0.002, "2021-06-01", before, rules=("tsmom",))
    assert a == b


def test_run_keeps_the_holdout_years_apart(tmp_path):
    opens, closes = market(n=2600)
    frames = {"Open": opens, "High": np.maximum(opens, closes), "Close": closes}
    assets = [{"code": c, "name": f"資産{c}", "kind": "合成"} for c in CODES] + [{"code": "Z", "name": "ない", "kind": "-"}]
    res = tsmom.run(frames, {"fetched_on": "合成"}, CFG, assets)
    assert res["data"]["missing"] == ["Z"] and res["dev"]["main"]["tsmom"]["end"] <= "2019-12-31"
    assert res["holdout"]["main"]["tsmom"]["start"] >= "2020-01-01" and "grid" not in res["holdout"]
    assert set(res["dev"]["grid"]) == set(tsmom.GRID_LOOKBACKS) and len(res["dev"]["per_asset"]) == 6
    assert abs(sum(res["latest"]["hold"].values()) - 1) < 0.01
    text = tsmom.to_markdown(res)
    assert "取り分けた年（2020年以降）" in text and "合成" in text and "12か月" in text
    tsmom.write(res, tmp_path)
    assert (tmp_path / "research_tsmom.json").exists()
