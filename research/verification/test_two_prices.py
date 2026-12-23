"""合成データでの確認（実際の株価は使わない）。"""
import numpy as np
import pandas as pd
import pytest

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("two_prices", Path(__file__).with_name("two_prices.py"))
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)


def fake(n=300, seed=1):
    rng, days = np.random.default_rng(seed), pd.bdate_range("2015-01-01", periods=n)
    codes = tp.GROUPS["TOPIX"][:4] + list(tp.ABROAD)[:2] + ["1540", "1326"]
    base = np.exp(np.cumsum(rng.normal(0, .01, n)))
    C = pd.DataFrame({c: 1000 * base * np.exp(rng.normal(0, .006, n)) for c in codes}, index=days)
    O = C.shift(1).bfill() * np.exp(rng.normal(0, .003, (n, len(codes))))
    V = pd.DataFrame(1e6, index=days, columns=codes)
    return O, C, V, {k: pd.Series(base, days) for k in ("^GSPC", "^NDX", "^DJI")}, pd.Series(100.0, days)


def run(O, C, V, US, FX):
    return pd.concat(tp.same_index(O, C, V) + tp.abroad(O, C, V, US, FX) + tp.metals(O, C, V), ignore_index=True)


def test_future_does_not_change_signals():
    O, C, V, US, FX = fake()
    full = run(O, C, V, US, FX)
    k = 220
    cut = run(O[:k], C[:k], V[:k], {a: s[:k] for a, s in US.items()}, FX[:k])
    early = full[full.day < C.index[k - 25]].reset_index(drop=True)
    pd.testing.assert_frame_equal(early, cut[cut.day < C.index[k - 25]].reset_index(drop=True))
    assert len(early) > 50


def test_us_close_of_the_same_date_is_not_used():
    days = pd.bdate_range("2015-01-05", periods=5)
    fair = tp.fair_open(days, pd.Series([1., 2., 3., 4., 5.], days), pd.Series(1.0, days))
    assert np.isnan(fair.iloc[0]) and list(fair[1:]) == [1, 2, 3, 4]


def test_buys_next_open_and_pays_cost():
    O, C, V, _, _ = fake()
    d = pd.concat(tp.same_index(O, C, V))
    r = d[d.rule == "4 同じ指数 0.5% 5日"].iloc[0]
    i = C.index.get_loc(r.day)
    a, b = (O[c].iloc[i + 6] / O[c].iloc[i + 1] - 1 for c in (r.code, "1306"))
    assert r.ex == pytest.approx(a - b - 0.004)


def test_one_trade_at_a_time():
    assert list(tp.pick(pd.Series([1, 1, 0, 1, 1, 1], dtype=bool), 3)) == [0, 3]
