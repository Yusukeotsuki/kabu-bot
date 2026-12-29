"""合成データでの確認（実際の値動きは使わない）。"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("month_end_unseen", Path(__file__).with_name("month_end_unseen.py"))
me = importlib.util.module_from_spec(spec)
spec.loader.exec_module(me)


def fake(bump=0.0, n=5000, seed=3):
    days = pd.bdate_range("1970-01-01", periods=n)
    r = pd.Series(np.random.default_rng(seed).normal(0, .012, n), days)
    c = (1 + r).cumprod()
    if bump:
        for _, fall, i, _ in me.events(c):
            if fall <= -me.FALL:
                r.iloc[i + 1:i + 4] += bump / 3
        c = (1 + r).cumprod()
    return c


def test_buys_day_after_signal_and_sells_on_last_day():
    c = fake()
    m, fall, i, n = me.events(c)[5]
    month = c[c.index.to_period("M") == m]
    prev = c[c.index.to_period("M") == m - 1]
    assert c.index[i] == month.index[-4] and c.index[i + 3] == month.index[-1]
    assert np.isclose(fall, month.iloc[-5] / prev.iloc[-1] - 1)
    row = me.study(c).set_index("month")
    if m in row.index:
        assert np.isclose(row.loc[m, "move"], month.iloc[-1] / month.iloc[-4] - 1)


def test_finds_planted_effect_and_not_noise():
    x = me.study(fake(.02)); y = me.study(fake())
    assert me.tstat(x[x.fall <= -me.FALL].ex)[1] > .012
    assert abs(me.tstat(y[y.fall <= -me.FALL].ex)[2]) < 2.5
