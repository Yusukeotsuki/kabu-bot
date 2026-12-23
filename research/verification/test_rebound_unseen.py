"""提案012の部品を、架空の値だけで確かめる。"""
import importlib.util

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("unseen", "research/verification/rebound_unseen.py")
u = importlib.util.module_from_spec(spec)
spec.loader.exec_module(u)


def test_profit_after_the_crash_decides():
    def p(a, b):
        return pd.DataFrame(dict(end=pd.to_datetime(["2018-12-31", "2019-12-31", "2020-12-31"]), val=[1, a, b]))
    day = pd.Timestamp("2020-03-10")
    assert u.affected(p(100, 80), day) is True and u.affected(p(100, 105), day) is False
    assert u.affected(p(100, 95), day) is None and u.affected(p(-5, 80), day) is None and u.affected(None, day) is None
    assert u.affected(p(100, 80), pd.Timestamp("2020-09-01")) is None                 # 180日以上あとに終わる年度がまだない


def test_play_measures_against_ordinary_times():
    g = np.random.default_rng(0)
    T, N = 900, 30
    m = g.normal(0, .006, T)
    x = m[:, None] + g.normal(0, .006, (T, N))
    for k, s in ((slice(600, 605), -.045), (slice(607, 627), .012)):                  # 全体が急落して、戻る
        m[k] += s
        x[k] += s
    d = pd.bdate_range("2000-01-03", periods=T)
    C, M = pd.DataFrame(100 * np.exp(x.cumsum(0)), index=d), pd.Series(100 * np.exp(m.cumsum()), index=d)
    t = u.play(C, C, M, "2001-06-01", "2010-01-01")
    e = t[t["cause"] == "ext"]
    assert len(e) >= 25 and (e["ret"] - e["usual"]).mean() > .1                       # 戻りは、ふだんとの差に出る
    assert abs(e["ex"].mean()) < .02                                                  # 全体との差には、ほとんど出ない
    assert u.q(e, e["ret"])["n"] == 1 and u.ok(.01, 2.1) == "合格" and u.ok(.01, 1.9) == "不合格"
