"""提案010の計算（rebound.py）を、合成の株価だけで確かめる。"""
import importlib.util

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("rebound", "research/verification/rebound.py")
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


def world(seed=0, T=700, N=30):
    g = np.random.default_rng(seed)
    m = g.normal(0, .008, T)
    x = m[:, None] + g.normal(0, .008, (T, N))
    m[600:605] -= .03                                   # 市場の急落（全銘柄が下げる）
    x[600:605] -= .03
    x[650:655, 3] -= .04                                # 3番だけの急落
    return 100 * np.exp(x.cumsum(0)), 100 * np.exp(m.cumsum())


def test_causes_are_told_apart():
    C, M = world()
    ev = r.events(C, C, M, -.10)
    at = [c for i, j, c in ev if 600 <= i < 612]
    assert len(at) > 20 and at.count("ext") > .8 * len(at)
    assert [c for i, j, c in ev if j == 3 and 650 <= i < 660] == ["own"]


def test_events_do_not_use_the_future():
    C, M = world()
    cut = 604
    C2, M2 = C.copy(), M.copy()
    C2[cut + 1:] *= np.random.default_rng(1).uniform(.5, 2, C2[cut + 1:].shape)
    M2[cut + 1:] *= 1.5
    a, b = [[e for e in r.events(c, c, m, -.10) if e[0] <= cut] for c, m in ((C, M), (C2, M2))]
    assert a and a == b


def test_entry_and_exit_days():
    C = np.array([100, 100, 100, 100, 100, 88, 86, 87, 90, 94, 101, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99], float)[:, None]
    assert r.entry_day(C, 5, 0, "A") == 5 and r.entry_day(C, 5, 0, "B") == 7
    assert r.exit_day(C, 5, 5, 0, "half20") == 9 and r.exit_day(C, 5, 5, 0, "full20") == 10 and r.exit_day(C, 5, 5, 0, "d5") == 10
    assert r.exit_day(C, 5, 5, 0, "full60") == 10 and r.exit_day(C[:9], 5, 5, 0, "full20") is None


def test_costs_and_yardstick():
    T, N = 40, 25
    O = np.full((T, N), 100.)
    O[7:, 0] = 110.
    C = O.copy()
    C[5, 0], C[6, 0] = 80., 80.
    days = pd.bdate_range("2010-01-01", periods=T)
    t = r.trades(C, O, days, [(5, 0, "ext")], "A", "d5", .002)
    assert t["ret"].iloc[0] == pytest.approx(1.1 * .998 / 1.002 - 1) and t["base"].iloc[0] == pytest.approx(.1 / N)
    assert t["held"].iloc[0] == 5 and t["ex2"].iloc[0] < t["ex"].iloc[0]


def test_market_sensitivity_is_measured_against_the_average():
    g = np.random.default_rng(3)
    m = g.normal(0, .01, 400)
    C = 100 * np.exp((m[:, None] * np.r_[2., np.ones(29)] + g.normal(0, .002, (400, 30))).cumsum(0))
    assert r.tilt(C, 100 * np.exp(m.cumsum()), 390, 0) == pytest.approx(2 - 31 / 30, abs=.06)
