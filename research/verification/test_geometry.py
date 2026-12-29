"""提案014の計算の確認。株価は作り物。"""
import numpy as np
import pandas as pd
import pytest

from research.verification import geometry as g


def walk(n=3000, k=40, seed=0):
    rng = np.random.default_rng(seed)
    r = rng.normal(0, 0.02, (n, k))
    return np.log(1000) + np.cumsum(r, axis=0), rng


def test_displacement_is_standard_normal_on_a_random_walk():
    P, _ = walk()
    sd = g.noise(P)
    for tau in (g.FAST, g.SLOW):
        z = g.shift_from_mean(P, tau, sd)[600:]
        assert abs(np.nanmean(z)) < 0.1 and np.nanstd(z) == pytest.approx(1, abs=0.08)
    S = g.states(P)[600:]
    assert (np.isin(S, (3, 4))).mean() < 0.015 and 0.5 < (S == 0).mean() < 0.95


def test_states_on_a_planted_crash():
    P, _ = walk(700, 3)
    P[500:, 0] -= 0.25
    P[510:, 0] += np.linspace(0, 0.2, 190)
    S = g.states(P)
    assert S[500, 0] == 4 and 6 in S[501:521, 0]


def test_speed_closed_form_and_shrinkage():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 2))
    v = g.speed(X)
    t = 100
    A, B = g.shrunk(X[t - 19:t + 1]), g.shrunk(X[t - 24:t - 4])
    D, (a, b, c) = (A - B) / 5, (A[0, 0], A[0, 1], A[1, 1])
    M = np.array([[c, -b], [-b, a]]) / (a * c - b * b) @ D                       # 記事の2×2の式
    assert v[t] == pytest.approx(np.sqrt(0.5 * (M[0, 0] ** 2 + 2 * M[0, 1] * M[1, 0] + M[1, 1] ** 2)))
    X[150:] *= 6
    assert np.nanmax(g.speed(X)[150:160]) > 2 * np.nanmedian(v)
    from numpy.linalg import eigvalsh
    raw = np.cov(X[:20].T, bias=True)
    assert eigvalsh(g.shrunk(X[:20]))[0] >= eigvalsh(raw)[0] and np.trace(g.shrunk(X[:20])) == pytest.approx(np.trace(raw))


def test_no_look_ahead():
    P, rng = walk(1600, 40)
    C, V, M = np.exp(P), rng.uniform(1e5, 1e6, P.shape), np.exp(P.mean(1))
    full, _ = g.alarms(M, C, V)
    S = g.states(P)
    for cut in (1300, 1500):
        part, _ = g.alarms(M[:cut], C[:cut], V[:cut])
        for k in full:
            assert (part[k] == full[k][:cut]).all(), k
        assert (g.states(P[:cut]) == S[:cut]).all()


def test_hold_moves_at_the_next_open():
    o = np.array([100., 110, 121, 60, 66, 66])
    out = np.array([False, True, False, False, False, False])                    # 1日目の終値で決めて、2日目の始値で手放す
    r, w = g.hold(o, out, 0.0)
    assert list(w) == [1, 1, 0, 1, 1, 1] and r[1] == pytest.approx(0.1) and r[2] == 0 and r[3] == pytest.approx(0.1)
    c, _ = g.hold(o, out, 0.002)
    assert c[2] == pytest.approx(-0.002) and c[3] == pytest.approx(0.098)


def test_change_point_reacts_to_a_bad_regime():
    rng = np.random.default_rng(3)
    z = np.r_[rng.normal(0, 1, 1000), rng.normal(-0.3, 2, 60)]
    R = g.change_point(z)
    assert (R[:1000] >= g.SR_LINE).mean() < 0.1 and (R[1000:] >= g.SR_LINE).any()


def test_wait_equals_now_without_alarm():
    P, _ = walk(700, 40, 5)
    C = np.exp(P)
    C[600:, 0] *= 0.8
    O, days = np.vstack([C[:1], C[:-1]]), pd.bdate_range("2015-01-01", periods=700)
    ev = [(600, 0, "ext")]
    calm = g.wait_trades(C, O, days, ev, np.zeros(700, bool), 0.002, days[0])
    assert len(calm) == 1 and calm["now"][0] == calm["late"][0] and not calm["waited"][0]
    never = g.wait_trades(C, O, days, ev, np.ones(700, bool), 0.002, days[0])
    assert never["late"][0] == 0


def test_missing_days_are_skipped():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 2))
    Y = np.insert(X, 150, np.nan, axis=0)
    a, b = g.speed(X), g.dense(g.speed, Y)
    assert np.isnan(b[150]) and np.allclose(np.delete(b, 150), a, equal_nan=True) and np.isnan(g.speed(Y)[150:170]).all()
