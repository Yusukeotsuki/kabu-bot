"""合成データでの確認（実際の株価は使わない）。"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("names_edges", Path(__file__).with_name("names_edges.py"))
ne = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ne)
CODES = [c for m in ne.SECTORS.values() for c in m][:45]


def fake(n=700, seed=3):
    rng, days = np.random.default_rng(seed), pd.bdate_range("2010-01-04", periods=n)
    r = rng.standard_t(3, (n, len(CODES))) * .01
    C = pd.DataFrame(1000 * np.exp(np.cumsum(r, axis=0)), days, CODES)
    O = C.shift(1).bfill() * np.exp(rng.normal(0, .003, C.shape))
    V = pd.DataFrame(1e5 * np.exp(rng.normal(0, .6, C.shape)), days, CODES)
    S = pd.DataFrame(0.0, days, CODES)
    for k in range(60, n - 5, 25):
        S.iloc[k, k % len(CODES)] = [1.2, 2.0, 3.0, 100.0][k // 25 % 4]
    x = np.exp(np.cumsum(rng.normal(0, .01, n)))
    P = pd.DataFrame({"2593": 2000 * x, "25935": 1500 * x * np.exp(rng.normal(0, .04, n))}, days)
    return O, C, V, S, (P.shift(1).bfill(), P, pd.DataFrame(1e5, days, P.columns))


def run(O, C, V, S, ito, k=None):
    f = lambda x: x if k is None else x.iloc[:k]
    return [ne.read_across(f(O), f(C), f(V)), ne.splits(f(O), f(C), f(S))[0], ne.pair(*map(f, ito), every_open=f(O))[0]]


def test_future_does_not_change_earlier_signals():
    O, C, V, S, ito = fake()
    k = 560
    border = C.index[k - 65]                       # 最長60日の取引が、切った側でも終わっている日まで
    for full, cut in zip(run(O, C, V, S, ito), run(O, C, V, S, ito, k)):
        a, b = (d[d.day < border].reset_index(drop=True) for d in (full, cut))
        assert len(a) > 10
        pd.testing.assert_frame_equal(a, b)
    # あとの日を別の値に書き換えても、前の日の「先に動いた会社」と「買う会社」は同じ
    C2, V2 = C.copy(), V.copy()
    C2.iloc[k:] *= 3
    V2.iloc[k:] *= 9
    early = lambda c, v: [e for e in ne.leaders(c, v) if e["day"] < C.index[k]]
    assert early(C, V) == early(C2, V2)


def test_trades_at_next_open_and_pays_cost():
    O, C, V, S, ito = fake()
    a, b, c = run(O, C, V, S, ito)
    e = next(e for e in ne.leaders(C, V) if e["sign"] < 0)
    r = a[(a.rule == "48c 先の会社が下落・5日") & (a.day == e["day"]) & (a.code == e["sector"])].iloc[0]
    i = C.index.get_loc(e["day"])
    move = O.iloc[i + 6] / O.iloc[i + 1] - 1
    assert r.ex == pytest.approx(-(move[e["quiet"]].mean() - move.mean()) - 0.004)
    r = b[b.rule == "42b 1.5〜10倍・20日"].iloc[0]
    i = C.index.get_loc(r.day)
    move = O.iloc[i + 20] / O.iloc[i] - 1
    assert r.ex == pytest.approx(move[r.code] - move.mean() - 0.004) and 1.5 <= S.at[r.day, r.code] < 10
    r = c[c.rule == "8a 差3%・5日"].iloc[0]
    i, P = C.index.get_loc(r.day), ito[0]
    move = P.iloc[i + 6] / P.iloc[i + 1] - 1
    assert r.ex == pytest.approx(2 * move[r.code] - move.sum() - 0.004)


def test_planted_effect_is_found_with_the_right_sign():
    """先の会社が上がった翌々日から、同じ業種が遅れて上がる作り物を入れると、48a が正になる。"""
    O, C, V, *_ = fake()
    O, C = O.copy(), C.copy()
    for e in ne.leaders(C, V):
        i = C.index.get_loc(e["day"])
        for X in (O, C):
            X.iloc[i + 3:, [X.columns.get_loc(c) for c in e["quiet"]]] *= 1 + .1 * e["sign"]
    d = ne.read_across(O, C, V)
    assert ne.unit_stats(d[d.rule == "48a 先の会社が上昇・5日"])[1] > .02
    assert ne.unit_stats(d[d.rule == "48c 先の会社が下落・5日"])[1] > .02


def test_bad_split_record_is_skipped_and_pair_needs_volume():
    O, C, V, S, ito = fake()
    d, c = next((d, c) for c in S for d in S.index[S[c] == 2])
    O2 = O.copy()
    O2.at[d, c] = C[c].loc[:d].iloc[-2] / 2
    assert (c, str(d.date())) in ne.splits(O2, C, S)[1]
    P, Q, W = ito
    first = ne.pair(P, Q, W)[0].iloc[0]
    W = W.copy()
    W.iloc[C.index.get_loc(first.day) + 1, 0] = 0
    r = ne.pair(P, Q, W)[0]
    assert not ((r.day == first.day) & (r.rule == first.rule)).any()


def test_seasons():
    got = [ne.season(pd.Timestamp(x)) for x in ("2015-01-19", "2015-01-20", "2015-02-20", "2015-02-21", "2015-11-20")]
    assert got == [None, "2015-01", "2015-01", None, "2015-10"]
