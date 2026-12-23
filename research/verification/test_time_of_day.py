"""合成データでの確認（実際の株価は使わない）。"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("time_of_day", Path(__file__).with_name("time_of_day.py"))
td = importlib.util.module_from_spec(spec)
spec.loader.exec_module(td)


def fake(n=700, seed=3):
    rng, days = np.random.default_rng(seed), pd.bdate_range("2014-01-01", periods=n)
    codes = list(td.ADR)[:3] + [f"X{i}" for i in range(37)]
    shape = (n, len(codes))
    gap = rng.normal(0, .02, shape) + rng.normal(0, .012, (n, 1))
    day = rng.normal(0, .01, shape)
    C = pd.DataFrame(1000 * np.exp(np.cumsum(gap + day, axis=0)), index=days, columns=codes)
    O = C / np.exp(day)
    V, div = pd.DataFrame(1e6, index=days, columns=codes), pd.DataFrame(0.0, index=days, columns=codes)
    div.iloc[300, 0] = 10.0
    # 米国の終値（日付は1日前）が、翌朝の東京の始値をほぼ言い当てる
    adr = {c: ((O[c].shift(-1) / 100 * np.exp(rng.normal(0, .01, n))).dropna(), pd.Series(1e6, days)) for c in codes[:3]}
    return O, C, V, div, adr, pd.Series(100.0, days)


def cut(data, k):
    O, C, V, div, adr, fx = data
    last = O.index[k - 1]
    return O[:k], C[:k], V[:k], div[:k], {c: (a[a.index < last], v[v.index < last]) for c, (a, v) in adr.items()}, fx[:k]


def test_future_does_not_change_earlier_trades():
    data = fake()
    k = 600
    full, short = td.everything(*data), td.everything(*cut(data, k))
    edge = data[0].index[k - 60]                      # 1か月持つ取引が終わっている日まで
    a, b = (x[x.day < edge].sort_values(["rule", "code", "day"]).reset_index(drop=True) for x in (full, short))
    pd.testing.assert_frame_equal(a, b)
    assert set(a.rule) == set(td.NAMES)


def test_changed_future_prices_do_not_change_signals():
    O, C, V, div, adr, fx = fake()
    k = 500
    O2, C2 = O.copy(), C.copy()
    O2.iloc[k:] *= 3
    C2.iloc[k:] *= 3
    C2.iloc[k - 1] *= 1.5                              # 前の日の終値。その日の始値の合図には使えない
    r1, m1 = td.adr_signals(O, C, V, div, adr, fx)
    r2, m2 = td.adr_signals(O2, C2, V, div, adr, fx)
    pd.testing.assert_frame_equal(r1[:k], r2[:k])
    pd.testing.assert_frame_equal(m1[:k], m2[:k])


def test_costs_and_prices():
    data = fake()
    O, C, V = data[:3]
    d = td.everything(*data)
    mid = C / O - 1
    r = d[d.rule == "50-1"].iloc[0]
    assert r.ex == pytest.approx(mid.loc[r.day, r.code] - mid.loc[r.day].mean() - 0.004)
    r = d[d.rule == "50-3"].iloc[0]                   # 空売りは向きが逆。費用は同じように引く
    assert r.ex == pytest.approx(-(mid.loc[r.day, r.code] - mid.loc[r.day].mean()) - 0.004)
    r = d[d.rule == "7-2"].iloc[0]
    i = O.index.get_loc(r.day)
    five = C.iloc[i + 4] / O.iloc[i] - 1
    assert r.ex == pytest.approx(five[r.code] - five.mean() - 0.004)
    r = d[d.rule == "49-1"].iloc[5]
    i = O.index.get_loc(r.day)
    assert r.ex == pytest.approx((O.iloc[i + 1] / C.iloc[i]).mean() - (C.iloc[i + 1] / C.iloc[i]).mean() - 0.004)
    assert np.allclose(d.gross - d.ex, 0.004 * d.turn.fillna(1.0))
    assert np.allclose(d[d.rule == "49-4"].gross - d[d.rule == "49-4"].ex, 0.004)


def test_monthly_rank_pays_full_cost_first_and_only_for_changes_later():
    d = td.everything(*fake())
    g = d[d.rule == "49-3"]
    assert g.turn.iloc[0] == 1.0 and 0 < g.turn.iloc[1:].mean() < 0.6 and not g.day.dt.to_period("M").duplicated().any()


def test_only_us_closes_after_the_last_tokyo_close_are_used():
    days = pd.DatetimeIndex(["2015-01-05", "2015-01-06", "2015-01-07", "2015-01-09"])
    us = pd.Series(np.arange(30, dtype=float) + 1, pd.bdate_range(end="2015-01-06", periods=30))
    x = td.implied(days, us, pd.Series(1e9, us.index), pd.Series(1.0, days))
    # 6日の朝は米国の5日、7日の朝は米国の6日。9日の朝は、東京の前の引け（7日）より後の米国の終値がないので使わない
    assert np.isnan(x.iloc[0]) and list(x.iloc[1:3]) == [29, 30] and np.isnan(x.iloc[3])


def test_days_near_the_ex_date_are_skipped():
    O, C, V, div, adr, fx = fake()
    rich, _ = td.adr_signals(O, C, V, div, adr, fx)
    assert rich.iloc[295:306, 0].isna().all() and rich.iloc[310:320, 0].notna().all()


def test_planted_reversal_is_found_and_noise_is_not():
    data = fake()
    assert all(td.judge(g) != "合格" for _, g in td.everything(*data).groupby("rule"))
    O, C = data[0].copy(), data[1].copy()
    own = (O / C.shift(1) - 1)
    own = own.sub(own.median(axis=1), axis=0)
    C2 = O * (C / O) * np.where(own <= -0.03, 1.02, 1.0)      # 戻りを植えこむ（翌日の夜の計算は、もとの値のまま）
    x = pd.concat(td.far_open(O, C2, data[2]))
    assert monthly_mean(x, "50-1") > 0.005


def monthly_mean(d, rule):
    return td.monthly(d[d.rule == rule])[1]


# ---- 点検（結果を見たあとに足した） ----

spec2 = importlib.util.spec_from_file_location("time_of_day_audit", Path(__file__).with_name("time_of_day_audit.py"))
au = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(au)


def test_audit_rebuilds_the_same_trades():
    data = fake()
    d = td.everything(*data)
    a = d[d.rule == "50-2"].drop(columns="turn").reset_index(drop=True)
    pd.testing.assert_frame_equal(a, au.rule_50_2(*data[:3]).reset_index(drop=True))


def test_stale_opens_create_a_false_gain_and_the_audit_removes_it():
    """戻りのない作り物で、始値の半分を前日の終値にすると、見かけの得が出る。除くと消える。"""
    rng, n = np.random.default_rng(0), 600
    days = pd.bdate_range("2014-01-01", periods=n)
    market = np.where(rng.random(n) < .1, -.07, 0.007)[:, None]
    night, day = market + rng.normal(0, .003, (n, 60)), rng.normal(0, .005, (n, 60))
    C = pd.DataFrame(1000 * np.cumprod((1 + night) * (1 + day), axis=0), index=days, columns=[f"X{i}" for i in range(60)])
    O = C / (1 + day)
    O.iloc[:, :31] = C.shift(1).iloc[:, :31]
    V = pd.DataFrame(1e6, index=days, columns=C.columns)
    assert td.monthly(au.rule_50_2(O, C, V))[1] > 0.01
    assert len(au.rule_50_2(O, C, V, use=~au.stale(O, C))) == 0
    assert len(au.broken_months(O, C)) > 20
