"""提案017の確認（作り物のデータだけ。実際の株価は使わない）。"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("calendar_flows_b", Path(__file__).with_name("calendar_flows_b.py"))
cf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cf)


def tokyo(first="2010-01-04", last="2015-12-30"):
    """作り物の営業日：平日から、年末年始と5月3〜6日を除いたもの。"""
    d = pd.bdate_range(first, last)
    return d[~(((d.month == 1) & (d.day <= 3)) | ((d.month == 12) & (d.day == 31)) | ((d.month == 5) & d.day.isin([3, 4, 5, 6])))]


def fake(seed=1, names=40):
    days, rng = tokyo(), np.random.default_rng(seed)
    n = len(days)
    market = np.cumsum(rng.normal(0, .012, n))[:, None]
    C = pd.DataFrame(1000 * np.exp(market + np.cumsum(rng.normal(0, .005, (n, names)), axis=0)), index=days)
    O = C.shift(1).bfill() * np.exp(rng.normal(0, .004, (n, 1)))
    us = cf.rule_sessions("2009-12-01", "2015-12-31")
    return days, O, C, us


def test_future_does_not_change_earlier_trades():
    days, O, C, us = fake()
    full = cf.trades(days, us, us, cf.stock_grid(O, C))
    k = 900
    O2, C2 = O.copy(), C.copy()
    O2.iloc[k:] *= np.random.default_rng(2).uniform(.5, 1.5, O2.iloc[k:].shape)      # k 日目から先を、でたらめに変える
    C2.iloc[k:] *= np.random.default_rng(3).uniform(.5, 1.5, C2.iloc[k:].shape)
    other = cf.trades(days, us, us, cf.stock_grid(O2, C2))
    early = lambda t: t[t.day < days[k]].reset_index(drop=True)
    pd.testing.assert_frame_equal(early(full), early(other))
    assert set(full.rule) == set(cf.NAMES) and len(early(full)) > 250


def test_price_signals_are_known_before_the_trade():
    days, O, C, us = fake()
    t = cf.trades(days, us, us, cf.stock_grid(O, C))
    priced = t[t.known >= 0]
    assert set(priced.rule) == {"19-1", "19-2", "19-3", "22-4"}
    assert (priced.known < priced.a).all() and (priced.a % 2 == 0).all()             # 合図は終値、売買は次の始値から
    assert (t.a < t.b).all()


def test_cost_direction_and_yardstick():
    n = 600
    g = cf.Grid(np.full(n, .001), np.full(n, .002))                                  # 毎日同じだけ上がる：差は費用のぶんだけマイナス
    t = pd.DataFrame({"rule": ["x", "x", "y"], "day": pd.bdate_range("2012-01-02", periods=3), "a": [601, 701, 801], "b": [603, 703, 803],
                      "sign": [1, 1, -1]})
    s = cf.score(t, g)
    assert s.ex.to_numpy() == pytest.approx([-cf.COST] * 3)
    one = 1.001 * 1.002 - 1
    assert s.raw.to_numpy() == pytest.approx([one - .004, one - .004, -one - .004])


def test_yardstick_leaves_out_the_events():
    n = 600
    day = np.zeros(n)
    day[300] = .05
    t = pd.DataFrame({"rule": ["x"], "day": [pd.Timestamp("2012-01-02")], "a": [600], "b": [601], "sign": [1]})
    s = cf.score(t, cf.Grid(np.zeros(n), day))
    assert s.base.iloc[0] == pytest.approx(0) and s.ex.iloc[0] == pytest.approx(.05 - .004)


def test_us_monday_holiday_maps_to_tokyo_tuesday():
    days = pd.bdate_range("2015-01-12", "2015-01-23")
    us = cf.rule_sessions("2015-01-02", "2015-01-30")                                # 1月19日（月）が休み
    assert list(days[cf.quiet(days, us)]) == [pd.Timestamp("2015-01-20")]
    without = days.drop(pd.Timestamp("2015-01-20"))                                  # 東京も火曜が休みなら、水曜の朝には米国の火曜の終値がある
    assert not cf.quiet(without, us).any()


def test_us_holiday_rules():
    h = [str(d.date()) for d in cf.us_holidays([2011, 2015, 2016])]
    assert h == ["2011-01-17", "2011-02-21", "2011-04-22", "2011-05-30", "2011-07-04", "2011-09-05", "2011-11-24", "2011-12-26",
                 "2015-01-01", "2015-01-19", "2015-02-16", "2015-04-03", "2015-05-25", "2015-07-03", "2015-09-07", "2015-11-26", "2015-12-25",
                 "2016-01-01", "2016-01-18", "2016-02-15", "2016-03-25", "2016-05-30", "2016-07-04", "2016-09-05", "2016-11-24", "2016-12-26"]


def test_dates_of_month_and_closure_trades():
    days, O, C, us = fake()
    t = cf.trades(days, us, us, cf.stock_grid(O, C))
    r = t[(t.rule == "18-1") & (t.out.dt.to_period("M") == "2013-08")].iloc[0]
    assert (r.day, r.out) == (pd.Timestamp("2013-07-30"), pd.Timestamp("2013-08-05"))
    r = t[(t.rule == "18-3") & (t.out.dt.to_period("M") == "2013-08")].iloc[0]
    assert (r.day, r.out) == (pd.Timestamp("2013-07-31"), pd.Timestamp("2013-08-09"))
    assert (days[cf.closures(days) + 1] - days[cf.closures(days)]).days.min() == 5   # 取引のない日が4日以上
    assert not any(days[cf.closures(days)].month.isin([3, 7, 9]))
    e = t[t.rule.isin(["19-1", "19-2"])]
    last = pd.Series(days, days).groupby(days.to_period("M")).last()
    assert (e.out.to_numpy() == last[e.out.dt.to_period("M")].to_numpy()).all()


def test_missing_day_is_not_a_zero_return():
    g = cf.Grid([.01, np.nan, .01], [.0, .0, .0])
    assert np.isnan(g.ret(1, 3)) and g.ret(3, 5) == pytest.approx(.01)


def test_tokyo_calendar():
    d = cf.tokyo_sessions()
    assert len(d) == 4906 and d[0] == pd.Timestamp("2000-01-04") and d[-1] == pd.Timestamp("2019-12-30")
    have = lambda x: pd.Timestamp(x) in d
    assert have("2010-07-20") and have("2015-12-25") and have("2016-07-11")          # Yahoo に行がなかった営業日
    assert not have("2005-11-03") and not have("2006-07-17") and not have("2018-07-16")  # Yahoo に行があった休み
    assert len(cf.closures(d)) == 37


def test_falling_elsewhere_stays_away_from_month_end_and_future():
    days, O, C, us = fake()
    g = cf.stock_grid(O, C)
    x = cf.falling_elsewhere(days, g)
    ends = {last for _, last in cf.months(days)}
    assert len(x) > 20 and (x.known < x.a).all() and (x.a.diff().dropna() >= 8).all()
    assert not any(e - 3 <= i <= e for a, b in zip(x.a, x.b) for i in range(a // 2, b // 2 + 1) for e in ends)
    assert (g.ret(x.known.to_numpy() - 34, x.known.to_numpy()) <= -cf.MONTH_MOVE).all()
    t = cf.trades(days, us, us, g)
    assert cf.extra_19(t, days, g, cf.score(t[t.rule == "19-1"], g))
