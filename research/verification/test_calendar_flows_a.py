"""合成データでの確認（実際の株価は使わない）。"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location("calendar_flows_a", Path(__file__).with_name("calendar_flows_a.py"))
cf = importlib.util.module_from_spec(spec)
sys.modules["calendar_flows_a"] = cf
spec.loader.exec_module(cf)


def fake(first="2015-01-01", last="2019-12-31", names=40, seed=1, holidays=()):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(first, last).difference(pd.DatetimeIndex(holidays))
    shape = (len(days), names)
    C = 1000 * np.exp(np.cumsum(rng.normal(0, .01, (len(days), 1)) + rng.normal(0, .005, shape), axis=0))
    O = np.vstack([C[:1], C[:-1]]) * np.exp(rng.normal(0, .004, shape))
    f = lambda x: pd.DataFrame(x, index=days, columns=[str(i) for i in range(names)])
    return cf.Prices(f(O), f(C), f(C), f(C).mean(axis=1), f(O).mean(axis=1))


def pos(days, *dates):
    return [days.get_loc(pd.Timestamp(d)) for d in dates]


def test_future_prices_do_not_change_earlier_years():
    px = fake()
    scale = np.where(px.days >= "2018-01-01", np.linspace(1, 3, len(px.days)), 1.0)
    other = cf.Prices(*(x.mul(scale, axis=0) for x in (px.O, px.C, px.P, px.N, px.NO)))
    for which in ("basket", "n225"):
        # 2017年の物差しには、年をまたぐ持ち方が入る。それより前の年は、1つも変わってはいけない
        a, b = (cf.trades(x, which) for x in (px, other))
        assert not a.equals(b)
        a, b = (x[x.end.dt.year < 2017].reset_index(drop=True) for x in (a, b))
        pd.testing.assert_frame_equal(a, b)
        assert len(a) > 50 and a.rule.nunique() == 12


def test_signal_ignores_the_day_itself_and_later():
    px = fake()
    i = 300
    C = px.C.copy()
    C.iloc[i:] *= 0.5
    changed = cf.Prices(px.O, C, C, px.N, px.NO)
    assert cf.fell(px).iloc[: i + 1].equals(cf.fell(changed).iloc[: i + 1])


def test_cutting_data_keeps_dates():
    days = fake().days
    cut = days[days <= "2018-06-29"]
    for f in (cf.sq_days, cf.last_cum_days, cf.etf_days):
        full = [x for x in f(days) if np.max(x) < len(cut)]
        assert f(cut) == full


def test_known_dates():
    # 2016-02-11（木）は祝日。2014年7月のSQは11日。2011年は7月8日（金）が D1 と D2 の両方
    days = pd.bdate_range("2008-01-04", "2019-12-31").difference(pd.DatetimeIndex(["2017-08-11", "2016-02-11"]))
    sq = set(cf.sq_days(days))
    assert set(pos(days, "2017-08-10", "2016-02-12", "2014-07-11", "2019-12-13")) <= sq
    cum = set(cf.last_cum_days(days))
    assert set(pos(days, "2008-03-25", "2018-03-27", "2019-03-26", "2019-09-26")) <= cum
    etf = {days[a].year: (days[a].day, days[b].day) for a, b in cf.etf_days(days)}
    assert etf[2011] == (8, 8) and etf[2017] == (7, 10) and etf[2018] == (6, 10) and etf[2019] == (8, 10)


def test_cost_and_yardstick_by_hand():
    px = fake()
    d = cf.trades(px)
    r = d[d.rule.str.startswith("15-1")].iloc[0]                 # 2015年：D1＝7/8、D2＝7/10
    i, j = pos(px.days, "2015-07-01", "2015-07-10")
    assert (r.day, r.end) == (px.days[i], px.days[j])
    h = j - i
    move = lambda k: (px.C.iloc[k + h] / px.C.iloc[k] - 1).mean()
    others = [k for k in range(len(px.days)) if px.days[k].year == 2015 and abs(k - i) > h]
    gain = -(move(i) - np.mean([move(k) for k in others]))
    assert r.net == pytest.approx(gain - 0.004) and r.fut == pytest.approx(gain - 0.001)
    assert r.own == pytest.approx(-move(i) - 0.004)


def test_down_week_is_compared_with_other_down_weeks():
    px = fake()
    d = cf.trades(px)
    r = d[d.rule.str.startswith("17-3")].iloc[0]
    i, sq, down = px.days.get_loc(r.day), set(cf.sq_days(px.days)), cf.fell(px)
    day = (px.C / px.O - 1).mean(axis=1)
    others = [k for k in range(len(px.days)) if px.days[k].year == r.day.year and down.iloc[k] and k not in sq]
    assert down.iloc[i] and r.net == pytest.approx(day.iloc[i] - day.iloc[others].mean() - 0.004)


def test_planted_effect_is_found_and_noise_is_not():
    px = fake("2001-01-01", seed=3)
    assert {cf.judge(g) for _, g in cf.trades(px).groupby("rule")} <= {"不合格", "保留"}
    C = px.C.copy()
    for i in cf.last_cum_days(px.days):                          # 権利落ちの日に +2% を植える
        C.iloc[i + 1:] *= 1.02
    O = px.O * (C / px.C).shift(1).fillna(1)
    d = cf.trades(cf.Prices(O, C, C, px.N, px.NO))
    assert cf.judge(d[d.rule.str.startswith("16-3")]) == "合格"


def test_dividend_is_added_back_to_nikkei():
    px = fake()
    P = px.C.copy()
    P.iloc[500:] *= 0.98                                         # 500日目に2%の配当落ち
    a = cf.moves(cf.Prices(px.O, px.C, P, px.N, px.NO), "c", 1, "n225")
    b = px.N.shift(-1) / px.N - 1
    assert a.iloc[499] - b.iloc[499] == pytest.approx(0.02, abs=2e-3) and a.iloc[600] == pytest.approx(b.iloc[600])


def test_holiday_rows_are_dropped():
    px = fake()
    V = pd.DataFrame(1.0, index=px.days, columns=px.C.columns)
    V.iloc[10:12, 5:] = 0
    N = px.N.copy()
    N.iloc[[10, 20]] = np.nan                                    # 10日目は両方なし、11日目は日経平均だけ、20日目は出来高だけ
    out = px.days.difference(cf.trading_days(px.C, V, N))
    assert list(out) == [px.days[10], pd.Timestamp("2018-07-16")]


def test_judge_lines():
    def d(values, first=2001):
        end = pd.to_datetime([f"{first + i}-07-10" for i in range(len(values))])
        return pd.DataFrame({"end": end, "net": values})
    good = [0.01, 0.012] * 9
    assert cf.judge(d(good, 2002)) == "保留"                      # 18回では合格にしない
    assert cf.judge(d(good + [0.01], 2001)) == "保留"
    assert cf.judge(d(good + [0.01, 0.012], 2000)) == "合格"
    assert cf.judge(d([-x for x in good])) == "不合格"
