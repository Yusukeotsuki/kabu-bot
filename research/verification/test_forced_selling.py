"""提案013の計算の確認。株価は作り物。"""
import numpy as np
import pandas as pd
import pytest

from research.verification import forced_selling as fs


def market(n=700, k=60, seed=1):
    rng = np.random.default_rng(seed)
    C = 1000 * np.cumprod(1 + rng.normal(0, 0.03, (n, k)), axis=0)
    V = 1e6 * np.exp(rng.normal(0, 0.9, (n, k)))
    return C, np.vstack([C[:1], C[:-1]]) * (1 + rng.normal(0, 0.002, (n, k))), V, pd.bdate_range("2015-01-05", periods=n)


def past(C):
    P = np.full_like(C, np.nan)
    P[250:] = C[250:] / C[:-250] - 1
    return P


def test_wave_start_and_end_on_a_planted_case():
    n = 400
    C, V = np.full((n, 1), 1000.0), np.full((n, 1), 1e6)
    C[300:310, 0] = np.linspace(950, 700, 10)
    C[310:, 0] = 710.0
    V[305:312, 0] = 5e6
    (j, s, e), = fs.waves(C, V, -0.20)
    loss, v5, base = fs.holders(C, V)
    assert loss[s, 0] <= -0.20 < loss[s - 1, 0] and v5[s, 0] >= 2 * base[s, 0]
    assert v5[e, 0] <= v5[s:e + 1, 0].max() / 2 and C[e - 4:e + 1, 0].min() >= C[s:e - 4, 0].min() and 5 <= e - s <= 40
    assert fs.waves(C, np.full((n, 1), 1e6), -0.20) == []                 # 出来高が増えなければ、波ではない


def test_no_look_ahead():
    C, O, V, days = market()
    full = [w for d in fs.DEPTHS for w in fs.waves(C, V, d)]
    assert len([w for w in full if w[2]]) > 10
    for cut in (450, 600):
        part = {(j, s): e for j, s, e in fs.waves(C[:cut], V[:cut], -0.20)}
        for j, s, e in fs.waves(C, V, -0.20):
            if s < cut:
                assert (j, s) in part and part[(j, s)] == (e if e is not None and e < cut else None)
        a, b = (fs.date_trades(C[:m], O[:m], days[:m], past(C[:m]), 20, 0.002, days[0]) for m in (cut, 700))
        both = a.merge(b, on="day")
        assert len(a) and len(both) >= len(a) - 1 and np.allclose(both["ex_x"], both["ex_y"])


def test_trade_uses_next_open_and_costs():
    C, O, V, days = market()
    t = fs.trade(O, past(C), 400, 3, 20, 0.002)
    every = O[421] / O[401] - 1
    assert t["ret"] == pytest.approx((1 + every[3]) * 0.998 / 1.002 - 1) and t["ex"] == pytest.approx(t["ret"] - every.mean())
    near = sorted((abs(past(C)[400, x] - past(C)[400, 3]), x) for x in range(60) if x != 3)[:5]
    assert t["twin"] == pytest.approx(t["ret"] - np.mean([every[x] for _, x in near]))
    assert fs.trade(O, past(C), 690, 3, 20, 0.002) is None and fs.trade(O, past(C), None, 3, 20, 0.002) is None


def test_december_day_follows_settlement_rule():
    days = pd.DatetimeIndex([d for d in pd.bdate_range("2017-12-01", "2020-01-20") if not (d.month == 12 and d.day == 31) and not (d.month == 1 and d.day <= 3)])
    got = {days[k].strftime("%Y-%m-%d") for k, m in fs.decision_days(days) if m == 12}
    assert got == {"2017-12-26", "2018-12-25", "2019-12-26"}
    assert all(days[k + 1].month != m for k, m in fs.decision_days(days) if m != 12)


def test_recount_matches():
    C, O, V, days = market()
    a, dec = fs.again(C, O, V, days, days[0], 0.002)
    b = fs.wave_trades(O, days, past(C), fs.waves(C, V, -0.20), 20, 0.002, days[0])
    assert len(a) == len(b) > 10 and np.allclose(np.sort(a["ex"]), np.sort(b["ex"]))
    d = fs.date_trades(C, O, days, past(C), 20, 0.002, days[0])
    assert np.allclose(d.loc[d["month"] == 12, "ex"], dec)


def test_judge():
    good = pd.Series([0.02, 0.03, 0.02, 0.025, 0.03])
    assert fs.judge(good, good, good, dict(mean=0.01, t=2.5))[0]
    for bad in ((good - 0.03, good, good, dict(mean=0.01, t=2.5)), (good, -good, good, dict(mean=0.01, t=2.5)), (good, good, -good, dict(mean=0.01, t=2.5)), (good, good, good, dict(mean=0.01, t=1.5))):
        assert not fs.judge(*bad)[0]
