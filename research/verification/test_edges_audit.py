"""edges_audit.py のテスト。作り物のデータだけを使う（株価ではない）。"""
import importlib.util
from types import SimpleNamespace

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("edges_audit", "research/verification/edges_audit.py")
ea = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ea)


def fake(seed=0, names=40, bump=None):
    rng, days = np.random.default_rng(seed), ea.sessions()
    n = len(days)
    m = rng.normal(0, 0.012, n)
    if bump is not None:
        m = m + bump(days)
    r = m[:, None] + rng.normal(0, 0.015, (n, names))
    C = 100 * np.exp(np.cumsum(r, 0))
    O = np.vstack([C[:1], C[:-1]]) * np.exp(r * 0.3 + rng.normal(0, 0.001, r.shape))
    f = lambda x: pd.DataFrame(x, index=days, columns=[str(i) for i in range(names)])
    H = np.maximum(O, C)
    return f(O), f(C), f(np.ones_like(C)), f(H), pd.Series(C.mean(1), index=days)


def data(x):
    return ea.Data(*x, x[1].index)


def test_calendar():
    d = ea.sessions()
    a = ea.anchors(d)
    assert len(d) == 4906
    assert len(a["H"]) == 37 and len(a["D"]) == 153               # 提案017の暦の確認と同じ数
    assert d[a["L"][0]] == pd.Timestamp("2000-01-31")


def test_planted_month_end_effect_is_found():
    base = fake(1)
    d = data(base)
    a = ea.anchors(d.days)
    add = np.zeros(len(d.days))
    mv = np.r_[np.nan, ea.move(d, a["L"])]
    for l in a["L"][mv <= -0.03]:
        add[l - 2:l + 1] += 0.01
    d2 = data(fake(1, bump=lambda days: add))
    t = ea.thirteen(d2, ea.Windows(d2), a)["19-1"]
    s = ea.tstat(ea.excess(d2, ea.Windows(d2), t))
    assert s["mean"] > 0.015 and s["t"] > 3


def test_signal_ignores_later_prices():
    x = fake(2)
    d = data(x)
    a = ea.anchors(d.days)
    cut = a["L"][100] - 4                                           # この月の合図を決める日
    y = [v.copy() for v in x]
    for v in y[:2]:
        v.iloc[cut + 1:] *= 1.5
    d2 = data(y)
    p, q = (ea.move(z, a["L"])[:100] for z in (d, d2))
    assert np.allclose(p, q, equal_nan=True)


def test_yard_excludes_buy_days():
    d = data(fake(3))
    w = ea.Windows(d)
    b = np.array([300, 600])
    v = w.get("O", 3)
    want = [np.mean([v[k] for k in range(c - 250, c + 251) if k not in (300, 600)]) for c in b]
    assert np.allclose(w.yard("O", 3, b), want)


def test_broken_month_is_flagged():
    O, C, V, H, n = fake(4)
    k = (O.index.year == 2008) & (O.index.month == 3)
    O.loc[k] = C.shift(1).loc[k]
    d = data((O, C, V, H, n))
    assert d.broken == {200803}


def test_reports_run():
    x = fake(5, names=45)
    d = data(x)
    text = "\n".join(ea.quality(d) + ea.part_a(d, 5) + ea.part_b(d, SimpleNamespace(dividends=None, splits=None)))
    assert "主張A" in text and "主張B" in text
    p = SimpleNamespace(closes=x[1], opens=x[0], codes=lambda w: list(x[1].columns), cost=0.002,
                        index_closes=pd.DataFrame({"^N225": x[4]}), index_opens=pd.DataFrame({"^N225": x[4]}))
    ea.part_c(p, d)
