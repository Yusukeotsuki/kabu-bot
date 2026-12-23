"""元手を回す計算（rebound_money.py）を、手で計算できる架空の値で確かめる。"""
import importlib.util

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("money", "research/verification/rebound_money.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_one_trade_by_hand():
    C = np.full((40, 2), 100.)
    C[10:14, 0] = 80.                                   # 10日目に急落、14日目に戻る
    O = C.copy()
    O[14, 0] = 80.
    flat = np.ones(40)
    eq, n, use = m.run(C, O, flat, flat, {10: [0]}, 0, False)
    assert n == 1 and eq[9] == 1 and eq[-1] == pytest.approx(.8 + .2 * 1.25 * .998 / 1.002)
    assert use == pytest.approx(4 / 5 / 40)             # 11日目に買い、14日目の終値で決めて15日目に売る


def test_idle_money_follows_the_etf_and_nothing_is_created():
    C = np.full((30, 1), 100.)
    ic = np.linspace(1, 2, 30)
    eq, n, _ = m.run(C, C, ic, ic, {}, 0, True)
    assert n == 0 and eq[-1] == pytest.approx(2 * .998)
    eq, n, _ = m.run(C, C, np.ones(30), np.ones(30), {5: [0]}, 0, True)
    assert n == 1 and .99 < eq[-1] < .998              # 値動きがなければ、費用のぶんだけ減る
