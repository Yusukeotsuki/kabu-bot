"""きっかけの過去検証（kabu/trigger_study.py）の確認。株価と出来高は作り物。"""

import numpy as np
import pandas as pd
import pytest

from kabu import signals, trigger_study

CFG = {
    "account": {"initial_cash": 3_000_000, "lot_size": 100},
    "costs": {"commission_bps": 10, "slippage_bps": 10},
    "risk": {"max_positions": 5, "max_position_weight": 0.25, "max_drawdown_stop": 0.25},
    "data": {"benchmark": "1306"},
    "accounts": {"trigger": {"hold_days": 20}},
    "research": {"triggers_start": "2023-06-01"},
}
CODES = [f"S{i:02d}" for i in range(30)]


def market(n=900, seed=1, drift=0.0):
    """ときどき大きく動く株価。drift を入れると、大きく上がった日の翌日からしばらく上がり続ける。"""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end="2026-12-11", periods=n)
    rets = rng.normal(0.0002, 0.006, (n, len(CODES)))
    jumps = rng.random((n, len(CODES))) < 0.01
    rets[jumps] += 0.05
    if drift:
        for k in range(1, 11):                                # 飛んだ日のあと10営業日、少しずつ上がる
            rets[k:][jumps[:-k]] += drift
    closes = pd.DataFrame(1000 * np.cumprod(1 + rets, axis=0), index=idx, columns=CODES)
    opens = closes.shift(1).fillna(1000.0)
    volumes = pd.DataFrame(1_000_000.0, index=idx, columns=CODES)
    return opens, closes, volumes


def test_forward_excess_is_next_open_to_hth_close_minus_the_universe_average():
    opens, closes, _ = market(200)
    x = trigger_study.forward_excess(opens, closes, 5)
    i = 100
    raw = closes.iloc[i + 5] / opens.iloc[i + 1] - 1
    assert x.iloc[i]["S03"] == pytest.approx(raw["S03"] - raw.mean())
    assert x.iloc[-5:].isna().all().all()                     # まだ結果が出ていない日は欠損


def test_event_study_finds_planted_drift_and_nothing_without_it():
    flat = trigger_study.event_study(*market(drift=0.0), CODES, "2023-06-01")
    cont = trigger_study.event_study(*market(drift=0.004), CODES, "2023-06-01")
    assert flat["kinds"]["up"][5]["n"] > 50 and abs(flat["kinds"]["up"][5]["t"]) < 3
    assert cont["kinds"]["up"][5]["mean"] > 0.01 and cont["kinds"]["up"][5]["t"] > 5
    assert len(cont["grid"]) == 6 and set(cont["periods"]) == {"〜2012年", "2013〜2019年", "2020年〜"}


def test_simulation_uses_the_live_rules_and_costs_never_help():
    opens, closes, volumes = market(drift=0.004)
    base = trigger_study.simulate(CFG, opens, closes, volumes, CODES, "2023-06-01", 20)
    dear = trigger_study.simulate(CFG, opens, closes, volumes, CODES, "2023-06-01", 20, cost_mult=2.0)
    late = trigger_study.simulate(CFG, opens, closes, volumes, CODES, "2023-06-01", 20, lag=1)
    assert base["metrics"]["n_trades"] > 20 and base["metrics"]["total_return"] > 0      # 動きが続くように作ってある
    assert dear["metrics"]["total_return"] < base["metrics"]["total_return"]
    assert late["metrics"]["n_trades"] > 0 and 0 < base["invested_avg"] <= 1
    # あとの日の株価を変えても、それより前の資産は変わらない
    cut = 700
    o2, c2 = opens.copy(), closes.copy()
    c2.iloc[cut:] *= 0.5
    o2.iloc[cut + 1:] *= 0.5
    part = trigger_study.simulate(CFG, o2, c2, volumes, CODES, "2023-06-01", 20)
    first = closes.index.get_indexer([pd.Timestamp(base["start"])])[0]
    assert part["yearly"][2024] == base["yearly"][2024] and cut - first > 300


def test_run_and_report_on_synthetic_prices(tmp_path):
    opens, closes, volumes = market()
    closes["1306"], opens["1306"], volumes["1306"] = closes[CODES].mean(axis=1), opens[CODES].mean(axis=1), 1e6
    frames = {"Open": opens, "High": np.maximum(opens, closes), "Close": closes, "Volume": volumes}
    res = trigger_study.run(frames, {"fetched_on": "合成"}, CFG, CODES, CODES[:5])
    assert res["sets"]["original"]["n"] == 25 and res["sets"]["all"]["n"] == 30 and res["data"]["has_volume"]
    assert res["rules"]["move_z"] == signals.MOVE_Z and res["rules"]["hold_days"] == 20
    text = trigger_study.to_markdown(res)
    assert "合成" in text and "もとの大型株 25 銘柄" in text and "数字は、この結果を見ても変えていない" in text
    trigger_study.write(res, tmp_path)
    assert (tmp_path / "research_triggers.json").exists()
