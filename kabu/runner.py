"""バックテストと日々の模擬売買。どちらも同じシミュレーターを日付順に進めるだけ。"""

from __future__ import annotations

import json
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 以前
    import tomli as tomllib

import pandas as pd

from .metrics import compute_metrics
from .sim import Costs, Risk, Simulator
from .strategies import Strategy, build_all


def load_config(path: str | Path = "config.toml") -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def new_sim(cfg: dict, state: dict | None = None) -> Simulator:
    return Simulator(
        initial_cash=cfg["account"]["initial_cash"],
        lot_size=cfg["account"]["lot_size"],
        costs=Costs(cfg["costs"]["commission_bps"], cfg["costs"]["slippage_bps"]),
        risk=Risk(cfg["risk"]["max_positions"], cfg["risk"]["max_position_weight"],
                  cfg["risk"]["max_drawdown_stop"]),
        state=state,
    )


def run_dates(sim: Simulator, strategy: Strategy, opens: pd.DataFrame, closes: pd.DataFrame,
              universe: list[str], benchmark: str, dates) -> None:
    """dates の各営業日について、順位づけ（必要な日だけ）と1日分の処理を行う。"""
    closes_u = closes[universe]
    bench = closes[benchmark]
    pos = {d: i for i, d in enumerate(closes.index)}
    for d in dates:
        i = pos[d]
        ds = d.strftime("%Y-%m-%d")
        ranked = None
        if not sim.halted and strategy.is_rebalance_day(sim.last_date, ds):
            # 今日の終値までしか渡さない。約定は翌営業日の始値。
            ranked = strategy.rank(closes_u.iloc[: i + 1], bench.iloc[: i + 1])
        sim.step(ds, opens.iloc[i].to_dict(), closes.iloc[i].to_dict(), ranked)


def _assumptions(cfg: dict) -> dict:
    return {
        "initial_cash": cfg["account"]["initial_cash"],
        "lot_size": cfg["account"]["lot_size"],
        "commission_bps": cfg["costs"]["commission_bps"],
        "slippage_bps": cfg["costs"]["slippage_bps"],
        "max_positions": cfg["risk"]["max_positions"],
        "max_drawdown_stop": cfg["risk"]["max_drawdown_stop"],
    }


def _benchmark_series(closes: pd.DataFrame, benchmark: str, dates, initial: float) -> dict:
    b = closes[benchmark].ffill().loc[dates]
    eq = (initial * b / b.iloc[0]).round(2)
    history = [[d.strftime("%Y-%m-%d"), float(v), 0.0] for d, v in eq.items()]
    return {"name": "benchmark", "label": f"基準（{benchmark} を買って持つだけ）",
            "history": history,
            "metrics": compute_metrics(history, [], 0.0, initial)}


def _strategy_result(strategy: Strategy, sim: Simulator, names: dict[str, str]) -> dict:
    s = sim.state
    positions = [{"code": c, "name": names.get(c, ""), "shares": p["shares"],
                  "value": round(p["shares"] * s["last_close"].get(c, p["avg_cost"]))}
                 for c, p in s["positions"].items()]
    return {"name": strategy.name, "label": strategy.label, "history": s["history"],
            "metrics": compute_metrics(s["history"], s["trades"], s["costs_paid"],
                                       s["initial_cash"]),
            "halted_on": s["halted_on"], "positions": positions, "trades": s["trades"],
            "pending_buys": [f"{c} {names.get(c, '')}".strip() for c, _ in s["pending_buys"]],
            "pending_sells": [f"{c} {names.get(c, '')}".strip() for c in s["pending_sells"]]}


def run_backtest(cfg: dict, opens: pd.DataFrame, closes: pd.DataFrame, universe: list[str],
                 names: dict[str, str], data_label: str, is_synthetic: bool) -> dict:
    benchmark = cfg["data"]["benchmark"]
    strategies = build_all(cfg["strategies"])
    warmup = max(st.min_history() for st in strategies) + 1
    if len(closes) <= warmup + 20:
        raise RuntimeError(f"株価データが短すぎます（{len(closes)}日分）。{warmup + 20}日以上必要です。")
    dates = closes.index[warmup:]
    results = []
    for st in strategies:
        sim = new_sim(cfg)
        run_dates(sim, st, opens, closes, universe, benchmark, dates)
        results.append(_strategy_result(st, sim, names))
    return {
        "mode": "backtest", "data_label": data_label, "is_synthetic": is_synthetic,
        "period": [dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d")],
        "universe_size": len(universe), "assumptions": _assumptions(cfg),
        "benchmark": _benchmark_series(closes, benchmark, dates, cfg["account"]["initial_cash"]),
        "strategies": results,
    }


def settled_cutoff(now: datetime | None = None) -> pd.Timestamp:
    """終値が確定している最後の日付。東証の取引終了（15:30）後の16時より前は前日までとする。

    取引時間中に実行すると、その日の株価はまだ途中の値。それを終値として記録すると
    取り消せないので、確定前の日は処理しない。
    """
    now = (now or datetime.now(ZoneInfo("Asia/Tokyo"))).astimezone(ZoneInfo("Asia/Tokyo"))
    day = now.date() if now.time() >= time(16, 0) else now.date() - timedelta(days=1)
    return pd.Timestamp(day)


def run_paper(cfg: dict, opens: pd.DataFrame, closes: pd.DataFrame, universe: list[str],
              names: dict[str, str], data_label: str, is_synthetic: bool = False,
              now: datetime | None = None) -> dict:
    """保存してある状態から、まだ処理していない営業日だけを進める。何度実行しても同じ結果になる。"""
    cutoff = settled_cutoff(now)
    opens, closes = opens[opens.index <= cutoff], closes[closes.index <= cutoff]
    if closes.empty:
        raise RuntimeError("終値が確定した営業日のデータがありません。")
    benchmark = cfg["data"]["benchmark"]
    state_dir = Path(cfg["paper"]["state_dir"])
    state_dir.mkdir(parents=True, exist_ok=True)
    results, starts = [], []
    for st in build_all(cfg["strategies"]):
        path = state_dir / f"{st.name}.json"
        if path.exists():
            sim = new_sim(cfg, json.loads(path.read_text(encoding="utf-8")))
            dates = closes.index[closes.index > pd.Timestamp(sim.last_date)]
        else:
            sim = new_sim(cfg)
            dates = closes.index[-1:]      # 初回は最新の営業日から開始
        run_dates(sim, st, opens, closes, universe, benchmark, dates)
        path.write_text(json.dumps(sim.state, ensure_ascii=False), encoding="utf-8")
        results.append(_strategy_result(st, sim, names))
        starts.append(sim.state["history"][0][0])
    start = pd.Timestamp(min(starts))
    dates = closes.index[closes.index >= start]
    return {
        "mode": "paper", "data_label": data_label, "is_synthetic": is_synthetic,
        "period": [dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d")],
        "universe_size": len(universe), "assumptions": _assumptions(cfg),
        "benchmark": _benchmark_series(closes, benchmark, dates, cfg["account"]["initial_cash"]),
        "strategies": results,
    }
