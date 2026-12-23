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

from types import SimpleNamespace

from . import accounts, decisions, signals
from .metrics import compute_metrics
from .sim import Costs, Risk, Simulator
from .strategies import Strategy, build_all

# 戦略の順位表ではなく、きっかけで動く口座（kabu/accounts.py）。config.toml の [accounts.名前] で有効にする
ACCOUNT_LABELS = {"trigger": "きっかけに機械的に従う", "claude": "Claude が選ぶ",
                  "claude_tech": "テクニカルの候補から Claude が選ぶ",
                  "claude_rebound": "急落リバウンド"}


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


def _equal_weight_series(closes: pd.DataFrame, universe: list[str], dates, initial: float) -> dict:
    """対象の全銘柄を、初日に同額ずつ買って持ち続けた場合（1株未満も買える前提、コストなし、入れ替えなし）。

    何も選ばなかった場合の物差し。対象の銘柄は指数より良く出やすいので、指数だけと比べると甘くなる。
    """
    px = closes[universe].ffill().loc[dates]
    ok = px.iloc[0].notna() & (px.iloc[0] > 0)
    rel = px.loc[:, ok] / px.loc[:, ok].iloc[0]
    eq = (initial * rel.mean(axis=1)).round(2)
    history = [[d.strftime("%Y-%m-%d"), float(v), 0.0] for d, v in eq.items()]
    return {"name": "equal_weight", "label": f"参考（対象の{int(ok.sum())}銘柄を同額で買って持つだけ）",
            "history": history, "metrics": compute_metrics(history, [], 0.0, initial)}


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
        "benchmark_equal": _equal_weight_series(closes, universe, dates, cfg["account"]["initial_cash"]),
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
              now: datetime | None = None, volumes: pd.DataFrame | None = None,
              themes: dict[str, str] | None = None, committed=None, index: pd.Series | None = None) -> dict:
    """保存してある状態から、まだ処理していない営業日だけを進める。何度実行しても同じ結果になる。

    volumes（出来高）を渡すと、きっかけで動く口座（[accounts]）も進め、その日のきっかけを結果に入れる。
    index（日経平均の終値）は、急落リバウンドの口座（claude_rebound）だけが使う。
    """
    cutoff = settled_cutoff(now)
    opens, closes = opens[opens.index <= cutoff], closes[closes.index <= cutoff]
    if volumes is not None:
        volumes = volumes[volumes.index <= cutoff]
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
    themes = themes or {}
    claude_state, tech_state, rebound_state, found = None, None, None, {}
    if volumes is not None and "claude_rebound" in cfg.get("accounts", {}):
        from . import rebound
        index = index[index.index <= cutoff] if index is not None else None
        found = rebound.find(closes, index, universe)
    for name, params in (cfg.get("accounts", {}) if volumes is not None else {}).items():
        if name not in ACCOUNT_LABELS:
            raise KeyError(f"未知の口座です: {name}")
        path = state_dir / f"{name}.json"
        if path.exists():
            sim = new_sim(cfg, json.loads(path.read_text(encoding="utf-8")))
            dates = closes.index[closes.index > pd.Timestamp(sim.last_date)]
        else:
            sim = new_sim(cfg)
            dates = closes.index[-1:]
        if name == "trigger":
            accounts.advance_trigger(sim, dates, opens, closes, volumes, universe, params.get("hold_days", 20))
        elif name == "claude_rebound":
            rebound.advance(sim, dates, opens, closes, volumes, universe, found, params.get("decisions_dir", "decisions_rebound"),
                            hold_days=params.get("hold_days", rebound.HOLD_DAYS), committed=committed or decisions.committed_at,
                            signals_dir=params.get("signals_dir"))
            rebound_state = sim.state
        else:
            accounts.advance_claude(
                sim, dates, opens, closes, volumes, universe, themes, benchmark,
                params.get("decisions_dir", "decisions"), theme_max=params.get("theme_max", 3),
                gap_limit=params.get("gap_limit", 0.07), stop_loss=params.get("stop_loss", 0.10),
                weak_market_scale=params.get("weak_market_scale", 0.5),
                committed=committed or decisions.committed_at, hold_days=params.get("hold_days"))
            if name == "claude":
                claude_state = sim.state
            else:
                tech_state = sim.state
        path.write_text(json.dumps(sim.state, ensure_ascii=False), encoding="utf-8")
        results.append(_strategy_result(SimpleNamespace(name=name, label=ACCOUNT_LABELS[name]), sim, names))
        starts.append(sim.state["history"][0][0])
    start = pd.Timestamp(min(starts))
    dates = closes.index[closes.index >= start]
    out = {
        "mode": "paper", "data_label": data_label, "is_synthetic": is_synthetic,
        "period": [dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d")],
        "universe_size": len(universe), "assumptions": _assumptions(cfg),
        "benchmark": _benchmark_series(closes, benchmark, dates, cfg["account"]["initial_cash"]),
        "benchmark_equal": _equal_weight_series(closes, universe, dates, cfg["account"]["initial_cash"]),
        "strategies": results,
    }
    if volumes is not None:
        out["signals"] = signal_doc(cfg, closes, volumes, universe, names, themes, benchmark, claude_state)
        if "claude_tech" in cfg.get("accounts", {}):
            out["signals_tech"] = tech_doc(cfg, closes, volumes, universe, names, themes, tech_state)
        if rebound_state is not None:
            params, since = cfg["accounts"]["claude_rebound"], rebound_state["history"][0][0]
            held = _holdings(rebound_state, closes, closes.index[-1], names, themes)
            out["signals_rebound"] = rebound.document(closes, volumes, found, index, rebound_state, names, themes, held,
                                                      params.get("hold_days", rebound.HOLD_DAYS))
            cost = (cfg["costs"]["commission_bps"] + cfg["costs"]["slippage_bps"]) / 10_000
            rows = rebound.score(params.get("decisions_dir", "decisions_rebound"), found, opens, closes, benchmark, since, cost,
                                 params.get("hold_days", rebound.HOLD_DAYS))
            out["rebound_score_md"] = rebound.score_markdown(rows, names, closes.index, since)
    return out


def _holdings(st: dict, closes: pd.DataFrame, day, names: dict, themes: dict) -> list:
    out = []
    for code, p in st["positions"].items():
        px = closes.loc[day].get(code)
        px = float(px) if px == px and px is not None else st["last_close"].get(code)
        out.append({"code": code, "name": names.get(code, ""), "theme": themes.get(code, ""), "shares": p["shares"],
                    "avg_cost": round(p["avg_cost"], 1), "close": px,
                    "pnl_pct": round((px / p["avg_cost"] - 1) * 100, 2) if px else None,
                    "bought_on": st.get("entries", {}).get(code)})
    return out


def tech_doc(cfg: dict, closes: pd.DataFrame, volumes: pd.DataFrame, universe: list[str], names: dict, themes: dict,
             tech_state: dict | None) -> dict:
    """テクニカルの条件に当たった候補と、その材料。Claude が夕方に読む（signals_tech/日付.json と .md）。

    ふるいの決まりは research/replay/screen.py（目隠しの再現 tech-v1 と同じ。2026-12-19 に固定）。候補が多い日は、
    値動きと関係のない決め方（ハッシュの小さい順）で上限まで選ぶ。その日の終値までの値だけを使う。
    """
    from research.replay import screen                         # 研究用の部品を、そのまま使う（決まりを2か所に書かないため）
    params = cfg["accounts"]["claude_tech"]
    seed = params.get("seed", "kabu-claude-tech-v1")
    day = closes.index[-1]
    codes = [c for c in universe if c in closes.columns]
    hits = screen.fired(closes[codes], volumes.reindex(columns=codes), pd.DatetimeIndex([day]))[day]
    chosen = screen.pick(hits.keys(), seed, day, params.get("cap", screen.CAP))
    mkt = screen.market(closes[codes], day, len(hits))
    upto = closes[codes].loc[:day]
    feats = {code: screen.features(screen.series(upto, code), volumes[code].loc[:day] if code in volumes else None, mkt, hits[code])
             for code in chosen}
    lines = [f"# テクニカルの候補（{day.strftime('%Y-%m-%d')} の引け）", "",
             "ふるいの決まりは `research/replay/screen.py`。読み方は `research/replay/tech-v1/JUDGE.md` と同じ（ここでは銘柄名を出している）。"
             "**条件に当たったことは、買う理由ではない。** 過去の株価では、条件に当たった銘柄をそのまま買っても、全銘柄の平均を上回らなかった。", ""]
    lines += screen.render_day(day.strftime("%Y-%m-%d"), mkt, {f"{code} {names.get(code, '')}": f for code, f in feats.items()})
    doc = {"date": day.strftime("%Y-%m-%d"), "seed": seed, "fired": len(hits), "min_pool": screen.MIN_POOL,
           "candidates": [{"code": c, "name": names.get(c, ""), "theme": themes.get(c, ""), "signals": hits[c]} for c in chosen],
           "materials_md": "\n".join(lines) + "\n",
           "rules": {"max_positions": cfg["risk"]["max_positions"], **{k: v for k, v in params.items() if k != "seed"}}}
    if tech_state is not None:
        st = tech_state
        doc["account"] = {"equity": st["history"][-1][1] if st["history"] else st["cash"], "cash": round(st["cash"]),
                          "halted": st["halted"], "holdings": _holdings(st, closes, day, names, themes),
                          "pending_sells": st["pending_sells"], "log": st.get("log", [])[-15:]}
    return doc


def signal_doc(cfg: dict, closes: pd.DataFrame, volumes: pd.DataFrame, universe: list[str], names: dict,
               themes: dict, benchmark: str, claude_state: dict | None) -> dict:
    """その日のきっかけと、Claude の口座の状態。Claude が夕方に読む材料（signals/日付.json）。"""
    day = closes.index[-1]
    doc = {"date": day.strftime("%Y-%m-%d"),
           "market": signals.market_state(closes[benchmark], day),
           "triggers": signals.to_rows(signals.detect(closes, volumes, universe, day), names, themes),
           "rules": {"max_positions": cfg["risk"]["max_positions"], **cfg.get("accounts", {}).get("claude", {})}}
    if claude_state is not None:
        st = claude_state
        holdings = []
        for code, p in st["positions"].items():
            px = closes.loc[day].get(code)
            px = float(px) if px == px and px is not None else st["last_close"].get(code)
            holdings.append({"code": code, "name": names.get(code, ""), "theme": themes.get(code, ""),
                             "shares": p["shares"], "avg_cost": round(p["avg_cost"], 1), "close": px,
                             "pnl_pct": round((px / p["avg_cost"] - 1) * 100, 2) if px else None,
                             "bought_on": st.get("entries", {}).get(code),
                             **{k: v for k, v in st.get("theses", {}).get(code, {}).items()}})
        equity = st["history"][-1][1] if st["history"] else st["cash"]
        doc["claude_account"] = {"equity": equity, "cash": round(st["cash"]), "halted": st["halted"],
                                 "holdings": holdings, "pending_sells": st["pending_sells"],
                                 "log": st.get("log", [])[-15:]}
    return doc
