"""きっかけを使う2つの模擬口座。どちらも既存のシミュレーターをそのまま使う（約定は翌営業日の始値、コスト込み）。

  trigger：きっかけに機械的に従う。きっかけが出て、その日に上がった銘柄を買い、20営業日持つ。
           Claude の判断が上乗せになっているかを測る物差し。
  claude ：Claude の判断（decisions/）に従う。買う理由と崩れる条件のある銘柄だけを持つ。

どちらも、決めるのに使うのは前の営業日の終値まで。実際の発注はしない。
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from . import decisions, signals
from .sim import Simulator

LOG_KEEP = 300


def _valid(x) -> bool:
    return x is not None and x == x and x > 0


def _slot(sim: Simulator) -> float:
    """1銘柄に入れる金額。資産 × min(1/銘柄数, 1銘柄の上限)。"""
    return sim.equity() * min(1 / sim.risk.max_positions, sim.risk.max_position_weight)


def _affordable(sim: Simulator, target: float, price: float) -> bool:
    unit = price * (1 + sim.costs.slippage) * (1 + sim.costs.commission) * sim.lot
    return math.floor(target / unit) >= 1


def _log(sim: Simulator, date: str, code: str, what: str) -> None:
    log = sim.state.setdefault("log", [])
    log.append({"date": date, "code": code, "what": what})
    del log[:-LOG_KEEP]


def _step(sim: Simulator, day, opens: pd.DataFrame, closes: pd.DataFrame) -> tuple[set, set]:
    """1日進めて、新しく持った銘柄と、手放した銘柄を返す。"""
    before = set(sim.state["positions"])
    sim.step(day.strftime("%Y-%m-%d"), opens.loc[day].to_dict(), closes.loc[day].to_dict(), None)
    after = set(sim.state["positions"])
    return after - before, before - after


# ---- きっかけに機械的に従う ----

def advance_trigger(sim: Simulator, dates, opens: pd.DataFrame, closes: pd.DataFrame, volumes: pd.DataFrame | None,
                    universe: list[str], hold_days: int = 20, detect=signals.detect) -> None:
    """detect は、きっかけを返す関数。日々の運用では signals.detect。過去の検証では、同じ決まりをまとめて
    計算した signals.lookup(...) を渡して速くする。"""
    s = sim.state
    entries = s.setdefault("entries", {})                     # 銘柄 -> 買った日
    pos = {d: i for i, d in enumerate(closes.index)}
    for day in dates:
        ds = day.strftime("%Y-%m-%d")
        prev = s["last_date"]
        if prev is not None and not sim.halted and pd.Timestamp(prev) in pos:
            p = pd.Timestamp(prev)
            held = set(s["positions"])
            sells = [c for c in held if c in entries and pd.Timestamp(entries[c]) in pos
                     and pos[p] - pos[pd.Timestamp(entries[c])] >= hold_days]
            target = _slot(sim)
            free = sim.risk.max_positions - (len(held) - len(sells))
            buys = []
            for sig in detect(closes, volumes, universe, p):   # 値動きの大きい順
                if len(buys) >= free:
                    break
                code = sig["code"]
                if sig["ret"] > 0 and sig["liquid"] and code not in held and _affordable(sim, target, sig["close"]):
                    buys.append([code, round(target, 2)])
            s["pending_sells"] = sorted(set(s["pending_sells"]) | set(sells))
            s["pending_buys"] = buys
        new, gone = _step(sim, day, opens, closes)
        for code in new:
            entries[code] = ds
        for code in gone:
            entries.pop(code, None)


# ---- Claude の判断に従う ----

def advance_claude(sim: Simulator, dates, opens: pd.DataFrame, closes: pd.DataFrame, volumes: pd.DataFrame | None,
                   universe: list[str], themes: dict, bench: str, decisions_dir: str | Path, *,
                   theme_max: int = 3, gap_limit: float = 0.07, stop_loss: float = 0.10,
                   weak_market_scale: float = 0.5, committed=decisions.committed_at,
                   hold_days: int | None = None) -> None:
    """hold_days を渡すと、買ってからその営業日数を持った銘柄を、判断がなくても売る（テクニカルの候補の口座で使う）。"""
    s = sim.state
    entries, theses = s.setdefault("entries", {}), s.setdefault("theses", {})
    pos = {d: i for i, d in enumerate(closes.index)}
    for day in dates:
        ds = day.strftime("%Y-%m-%d")
        prev = s["last_date"]
        waiting = {}
        if hold_days and prev is not None and not sim.halted and pd.Timestamp(prev) in pos:
            for code in list(s["positions"]):
                bought = entries.get(code)
                if bought and pd.Timestamp(bought) in pos and pos[pd.Timestamp(prev)] - pos[pd.Timestamp(bought)] >= hold_days \
                        and code not in s["pending_sells"]:
                    s["pending_sells"].append(code)
                    _log(sim, ds, code, f"買ってから{hold_days}営業日を持ったので、決まりどおり売る")
        if prev is not None and not sim.halted:
            doc, errs = decisions.load(decisions_dir, prev, universe)
            if errs:
                _log(sim, ds, "", f"{prev} の判断は形式の誤りがあるので適用しない：" + "／".join(errs[:3]))
            elif doc is not None:
                ok, why = decisions.on_time(decisions.path_for(decisions_dir, prev), ds, committed)
                if not ok:
                    _log(sim, ds, "", f"{prev} の判断：{why}")
                else:
                    waiting = _apply(sim, doc, prev, day, opens, closes, volumes, themes, bench,
                                     theme_max, gap_limit, weak_market_scale)
        new, gone = _step(sim, day, opens, closes)
        for code in new:
            entries[code] = ds
            theses[code] = waiting.get(code, {})
            _log(sim, ds, code, "買った")
        for code in gone:
            entries.pop(code, None)
            theses.pop(code, None)
            _log(sim, ds, code, "売った")
        for code in waiting:
            if code not in s["positions"]:
                _log(sim, ds, code, "買いの注文が約定しなかった（値段がない、資金が足りないなど）")
        # 安全網：買値から stop_loss だけ下がって引けたら、次の営業日の始値で売る
        if not sim.halted:
            for code, p in s["positions"].items():
                px = closes.loc[day].get(code)
                if _valid(px) and px <= p["avg_cost"] * (1 - stop_loss) and code not in s["pending_sells"]:
                    s["pending_sells"].append(code)
                    _log(sim, ds, code, f"安全網：買値から{stop_loss * 100:.0f}%以上下がって引けたので、次の営業日に売る")


def _apply(sim: Simulator, doc: dict, prev: str, day, opens, closes, volumes, themes, bench,
           theme_max, gap_limit, weak_market_scale) -> dict:
    """判断を、次の営業日（day）の注文に直す。戻り値は、買いの注文を出した銘柄とその理由。"""
    s, ds, p = sim.state, day.strftime("%Y-%m-%d"), pd.Timestamp(prev)
    held = set(s["positions"])
    sells = set(s["pending_sells"])
    for it in doc["decisions"]:
        if it["action"] == "sell":
            if it["code"] in held:
                sells.add(it["code"])
            else:
                _log(sim, ds, it["code"], "売る判断だが、持っていない")
    staying = held - sells
    count: dict[str, int] = {}
    for code in staying:
        if themes.get(code):
            count[themes[code]] = count.get(themes[code], 0) + 1
    weak = signals.market_state(closes[bench], p).get("weak") if bench in closes.columns else None
    target = _slot(sim) * (weak_market_scale if weak else 1.0)
    buys, waiting = [], {}
    for it in doc["decisions"]:
        if it["action"] != "buy":
            continue
        code, theme = it["code"], themes.get(it["code"], "")
        last = closes.loc[p].get(code) if p in closes.index else None
        first = opens.loc[day].get(code)
        if code in staying or code in waiting:
            why = "すでに持っている"
        elif len(staying) + len(buys) >= sim.risk.max_positions:
            why = "枠がいっぱい"
        elif theme and count.get(theme, 0) >= theme_max:
            why = f"同じテーマ（{theme}）が上限の{theme_max}銘柄に達している"
        elif not signals.liquid(closes, volumes, code, p):
            why = "売買が薄い（直近20営業日の売買代金の平均が5億円未満）"
        elif not (_valid(last) and _valid(first)):
            why = "値段がない"
        elif first >= last * (1 + gap_limit):
            why = f"前日の終値より{gap_limit * 100:.0f}%以上高く始まったので、追いかけない"
        elif not _affordable(sim, target, first):
            why = "100株を買える金額に届かない"
        else:
            buys.append([code, round(target, 2)])
            waiting[code] = {k: it.get(k) for k in ("trigger", "what_happened", "reason", "break_condition",
                                                    "review_on", "sources")} | {"decided_on": prev}
            if theme:
                count[theme] = count.get(theme, 0) + 1
            continue
        _log(sim, ds, code, f"買う判断だが見送り：{why}")
    s["pending_sells"] = sorted(sells)
    s["pending_buys"] = buys
    return waiting
