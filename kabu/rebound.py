"""急落リバウンドの口座：候補を出す、口座を進める、採点する（提案011、F-039・F-040）。

持ち主の考え：急落の原因が会社の外にあり、会社の利益に影響しなければ、株価は急落前の水準に戻る。
- 急落の数え方と原因の分け方は research/verification/rebound.py を**そのまま使う**（検証した決まりと、口座の決まりを1か所にするため）。
  口座が始まったあとは、あのファイルの events・share と、その定数を変えない（tests/test_rebound_account.py が値を確かめている）。
- 市場の動きには日経平均（^N225）を使う。取れなかった日は、候補を出さずに、取れなかったと書く。
- 決めるのに使うのは、その日の終値まで。売買は次の営業日の始値。実際の発注はしない。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import decisions, signals
from .accounts import _affordable, _log, _slot, _step, _valid

INDEX = "^N225"
DEPTH, HOLD_DAYS, ROOM, MECHANICAL = -0.15, 60, 0.05, 5
CAUSES = {"ext": "外の原因", "mix": "混ざり", "own": "自社の原因"}
SKIP_WHY = ("会社の悪い発表", "利益が直接減る", "返済の不安", "枠がない", "その他")     # skip_type に書けるもの
EPISODE_GAP = 20                                                            # これ以上あいたら、別の急落の時期と数える


def _rules():
    from research.verification import rebound                                # 検証で使った計算を、そのまま使う
    return rebound


def find(closes: pd.DataFrame, index: pd.Series | None, universe: list[str], depth: float = DEPTH) -> dict[str, list[dict]]:
    """急落の一覧。日付 → [{code, cause, share, before, close, drop}]。外の原因の割合が大きい順。index がなければ空。"""
    if index is None:
        return {}
    rb = _rules()
    codes = [c for c in universe if c in closes.columns]
    C, M = closes[codes].to_numpy(float), index.reindex(closes.index).to_numpy(float)
    R = np.full_like(C, np.nan)
    R[1:] = C[1:] / C[:-1] - 1
    m = np.r_[np.nan, M[1:] / M[:-1] - 1]
    out: dict[str, list[dict]] = {}
    for i, j, cause in rb.events(C, C, M, depth):
        if C[i, j] > C[i - rb.PRE, j] * (1 - ROOM):
            continue
        out.setdefault(closes.index[i].strftime("%Y-%m-%d"), []).append(
            {"code": codes[j], "cause": cause, "share": round(float(rb.share(R, m, i, j)), 3), "before": float(C[i - rb.PRE, j]),
             "close": float(C[i, j]), "drop": float(C[i, j] / C[i - rb.PRE, j] - 1)})
    for rows in out.values():
        rows.sort(key=lambda r: (-r["share"], r["code"]))
    return out


def target(closes: pd.DataFrame, code: str, day: str, ratio: float = 1.0) -> float | None:
    """売る目標 ＝ 急落前（数えた日の5営業日前）の終値 ×（いまの予想利益 ÷ 急落前の予想利益）。

    配当や分割で過去の株価は調整し直されるので、値段は保存せず、毎回いまの株価の表から計算する。
    """
    i = closes.index.get_indexer([pd.Timestamp(day)])[0]
    px = closes[code].iloc[i - _rules().PRE] if i >= _rules().PRE else None
    return float(px) * ratio if _valid(px) else None


def check(doc: dict, candidates: list[dict], holdings: list[str]) -> list[str]:
    """急落リバウンドの判断に足りないものを、日本語で返す。空なら問題なし。"""
    errs, seen = [], {}
    outside = {c["code"] for c in candidates if c["cause"] == "ext"}
    for it in doc.get("decisions") or []:
        if not isinstance(it, dict):
            continue
        code, action = str(it.get("code", "")), it.get("action")
        seen[code] = action
        if action == "buy" and code not in outside:
            errs.append(f"{code}：その日の「外の原因」の候補ではないので、買えない")
        if action == "skip" and it.get("skip_type") not in SKIP_WHY:
            errs.append(f"{code}：skip_type は {' / '.join(SKIP_WHY)} のどれか")
        if action in ("buy", "hold"):
            r = it.get("target_ratio", None if action == "buy" else 1.0)
            if isinstance(r, bool) or not isinstance(r, (int, float)) or not 0 < r <= 1:
                errs.append(f"{code}：target_ratio（いまの予想利益 ÷ 急落前の予想利益）は、0より大きく1以下の数字。変わっていないか、確かめられなければ 1.0")
        if action == "buy" and not isinstance(it.get("forecast_checked"), bool):
            errs.append(f"{code}：forecast_checked（予想利益が変わったかを資料で確かめたか）は true か false")
    missing = sorted(outside - set(seen))
    if missing:
        errs.append("判断に出ていない候補がある：" + "、".join(missing))
    left = [c for c in holdings if seen.get(c) not in ("hold", "sell")]
    if left:
        errs.append("保有しているのに、hold も sell も書かれていない：" + "、".join(left))
    return errs


def recorded(signals_dir: str | Path | None, date: str) -> list[dict]:
    """その日の夕方に書き出した候補。ファイルがなければ空。"""
    p = Path(signals_dir) / f"{date}.json" if signals_dir is not None else None
    return json.loads(p.read_text(encoding="utf-8"))["candidates"] if p is not None and p.exists() else []


# ---- 口座 ----

def advance(sim, dates, opens: pd.DataFrame, closes: pd.DataFrame, volumes: pd.DataFrame | None, universe: list[str],
            found: dict[str, list[dict]], decisions_dir: str | Path, *, hold_days: int = HOLD_DAYS, committed=decisions.committed_at,
            signals_dir: str | Path | None = None) -> None:
    """Claude の判断に従って進める。買いは「外の原因」の候補だけ。売るのは、目標に届いた、日数が来た、Claude が売ると書いた、のどれか。

    候補は、判断のときに Claude が見た記録（signals_dir/日付.json）で確かめる。記録がなければ、いまの株価から計算したもの（found）。
    """
    s = sim.state
    entries, theses = s.setdefault("entries", {}), s.setdefault("theses", {})
    pos = {d: i for i, d in enumerate(closes.index)}
    for day in dates:
        ds, prev, waiting = day.strftime("%Y-%m-%d"), s["last_date"], {}
        if prev is not None and not sim.halted and pd.Timestamp(prev) in pos:
            p, held = pd.Timestamp(prev), set(s["positions"])
            doc, errs = decisions.load(decisions_dir, prev, universe)
            if doc is not None:
                errs = check(doc, recorded(signals_dir, prev) or found.get(prev, []), [])   # 保有の書きもれは、口座を止める理由にしない
            if errs:
                _log(sim, ds, "", f"{prev} の判断は形式の誤りがあるので適用しない：" + "／".join(errs[:3]))
                doc = None
            if doc is not None:
                ok, why = decisions.on_time(decisions.path_for(decisions_dir, prev), ds, committed)
                if not ok:
                    _log(sim, ds, "", f"{prev} の判断：{why}")
                    doc = None
            items = doc["decisions"] if doc else []
            sells = set(s["pending_sells"])
            for it in items:
                if it["action"] == "sell" and it["code"] in held:
                    sells.add(it["code"])
                    _log(sim, ds, it["code"], "Claude の判断で売る")
                elif it["action"] == "hold" and it["code"] in theses and "target_ratio" in it:
                    theses[it["code"]]["target_ratio"] = float(it["target_ratio"])
            for code in held - sells:
                th, px = theses.get(code, {}), closes.loc[p].get(code)
                goal = target(closes, code, th["decided_on"], th.get("target_ratio", 1.0)) if th.get("decided_on") else None
                if goal and _valid(px) and px >= goal:
                    sells.add(code)
                    _log(sim, ds, code, "目標（急落前の水準）まで戻ったので、決まりどおり売る")
                elif th.get("decided_on") and pd.Timestamp(th["decided_on"]) in pos and pos[p] - pos[pd.Timestamp(th["decided_on"])] >= hold_days:
                    sells.add(code)
                    _log(sim, ds, code, f"{hold_days}営業日たったので、決まりどおり売る")
            staying, money, buys = held - sells, _slot(sim), []
            for it in items:                                                 # 書いた順に買う
                if it["action"] != "buy":
                    continue
                code, first = it["code"], opens.loc[day].get(it["code"])
                goal = target(closes, code, prev, float(it["target_ratio"]))
                if code in held or code in waiting:
                    why = "すでに持っている"
                elif len(staying) + len(buys) >= sim.risk.max_positions:
                    why = "枠がいっぱい"
                elif not signals.liquid(closes, volumes, code, p):
                    why = "売買が薄い（直近20営業日の売買代金の平均が5億円未満）"
                elif not _valid(first):
                    why = "値段がない"
                elif goal is None:
                    why = "急落前の値段が分からない"
                elif first >= goal:
                    why = "始値がもう目標に届いている"
                elif not _affordable(sim, money, first):
                    why = "100株を買える金額に届かない"
                else:
                    buys.append([code, round(money, 2)])
                    waiting[code] = {k: it.get(k) for k in ("what_happened", "reason", "break_condition", "review_on", "sources", "forecast_checked")} \
                        | {"decided_on": prev, "target_ratio": float(it["target_ratio"])}
                    continue
                _log(sim, ds, code, f"買う判断だが見送り：{why}")
            s["pending_sells"], s["pending_buys"] = sorted(sells), buys
        new, gone = _step(sim, day, opens, closes)
        for code in new:
            entries[code], theses[code] = ds, waiting.get(code, {})
            _log(sim, ds, code, "買った")
        for code in gone:
            entries.pop(code, None)
            theses.pop(code, None)
            _log(sim, ds, code, "売った")
        for code in waiting:
            if code not in s["positions"]:
                _log(sim, ds, code, "買いの注文が約定しなかった（値段がない、資金が足りないなど）")


# ---- Claude が読む材料 ----

def document(closes: pd.DataFrame, volumes: pd.DataFrame | None, found: dict, index: pd.Series | None, state: dict | None, names: dict, themes: dict,
             holdings: list[dict], hold_days: int = HOLD_DAYS) -> dict:
    """signals_rebound/日付.json の中身。"""
    day = closes.index[-1]
    ds = day.strftime("%Y-%m-%d")
    ready = bool(index is not None and _valid(index.reindex(closes.index).iloc[-1]))
    rows = found.get(ds, []) if ready else []
    outside = [r["code"] for r in rows if r["cause"] == "ext"]
    doc = {"date": ds, "index_ready": ready, "note": None if ready else "日経平均が取れなかったので、きょうの候補は出せない（なかった、という意味ではない）",
           "candidates": [{"code": r["code"], "name": names.get(r["code"], ""), "theme": themes.get(r["code"], ""), "cause": r["cause"], "cause_label": CAUSES[r["cause"]],
                           "outside_pct": round(r["share"] * 100), "drop_pct": round(r["drop"] * 100, 1), "close": round(r["close"], 1), "before": round(r["before"], 1),
                           "to_target_pct": round((r["before"] / r["close"] - 1) * 100, 1), "liquid": bool(signals.liquid(closes, volumes, r["code"], day))} for r in rows],
           "mechanical": outside[:MECHANICAL], "rules": {"depth": DEPTH, "hold_days": hold_days}}
    if state is not None:
        pos = {d: i for i, d in enumerate(closes.index)}
        for h in holdings:
            th = state.get("theses", {}).get(h["code"], {})
            goal = target(closes, h["code"], th["decided_on"], th.get("target_ratio", 1.0)) if th.get("decided_on") else None
            h.update({k: th.get(k) for k in ("decided_on", "target_ratio", "forecast_checked", "reason", "break_condition", "sources")})
            h["target"] = round(goal, 1) if goal else None
            h["days_left"] = hold_days - (pos[day] - pos[pd.Timestamp(th["decided_on"])]) if th.get("decided_on") and pd.Timestamp(th["decided_on"]) in pos else None
        doc["account"] = {"equity": state["history"][-1][1] if state["history"] else state["cash"], "cash": round(state["cash"]), "halted": state["halted"],
                          "holdings": holdings, "pending_sells": state["pending_sells"], "log": state.get("log", [])[-15:]}
    return doc


# ---- 採点 ----

def score(decisions_dir: str | Path, found: dict, opens: pd.DataFrame, closes: pd.DataFrame, bench: str, start: str, cost: float, hold_days: int = HOLD_DAYS) -> list[dict]:
    """start 以降の急落の全部を、「翌日に買い、急落前に戻ったら売る（60営業日まで）」で同じように採点する。

    買ったものも見送ったものも、自社の原因のものも、同じ決まりで測る。まだ終わっていないものは、最後の終値で仮に出す（done が False）。
    1306 は、同じ日に買って同じ日に売った場合（費用なし）。
    """
    days, rows = closes.index, []
    for ds in sorted(d for d in found if d >= start):
        i = days.get_indexer([pd.Timestamp(ds)])[0]
        doc = {}
        path = decisions.path_for(decisions_dir, ds)
        if path.exists():
            try:
                doc = {str(x.get("code")): x for x in json.loads(path.read_text(encoding="utf-8")).get("decisions", []) if isinstance(x, dict)}
            except (json.JSONDecodeError, AttributeError):
                doc = {}
        top = [r["code"] for r in found[ds] if r["cause"] == "ext"][:MECHANICAL]
        for r in found[ds]:
            code, it = r["code"], doc.get(r["code"], {})
            row = {"date": ds, "code": code, "cause": r["cause"], "action": it.get("action"), "skip_type": it.get("skip_type"), "mechanical": code in top, "done": False, "ret": None, "bench": None, "days": None}
            rows.append(row)
            if i + 1 >= len(days) or not _valid(opens[code].iloc[i + 1]):
                continue
            goal, a = target(closes, code, ds), opens[code].iloc[i + 1]
            x = next((d for d in range(i + 1, min(i + hold_days, len(days) - 1) + 1) if _valid(closes[code].iloc[d]) and closes[code].iloc[d] >= goal), None)
            x = i + hold_days if x is None and i + hold_days < len(days) else x
            if x is not None and x + 1 < len(days) and _valid(opens[code].iloc[x + 1]):
                b, m, row["done"], row["days"] = opens[code].iloc[x + 1], opens[bench].iloc[x + 1], True, x - i
            else:
                b, m, row["days"] = closes[code].ffill().iloc[-1], closes[bench].ffill().iloc[-1], len(days) - 1 - i
            row["ret"] = float(b / a * (1 - cost) / (1 + cost) - 1)
            row["bench"] = float(m / opens[bench].iloc[i + 1] - 1) if _valid(opens[bench].iloc[i + 1]) and _valid(m) else None
    return rows


def episodes(dates: list[str], calendar: pd.DatetimeIndex) -> int:
    """別々の急落の時期の数。前の急落から20営業日以上あいたら、別の時期と数える。"""
    at = sorted({calendar.get_indexer([pd.Timestamp(d)])[0] for d in dates})
    return sum(k == 0 or at[k] - at[k - 1] >= EPISODE_GAP for k in range(len(at)))


def score_markdown(rows: list[dict], names: dict, calendar: pd.DatetimeIndex, start: str) -> str:
    pct = lambda x: "–" if x is None else f"{x * 100:+.1f}%"
    ext = [r for r in rows if r["cause"] == "ext"]
    n = episodes([r["date"] for r in ext], calendar) if ext else 0
    L = ["# 急落リバウンドの採点", "", f"{start} 以降の急落の全部。買ったものも、見送ったものも、「翌営業日の始値で買い、急落前の値段に戻ったら売る（60営業日まで）」という同じ決まりで測る。",
         "口座の損益とは別（口座は、枠の数や、予想利益が下がったときの目標の引き下げが入る）。", "",
         f"**別々の急落の時期：{n}。3つ以上たまるまで、良い・悪いを言わない。**", "",
         "| | 件数 | 終わった件数 | 平均の損益（費用込み） | 同じ日の1306 | 差 | まだ途中の件数 | 途中の損益（仮） |", "|---|---|---|---|---|---|---|---|"]
    groups = [("Claude が買うと決めた", [r for r in ext if r["action"] == "buy"]), ("Claude が見送った", [r for r in ext if r["action"] == "skip"]),
              ("判断がない（外の原因）", [r for r in ext if r["action"] not in ("buy", "skip")]), ("機械的に買う（外の割合が大きい順に5つ）", [r for r in ext if r["mechanical"]]),
              ("外の原因の全部", ext), ("自社の原因の全部（買わない）", [r for r in rows if r["cause"] == "own"]), ("混ざりの全部（買わない）", [r for r in rows if r["cause"] == "mix"])]
    mean = lambda xs: float(np.mean(xs)) if xs else None
    for name, g in groups:
        d, w = [r for r in g if r["done"]], [r for r in g if not r["done"] and r["ret"] is not None]
        a, b = mean([r["ret"] for r in d]), mean([r["bench"] for r in d if r["bench"] is not None])
        L.append(f"| {name} | {len(g)} | {len(d)} | {pct(a)} | {pct(b)} | {pct(a - b if a is not None and b is not None else None)} | {len(w)} | {pct(mean([r['ret'] for r in w]))} |")
    L += ["", "見どころ：**「見送った」が「買うと決めた」より悪ければ、Claude は戻らない急落を外せている。** 「外の原因の全部」が 1306 に負け続けるなら、個別株を選ばずに 1306 を買う方がよい。", ""]
    if rows:
        mark = {"buy": "買う", "skip": "見送り", "hold": "続ける", "sell": "売る", None: "–"}
        L += ["| 日付 | 銘柄 | 原因 | 判断 | 見送りの理由 | 損益 | 同じ日の1306 | 日数 | 状態 |", "|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {r['date']} | {r['code']} {names.get(r['code'], '')} | {CAUSES[r['cause']]} | {mark.get(r['action'], '–')} | {r['skip_type'] or ''} | {pct(r['ret'])} | {pct(r['bench'])} | "
              f"{'–' if r['days'] is None else r['days']} | {'終わり' if r['done'] else '途中'} |" for r in rows]
    else:
        L.append("まだ急落は起きていない。")
    return "\n".join(L) + "\n"
