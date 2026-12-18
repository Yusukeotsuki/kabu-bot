"""Claude の判断の読み込み・確認・採点。

Claude は、きっかけの日（終値が確定した日）ごとに `decisions/YYYY-MM-DD.json` を1つ書く。
口座に適用するのは、次の営業日の取引開始（9:00）より前にコミットされたものだけ。
あとから書いた・書き直した判断は、結果を見てから書けてしまうので適用しない。
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ACTIONS = ("buy", "skip", "hold", "sell")
JST = ZoneInfo("Asia/Tokyo")
NEED = {"buy": ("what_happened", "reason", "break_condition", "review_on"), "skip": ("reason",),
        "hold": ("reason",), "sell": ("reason",)}


def path_for(decisions_dir: str | Path, date: str) -> Path:
    return Path(decisions_dir) / f"{date}.json"


def validate(doc, date: str, universe: list[str]) -> list[str]:
    """形式の誤りを日本語で返す。空なら問題なし。"""
    if not isinstance(doc, dict):
        return ["全体が辞書（{...}）になっていない"]
    errs = []
    if doc.get("date") != date:
        errs.append(f"date が {date} になっていない")
    items = doc.get("decisions")
    if not isinstance(items, list):
        return errs + ["decisions がリストになっていない"]
    seen = set()
    for k, it in enumerate(items, start=1):
        if not isinstance(it, dict):
            errs.append(f"{k}件目：辞書になっていない")
            continue
        code, action = str(it.get("code", "")), it.get("action")
        where = f"{k}件目（{code or 'コードなし'}）"
        if code not in universe:
            errs.append(f"{where}：対象の銘柄ではない")
        if code in seen:
            errs.append(f"{where}：同じ銘柄が2回ある")
        seen.add(code)
        if action not in ACTIONS:
            errs.append(f"{where}：action は {' / '.join(ACTIONS)} のどれか")
            continue
        for field in NEED[action]:
            if not str(it.get(field, "")).strip():
                errs.append(f"{where}：{field} がない")
        if action == "buy":
            src = it.get("sources")
            if not (isinstance(src, list) and src and all(str(s).startswith("http") for s in src)):
                errs.append(f"{where}：sources（確かめた資料のURL）がない。資料で確かめられない買いは書かない")
            try:
                datetime.strptime(str(it.get("review_on", "")), "%Y-%m-%d")
            except ValueError:
                errs.append(f"{where}：review_on は YYYY-MM-DD の形で書く")
    return errs


def load(decisions_dir: str | Path, date: str, universe: list[str]):
    """戻り値は (判断, 誤りの一覧)。ファイルがなければ (None, [])。"""
    p = path_for(decisions_dir, date)
    if not p.exists():
        return None, []
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        return None, [f"JSON として読めない（{e.msg}）"]
    errs = validate(doc, date, universe)
    return (doc if not errs else None), errs


def committed_at(path: str | Path) -> datetime | None:
    """そのファイルに最後に手が入ったコミットの時刻。Git で追えなければ None。"""
    p = Path(path)
    try:
        out = subprocess.run(["git", "log", "-1", "--format=%cI", "--", p.name], cwd=p.parent,
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    text = out.stdout.strip()
    if out.returncode != 0 or not text:
        return None
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def on_time(path: str | Path, fill_day: str, committed=committed_at) -> tuple[bool, str]:
    """fill_day（売買する日）の取引開始より前にコミットされているか。"""
    when = committed(path)
    if when is None:
        return False, "コミットの時刻を確かめられないので適用しない"
    open_at = datetime.strptime(fill_day, "%Y-%m-%d").replace(hour=9, tzinfo=JST)
    if when >= open_at:
        return False, f"{fill_day} の取引開始より後（{when.astimezone(JST):%m-%d %H:%M}）に書かれたので適用しない"
    return True, ""


# ---- 採点：買ったものと見送ったものの、その後の値動き ----

def score(decisions_dir: str | Path, opens: pd.DataFrame, closes: pd.DataFrame, bench: str,
          horizons=(5, 20), universe: list[str] | None = None) -> dict:
    """判断の次の営業日の始値から、h 営業日目の終値までの騰落率を、基準の指数と比べる。

    universe を渡すと、対象の全銘柄の同じ期間の平均とも比べる（e5、e20）。指数だけと比べると甘くなるため。
    """
    uni = [c for c in (universe or []) if c in opens.columns and c in closes.columns]
    days, pos = closes.index, {d: i for i, d in enumerate(closes.index)}
    rows = []
    for p in sorted(Path(decisions_dir).glob("????-??-??.json")):
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        day = pd.Timestamp(p.stem)
        if day not in pos or not isinstance(doc, dict):
            continue
        entry = pos[day] + 1
        for it in doc.get("decisions") or []:
            if not isinstance(it, dict) or it.get("action") not in ("buy", "skip"):
                continue
            code = str(it.get("code", ""))
            if code not in opens.columns:
                continue
            row = {"date": p.stem, "code": code, "action": it["action"]}
            for h in horizons:
                last = entry + h - 1
                if last >= len(days):
                    continue
                o, c = opens.iloc[entry].get(code), closes.iloc[last].get(code)
                bo, bc = opens.iloc[entry].get(bench), closes.iloc[last].get(bench)
                if all(x is not None and x == x and x > 0 for x in (o, c, bo, bc)):
                    row[f"r{h}"] = float(c / o - 1)
                    row[f"x{h}"] = float(c / o - bc / bo)
                    if uni:
                        every = (closes.iloc[last][uni] / opens.iloc[entry][uni] - 1).replace(
                            [float("inf"), float("-inf")], float("nan")).dropna()
                        if len(every) >= 10:
                            row[f"e{h}"] = float(c / o - 1 - every.mean())
            rows.append(row)
    summary = {}
    for action in ("buy", "skip"):
        mine = [r for r in rows if r["action"] == action]
        summary[action] = {"n": len(mine)}
        for h in horizons:
            done = [r for r in mine if f"r{h}" in r]
            eq = [r[f"e{h}"] for r in done if f"e{h}" in r]
            summary[action][f"h{h}"] = {
                "n": len(done),
                "mean": sum(r[f"r{h}"] for r in done) / len(done) if done else None,
                "excess": sum(r[f"x{h}"] for r in done) / len(done) if done else None,
                "excess_equal": sum(eq) / len(eq) if eq else None,
                "beat": sum(1 for r in done if r[f"x{h}"] > 0)}
    return {"horizons": list(horizons), "summary": summary, "rows": rows}


def score_markdown(sc: dict, names: dict) -> str:
    L = ["# Claude の判断の採点", "",
         "判断の次の営業日の始値から、5営業日目・20営業日目の終値までの騰落率。基準は指数（1306）の同じ期間。",
         "「全銘柄との差」は、対象の全銘柄の同じ期間の平均との差。対象の銘柄は指数より良く出やすいので、こちらの方が厳しい物差し。",
         "買ったものだけでなく、見送ったものも採点する。見送りの方が良ければ、選び方が逆を向いている。",
         "**件数が少ないうちは、良くても悪くても偶然の範囲を出ない。**", "",
         "| 判断 | 件数 | 日数 | 結果が出た件数 | 平均の騰落率 | 基準との差（平均） | 全銘柄との差（平均） | 基準を上回った件数 |",
         "|---|---|---|---|---|---|---|---|"]
    label = {"buy": "買う", "skip": "見送る"}
    pct = lambda x: "–" if x is None else f"{x * 100:+.2f}%"
    for action in ("buy", "skip"):
        s = sc["summary"][action]
        for h in sc["horizons"]:
            v = s[f"h{h}"]
            L.append(f"| {label[action]} | {s['n']} | {h}営業日 | {v['n']} | {pct(v['mean'])} | {pct(v['excess'])} | "
                     f"{pct(v.get('excess_equal'))} | {v['beat']} |")
    L += ["", "## 1件ごと", "",
          "| 判断の日 | 銘柄 | 判断 | 5営業日 | 基準との差 | 全銘柄との差 | 20営業日 | 基準との差 | 全銘柄との差 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in sc["rows"]:
        L.append(f"| {r['date']} | {r['code']} {names.get(r['code'], '')} | {label[r['action']]} | {pct(r.get('r5'))} | "
                 f"{pct(r.get('x5'))} | {pct(r.get('e5'))} | {pct(r.get('r20'))} | {pct(r.get('x20'))} | {pct(r.get('e20'))} |")
    return "\n".join(L) + "\n"
