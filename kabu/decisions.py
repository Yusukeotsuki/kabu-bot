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


def check_rank(doc: dict, candidates: list[str]) -> list[str]:
    """テクニカルの候補の口座：その日の候補の全部に順位（rank）があり、候補の全部が判断に出ているか。"""
    errs = []
    rank = doc.get("rank")
    if not isinstance(rank, list) or sorted(str(c) for c in rank) != sorted(candidates):
        errs.append("rank が、その日の候補の全部を1回ずつ並べたものになっていない")
    seen = {str(it.get("code")) for it in doc.get("decisions") or [] if isinstance(it, dict)}
    missing = [c for c in candidates if c not in seen]
    if missing:
        errs.append("判断に出ていない候補がある：" + "、".join(missing))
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

TREND_VIEWS = ("上昇", "下降", "もみ合い", "分からない")   # 判断の各銘柄に書く、トレンドの見立て（任意の項目 trend.view。2026-12-21 の判断から）
MIN_POOL = 3          # 「選んだ銘柄 − 候補の平均」を出すのに要る、その日の候補の数（買い＋見送り）
CHECKPOINTS = (30, 60)  # 点検の節目（日数）。ここでは採否を決めない（research/threads/004）


def _t(xs) -> float | None:
    xs = [x for x in xs if x is not None and x == x]
    n = len(xs)
    if n < 3:
        return None
    m = sum(xs) / n
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m / (var ** 0.5) * n ** 0.5 if var > 0 else None


def _mean(xs):
    xs = [x for x in xs if x is not None and x == x]
    return sum(xs) / len(xs) if xs else None


def score(decisions_dir: str | Path, opens: pd.DataFrame, closes: pd.DataFrame, bench: str,
          horizons=(5, 20), universe: list[str] | None = None, signals_dir: str | Path | None = None,
          gap_limit: float | None = None) -> dict:
    """判断の次の営業日の始値から、h 営業日目の終値までの騰落率を、基準の指数と比べる。

    universe を渡すと、対象の全銘柄の同じ期間の平均とも比べる（e5、e20）。指数だけと比べると甘くなるため。
    あわせて、次のものを出す（測り方は research/threads/004 で Codex と合わせた）：
    - 日ごとのまとめ：その日に調べた候補（買い＋見送り）の平均 A、買ったものの平均 B、選ぶ力 B − A。
      資金全体の差は (K/N)(B − A) ＋ (K/N − 1)A に分かれる（選別のぶんと、現金で持ったぶん）。
    - 寄りまでの飛び：判断の日の終値から、次の営業日の始値まで。
    - 売ったあと：売った日の始値からの値動き（売って避けた下落か、逃した上昇か）。
    - 調べなかったきっかけ：signals_dir を渡すと、その日のきっかけのうち、判断に出てこなかった銘柄。
    - テクニカルの状態の表を見た日と、見なかった日。
    """
    uni = [c for c in (universe or []) if c in opens.columns and c in closes.columns]
    days, pos = closes.index, {d: i for i, d in enumerate(closes.index)}

    def forward(code: str, entry: int, row: dict) -> None:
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

    rows, sells, unexamined, day_info = [], [], [], {}
    for p in sorted(Path(decisions_dir).glob("????-??-??.json")):
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        day = pd.Timestamp(p.stem)
        if day not in pos or not isinstance(doc, dict):
            continue
        entry = pos[day] + 1
        table = doc.get("technical_table")
        seen = bool(table.get("seen")) if isinstance(table, dict) else None
        day_info[p.stem] = {"seen_table": seen}
        examined = set()
        for it in doc.get("decisions") or []:
            if not isinstance(it, dict) or it.get("action") not in ("buy", "skip", "sell"):
                continue
            code = str(it.get("code", ""))
            if code not in opens.columns:
                continue
            tv = it.get("trend")
            view = tv.get("view") if isinstance(tv, dict) else None
            row = {"date": p.stem, "code": code, "action": it["action"], "seen_table": seen,
                   "trend_view": view if view in TREND_VIEWS else None}
            if entry < len(days):
                o, c0 = opens.iloc[entry].get(code), closes.iloc[pos[day]].get(code)
                if all(x is not None and x == x and x > 0 for x in (o, c0)):
                    row["gap"] = float(o / c0 - 1)
                    if it["action"] == "buy" and gap_limit is not None:
                        row["chased"] = bool(row["gap"] >= gap_limit)       # 寄りが高すぎて、口座では買われなかった
            forward(code, entry, row)
            if it["action"] == "sell":
                sells.append(row)
            else:
                examined.add(code)
                rows.append(row)
        if signals_dir is not None:
            sp = Path(signals_dir) / f"{p.stem}.json"
            try:
                sig = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
            except json.JSONDecodeError:
                sig = {}
            for tr in sig.get("triggers") or []:
                code = str(tr.get("code", ""))
                if code in examined or code not in opens.columns:
                    continue
                row = {"date": p.stem, "code": code, "action": "unexamined"}
                forward(code, entry, row)
                unexamined.append(row)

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

    # 日ごとのまとめ
    by_day = []
    for date in sorted(day_info):
        mine = [r for r in rows if r["date"] == date]
        d = {"date": date, "n": len(mine), "k": sum(1 for r in mine if r["action"] == "buy"), **day_info[date]}
        for h in horizons:
            done = [r for r in mine if f"r{h}" in r]
            if len(done) != len(mine) or not done:
                continue                                                # その日の全部が出そろうまで待つ
            n, buys = len(done), [r for r in done if r["action"] == "buy"]
            k = len(buys)
            a = sum(r[f"r{h}"] for r in done) / n
            v = {"all": a, "bought": sum(r[f"r{h}"] for r in buys) / k if k else None}
            v["cash_part"] = (k / n - 1) * a                            # 現金で持ったぶん（選ぶ力とは別）
            if n >= MIN_POOL and 0 < k < n:
                v["selection"] = v["bought"] - a                        # 選ぶ力：B − A
                v["selection_part"] = k / n * v["selection"]
            ex = {act: _mean([r.get(f"e{h}") for r in done if r["action"] == act]) for act in ("buy", "skip")}
            if ex["buy"] is not None and ex["skip"] is not None:
                v["buy_minus_skip"] = ex["buy"] - ex["skip"]
            d[f"h{h}"] = v
        by_day.append(d)
    days_summary = {}
    for h in horizons:
        sel = [d[f"h{h}"]["selection"] for d in by_day if f"h{h}" in d and "selection" in d[f"h{h}"]]
        bms = [d[f"h{h}"]["buy_minus_skip"] for d in by_day if f"h{h}" in d and "buy_minus_skip" in d[f"h{h}"]]
        days_summary[f"h{h}"] = {"selection": {"days": len(sel), "mean": _mean(sel), "t": _t(sel)},
                                 "buy_minus_skip": {"days": len(bms), "mean": _mean(bms), "t": _t(bms)}}

    def group(items, h):
        vals = [r.get(f"e{h}") for r in items if f"e{h}" in r]
        return {"n": len(items), "done": len(vals), "excess_equal": _mean(vals)}

    extra = {"sell": {f"h{h}": group(sells, h) for h in horizons},
             "unexamined": {f"h{h}": group(unexamined, h) for h in horizons},
             "examined": {f"h{h}": group(rows, h) for h in horizons},
             "by_table": {key: {act: {f"h{h}": group([r for r in rows if r["action"] == act and r["seen_table"] is flag], h)
                                      for h in horizons} for act in ("buy", "skip")}
                          for key, flag in (("seen", True), ("not_seen", False), ("before", None))},
             "by_trend": {str(view): {act: {f"h{h}": group([r for r in rows if r["action"] == act and r["trend_view"] == view], h)
                                            for h in horizons} for act in ("buy", "skip")}
                          for view in (*TREND_VIEWS, None)},
             "gap": {act: _mean([r.get("gap") for r in rows if r["action"] == act]) for act in ("buy", "skip")},
             "chased": sum(1 for r in rows if r.get("chased")),
             "decision_days": len(day_info), "days_with_buy": sum(1 for d in by_day if d["k"])}
    return {"horizons": list(horizons), "summary": summary, "rows": rows, "sells": sells, "unexamined": unexamined,
            "by_day": by_day, "days": days_summary, "extra": extra}


def score_markdown(sc: dict, names: dict) -> str:
    L = ["# Claude の判断の採点", "",
         "判断の次の営業日の始値から、5営業日目・20営業日目の終値までの騰落率。基準は指数（1306）の同じ期間。",
         "「全銘柄との差」は、対象の全銘柄の同じ期間の平均との差。対象の銘柄は指数より良く出やすいので、こちらの方が厳しい物差し。",
         "買ったものだけでなく、見送ったものも採点する。見送りの方が良ければ、選び方が逆を向いている。",
         "**件数が少ないうちは、良くても悪くても偶然の範囲を出ない。**", "",
         "| 判断 | 件数 | 日数 | 結果が出た件数 | 平均の騰落率 | 基準との差（平均） | 全銘柄との差（平均） | 基準を上回った件数 |",
         "|---|---|---|---|---|---|---|---|"]
    label = {"buy": "買う", "skip": "見送る", "sell": "売る", "unexamined": "調べなかった"}
    pct = lambda x: "–" if x is None else f"{x * 100:+.2f}%"
    num = lambda x: "–" if x is None else f"{x:.2f}"
    for action in ("buy", "skip"):
        s = sc["summary"][action]
        for h in sc["horizons"]:
            v = s[f"h{h}"]
            L.append(f"| {label[action]} | {s['n']} | {h}営業日 | {v['n']} | {pct(v['mean'])} | {pct(v['excess'])} | "
                     f"{pct(v.get('excess_equal'))} | {v['beat']} |")
    ex = sc.get("extra")
    if ex:
        L += ["", "## 日ごとのまとめ（選ぶ力）", "",
              "同じ日の銘柄は一緒に動くので、件数ではなく、判断のあった日を単位にまとめる。",
              f"**選ぶ力**は、その日に買ったものの平均（B）から、その日に調べた候補の全部（買い＋見送り）の平均（A）を引いたもの。"
              f"候補が{MIN_POOL}件以上で、買いと見送りの両方がある日だけ出す。",
              "相場が上がる時期は見送るだけで負け、下がる時期は見送るだけで勝つので、現金で持ったぶんは選ぶ力と分けて出す。", "",
              f"判断のあった日 {ex['decision_days']}、うち買いのあった日 {ex['days_with_buy']}。", "",
              "| 日数 | 選ぶ力の出た日 | 選ぶ力（B − A）の平均 | t値 | 買い − 見送り（全銘柄との差）の出た日 | その平均 | t値 |", "|---|---|---|---|---|---|---|"]
        for h in sc["horizons"]:
            a, b = sc["days"][f"h{h}"]["selection"], sc["days"][f"h{h}"]["buy_minus_skip"]
            L.append(f"| {h}営業日 | {a['days']} | {pct(a['mean'])} | {num(a['t'])} | {b['days']} | {pct(b['mean'])} | {num(b['t'])} |")
        most = max(sc["days"][f"h{h}"]["selection"]["days"] for h in sc["horizons"])
        L += ["", f"- 点検の節目は、選ぶ力の出た日が {CHECKPOINTS[0]}日と{CHECKPOINTS[1]}日。いまは {most}日。節目では採否を決めず、ばらつきを見て、判定に要る日数を決める（`research/threads/004`）。",
              "- t値は、日ごとの値のばらつきから計算した目安。2を超えても、それだけでは採らない。", ""]
        main = max(sc["horizons"])
        shown = [d for d in sc["by_day"] if d["n"]]
        if shown:
            L += [f"日ごとの内訳（{main}営業日。結果が出そろった日だけ数字が入る）：", "",
                  "| 判断の日 | 候補（N） | 買い（K） | 候補の平均（A） | 買ったものの平均（B） | 選ぶ力（B − A） | 現金で持ったぶん | テクニカルの表 |",
                  "|---|---|---|---|---|---|---|---|"]
            mark = {True: "見た", False: "見ていない", None: "–"}
            for d in shown:
                v = d.get(f"h{main}", {})
                L.append(f"| {d['date']} | {d['n']} | {d['k']} | {pct(v.get('all'))} | {pct(v.get('bought'))} | {pct(v.get('selection'))} | "
                         f"{pct(v.get('cash_part'))} | {mark[d['seen_table']]} |")
            L.append("")
        L += ["## 寄りまでの飛び、売ったあと、調べなかったきっかけ", "",
              f"- 判断の日の終値から、次の営業日の始値までの動き（平均）：買い {pct(ex['gap']['buy'])}、見送り {pct(ex['gap']['skip'])}。"
              f"寄りが高すぎて、口座では買われなかった買い：{ex['chased']} 件。",
              "- 上の騰落率は、すべて次の営業日の始値から数えている。寄りまでの飛びは、買っても取れないぶん。"]
        for key, text in (("sell", "売った銘柄の、売った日の始値からの値動き（全銘柄との差。マイナスなら、売って下落を避けた）"),
                          ("unexamined", "その日のきっかけのうち、調べなかった銘柄（全銘柄との差）"),
                          ("examined", "調べた銘柄（買い＋見送り。全銘柄との差）")):
            L.append(f"- {text}：" + "、".join(f"{h}営業日 {pct(ex[key][f'h{h}']['excess_equal'])}（{ex[key][f'h{h}']['done']} / {ex[key][f'h{h}']['n']} 件）"
                                              for h in sc["horizons"]) + "。")
        L += ["", "## テクニカルの状態の表を見た判断と、見ていない判断", "",
              "2026-12-21 の判断から、表を見てから判断している（`decisions/README.md`）。全銘柄との差の平均。"
              "同じ日に、見た場合と見ない場合を比べているわけではないので、表の効き目はここからは分からない。", "",
              "| | 判断 | 件数 | " + " | ".join(f"{h}営業日（結果が出た件数）" for h in sc["horizons"]) + " |",
              "|---|---|---|" + "---|" * len(sc["horizons"])]
        for key, text in (("seen", "表を見た"), ("not_seen", "表が取れなかった"), ("before", "表を使う前（〜2026-12-18）")):
            for act in ("buy", "skip"):
                g = ex["by_table"][key][act]
                n = g[f"h{sc['horizons'][0]}"]["n"]
                if n:
                    L.append(f"| {text} | {label[act]} | {n} | " +
                             " | ".join(f"{pct(g[f'h{h}']['excess_equal'])}（{g[f'h{h}']['done']}）" for h in sc["horizons"]) + " |")
        L += ["", "## トレンドの見立てごと", "",
              "2026-12-21 の判断から、調べた銘柄ごとに、トレンドラインの表とチャートを見て、トレンドの見立て（上昇・下降・もみ合い・分からない）を書いている。"
              "全銘柄との差の平均。過去の株価では、線を抜けたことは、その後の値動きを教えなかった（F-025）。見立てが役に立つかどうかは、ここに件数がたまってから見る。", "",
              "| 見立て | 判断 | 件数 | " + " | ".join(f"{h}営業日（結果が出た件数）" for h in sc["horizons"]) + " |",
              "|---|---|---|" + "---|" * len(sc["horizons"])]
        for view in (*TREND_VIEWS, None):
            for act in ("buy", "skip"):
                g = ex.get("by_trend", {}).get(str(view), {}).get(act)
                first = g[f"h{sc['horizons'][0]}"] if g else None
                if first and first["n"]:
                    L.append(f"| {view or '書いていない'} | {label[act]} | {first['n']} | " +
                             " | ".join(f"{pct(g[f'h{h}']['excess_equal'])}（{g[f'h{h}']['done']}）" for h in sc["horizons"]) + " |")
        L.append("")
    L += ["", "## 1件ごと", "",
          "| 判断の日 | 銘柄 | 判断 | 寄りまでの飛び | 5営業日 | 基準との差 | 全銘柄との差 | 20営業日 | 基準との差 | 全銘柄との差 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sc["rows"] + sc.get("sells", []):
        L.append(f"| {r['date']} | {r['code']} {names.get(r['code'], '')} | {label[r['action']]} | {pct(r.get('gap'))} | {pct(r.get('r5'))} | "
                 f"{pct(r.get('x5'))} | {pct(r.get('e5'))} | {pct(r.get('r20'))} | {pct(r.get('x20'))} | {pct(r.get('e20'))} |")
    return "\n".join(L) + "\n"
