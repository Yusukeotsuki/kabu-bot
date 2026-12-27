"""反論役の記録（dissent/日付.json）の、対象の決め方・確認・採点。

判断を書いた Claude とは別のエージェントが、買いに近い銘柄について「買ってはいけない理由」だけを書く。**どの口座にもつながっていない。**
決まりは dissent/README.md（最初の記録より前に固定）。反対が強かった銘柄ほど、本当にその後が悪いのかを、前向きに確かめる。
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import decisions

FOLDERS = ("decisions", "decisions_tech", "decisions_rebound")
TOP = 3                             # テクニカルの候補の順位の、上からいくつ
MAX_BUYS = 5
HORIZONS = (5, 20)
FIRST_LOOK, ENOUGH = 30, 240        # 30件で一度見る。役に立つかどうかは、240営業日ぶん（重ならない20営業日が12個）たまるまで言わない


def targets(root: str | Path, date: str) -> list[str]:
    """その日に反論を書く銘柄。買うと決めた銘柄（書いた順に5つまで）と、テクニカルの候補の順位の上から3つ。人もAIも選ばない。"""
    docs = {}
    for f in FOLDERS:
        p = Path(root) / f / f"{date}.json"
        if p.exists():
            docs[f] = json.loads(p.read_text(encoding="utf-8"))
    out = [str(it["code"]) for f in FOLDERS for it in docs.get(f, {}).get("decisions") or [] if it.get("action") == "buy"]
    out = list(dict.fromkeys(out))[:MAX_BUYS]
    return list(dict.fromkeys(out + [str(c) for c in (docs.get("decisions_tech", {}).get("rank") or [])[:TOP]]))


def validate(doc, date: str, want: list[str]) -> list[str]:
    if not isinstance(doc, dict):
        return ["いちばん外側が { } の形でない"]
    e = []
    if doc.get("date") != date:
        e.append(f"date が {date} でない")
    try:
        if datetime.fromisoformat(str(doc.get("written_at"))).tzinfo is None:
            e.append("written_at に時差（+09:00）がない")
    except ValueError:
        e.append("written_at が時刻として読めない")
    if doc.get("separate_agent") is not True:
        e.append("separate_agent が true でない（別のエージェントが書いたものだけを残す）")
    items = doc.get("items")
    if not isinstance(items, list) or [str(x.get("code")) if isinstance(x, dict) else None for x in items] != want:
        return e + [f"items が、対象の銘柄（{'、'.join(want) or 'なし'}）を、この順に1回ずつ並べたものになっていない"]
    for x in items:
        c, p = x["code"], x.get("p_worse")
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0.05 <= p <= 0.95:
            e.append(f"{c}：p_worse は 0.05〜0.95 の数")
        o = x.get("objections")
        if not isinstance(o, list) or not 1 <= len(o) <= 3:
            e.append(f"{c}：objections は1〜3件")
        else:
            for i, q in enumerate(o, 1):
                if not isinstance(q, dict) or not str(q.get("point", "")).strip() or not str(q.get("source", "")).startswith("https://"):
                    e.append(f"{c}：{i}件目の反対に、中身（point）か、確かめた資料のURL（source）がない")
        if not str(x.get("withdraw_if", "")).strip():
            e.append(f"{c}：withdraw_if（何が分かれば反対を取り下げるか）がない")
    ps = [x.get("p_worse") for x in items]
    if len(set(map(str, ps))) < len(ps):
        e.append("同じ日の中に、p_worse が同じ銘柄がある（どちらの反対が強いかを、差をつけて書く）")
    return e


def load(root: str | Path, date: str) -> tuple[dict | None, list[str]]:
    try:
        doc = json.loads((Path(root) / "dissent" / f"{date}.json").read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        return None, [f"JSON として読めない（{err.msg}）"]
    e = validate(doc, date, targets(root, date))
    return (None if e else doc), e


def collect(root: str | Path, opens: pd.DataFrame, closes: pd.DataFrame, universe: list[str], committed=decisions.committed_at) -> tuple[pd.DataFrame, list[str]]:
    """使える記録を表にする。e5・e20：次の営業日の始値から h 営業日目の終値までの、全銘柄の平均との差（答えが出ていなければ空）。"""
    rows, bad, days = [], [], closes.index
    uni = [c for c in universe if c in opens.columns and c in closes.columns]
    for f in sorted((Path(root) / "dissent").glob("????-??-??.json")):
        doc, e = load(root, f.stem)
        if e:
            bad.append(f"{f.stem}：{e[0]}")
            continue
        later = days[days > pd.Timestamp(f.stem)]
        nxt = later[0] if len(later) else pd.Timestamp(f.stem) + pd.offsets.BDay(1)
        ok, why = decisions.on_time(f, nxt.strftime("%Y-%m-%d"), committed)
        if not ok:
            bad.append(f"{f.stem}：{why}")
            continue
        for x in doc["items"]:
            r = {"date": pd.Timestamp(f.stem), "code": str(x["code"]), "p": float(x["p_worse"])}
            for h in HORIZONS:
                r[f"e{h}"] = None
                if len(later) >= h and r["code"] in uni:
                    i = days.get_loc(later[0])
                    move = closes.iloc[i + h - 1][uni] / opens.iloc[i][uni] - 1
                    if pd.notna(move[r["code"]]) and move.notna().sum() >= 10:
                        r[f"e{h}"] = float(move[r["code"]] - move.mean())
            rows.append(r)
    return pd.DataFrame(rows, columns=["date", "code", "p", *(f"e{h}" for h in HORIZONS)]), bad


def score(T: pd.DataFrame) -> dict:
    """h ごと：反対が強いほうの半分と弱いほうの半分、同じ日の中で「いちばん強い − いちばん弱い」。t値は、期間が重ならない長さごとにまとめてから出す。"""
    out = {}
    for h in HORIZONS:
        d = T.dropna(subset=[f"e{h}"]).astype({f"e{h}": float})
        r = dict(n=len(d), days=d.date.nunique())
        if len(d) >= 2:
            hard = d.p > d.p.median()
            r |= dict(strong=d[f"e{h}"][hard].mean(), weak=d[f"e{h}"][~hard].mean(), worse=float((d[f"e{h}"] < 0).mean()), said=float(d.p.mean()),
                      order=d.p.corr(d[f"e{h}"], method="spearman") if d.p.nunique() > 1 else None)
        gap = []
        for _, g in d.groupby("date"):
            if g.p.nunique() > 1:
                gap.append(g[f"e{h}"][g.p == g.p.max()].mean() - g[f"e{h}"][g.p == g.p.min()].mean())
        b = pd.Series(gap, dtype=float).groupby([i // h for i in range(len(gap))]).mean()
        r |= dict(gap=float(pd.Series(gap).mean()) if gap else None, gap_days=len(gap), t=float(b.mean() / b.std(ddof=1) * math.sqrt(len(b))) if len(b) >= 3 and b.std(ddof=1) > 0 else None, blocks=len(b))
        out[h] = r
    return out


def markdown(T: pd.DataFrame, bad: list[str], asof: str) -> str:
    s, f = score(T), lambda v, k="+.2%": "–" if v is None or v != v else format(v, k)
    n = s[HORIZONS[-1]]
    L = ["# 反論役の答え合わせ", "", f"株価は {asof} まで。使えた記録 {len(T)}件、使えなかった記録 {len(bad)}日。どの口座にもつながっていない。", "",
         f"**{ENOUGH}営業日ぶんの答えが出るまで、反論役が役に立つとも立たないとも言わない。**" + (f"（{FIRST_LOOK}件を超えたので、途中の数字を一度見る）" if n["n"] >= FIRST_LOOK and n["days"] < ENOUGH else ""), "",
         "| 何営業日後 | 件数・日数 | 反対が強かった半分 | 弱かった半分 | 同じ日の中で、強い − 弱い（t値） | 平均より悪かった割合（反論役が言った確率） | 順番の合い方 |", "|---|---|---|---|---|---|---|"]
    for h in HORIZONS:
        r = s[h]
        L.append(f"| {h} | {r['n']}・{r['days']} | {f(r.get('strong'))} | {f(r.get('weak'))} | {f(r['gap'])}（{f(r['t'], '.1f')}） | {f(r.get('worse'), '.0%')}（{f(r.get('said'), '.0%')}） | {f(r.get('order'), '+.2f')} |")
    L += ["", "- 数字は、全銘柄の平均との差。反論役が当たっているなら、「強い − 弱い」と「順番の合い方」がマイナスになる。", ""]
    return "\n".join(L + (["## 使えなかった記録", ""] + [f"- {b}" for b in bad] + [""] if bad else []))
