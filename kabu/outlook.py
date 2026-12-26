"""毎営業日の相場観（outlook/日付.json）の確認と採点。

Claude が夕方に「日経平均がこれから上がる確率」を書き、あとで答え合わせをする。**どの口座にもつながっていない。**
決まりは outlook/README.md（最初の記録より前に固定）。値段だけでは向きを当てられなかった（F-065・F-066・F-067）ので、
ニュースや金利なども合わせた見方なら当てられるかを、前向きに確かめる。
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import decisions

INDEX = "^N225"
DROP = -0.08
# 質問：名前 → (何営業日先, 比べる相手がいつも言う確率)。比べる相手の確率は、1995〜2019年・2000〜2019年の割合。途中で変えない
ASKS = {"up_5": (5, 0.54), "up_20": (20, 0.55), "drop8_20": (20, 0.09)}
LABEL = {"up_5": "5営業日後に、今日より上", "up_20": "20営業日後に、今日より上", "drop8_20": "20営業日後に、今日より8%以上、下"}
ENOUGH = 240                       # これだけたまるまで、当てる力があるともないとも言わない


def validate(doc, date: str) -> list[str]:
    if not isinstance(doc, dict):
        return ["いちばん外側が { } の形でない"]
    e = []
    if doc.get("date") != date:
        e.append(f"date が {date} でない")
    try:
        if datetime.fromisoformat(str(doc.get("decided_at"))).tzinfo is None:
            e.append("decided_at に時差（+09:00）がない")
    except ValueError:
        e.append("decided_at が時刻として読めない")
    p = doc.get("p")
    if not isinstance(p, dict) or set(p) != set(ASKS):
        e.append(f"p は {'、'.join(ASKS)} の3つ")
    else:
        for k, v in p.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.02 <= v <= 0.98:
                e.append(f"p の {k} は 0.02〜0.98 の数")
        if not e and p["up_20"] + p["drop8_20"] > 1:
            e.append("20営業日後の「上」と「8%以上、下」を足すと1を超えている")
    for side, name in (("up_reasons", "上がる側の材料"), ("down_reasons", "下がる側の材料")):
        items = doc.get(side)
        if not isinstance(items, list) or not 1 <= len(items) <= 4:
            e.append(f"{name}（{side}）は1〜4件")
            continue
        for i, x in enumerate(items, 1):
            if not isinstance(x, dict) or not str(x.get("fact", "")).strip():
                e.append(f"{name}の{i}件目に fact がない")
            elif not str(x.get("source", "")).startswith("https://"):
                e.append(f"{name}の{i}件目に、確かめた資料のURL（source）がない")
    for k in ("why", "break_condition"):
        if not str(doc.get(k, "")).strip():
            e.append(f"{k} がない")
    if not isinstance(doc.get("missing"), list):
        e.append("missing（取れなかった材料。なければ []）がない")
    return e


def load(path: str | Path) -> tuple[dict | None, list[str]]:
    p = Path(path)
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as err:
        return None, [f"JSON として読めない（{err.msg}）"]
    e = validate(doc, p.stem)
    return (None if e else doc), e


def outcomes(close: pd.Series, date: str) -> dict:
    """答え。まだ日が来ていないものは None。その日の終値がなければ全部 None。"""
    c = close.dropna()
    day = pd.Timestamp(date)
    if day not in c.index:
        return dict.fromkeys(ASKS)
    i, out = c.index.get_loc(day), {}
    for k, (h, _) in ASKS.items():
        r = c.iloc[i + h] / c.iloc[i] - 1 if i + h < len(c) else None
        out[k] = None if r is None else int(r <= DROP if k.startswith("drop") else r > 0)
    return out


def collect(folder: str | Path, close: pd.Series, committed=decisions.committed_at) -> tuple[pd.DataFrame, list[str]]:
    """使える記録だけを表にする。間に合わなかった記録、形の誤りは、理由を返す。"""
    rows, bad, days = [], [], close.dropna().index
    for f in sorted(Path(folder).glob("????-??-??.json")):
        doc, e = load(f)
        if e:
            bad.append(f"{f.stem}：{e[0]}")
            continue
        later = days[days > pd.Timestamp(f.stem)]
        # 次の営業日の株価がまだ無いときは、次の平日で締め切りを見る
        nxt = later[0] if len(later) else pd.Timestamp(f.stem) + pd.offsets.BDay(1)
        ok, why = decisions.on_time(f, nxt.strftime("%Y-%m-%d"), committed)
        if not ok:
            bad.append(f"{f.stem}：{why}")
            continue
        y = outcomes(close, f.stem)
        rows.append({"date": pd.Timestamp(f.stem), **{f"p_{k}": doc["p"][k] for k in ASKS}, **{f"y_{k}": y[k] for k in ASKS}})
    return pd.DataFrame(rows), bad


def auc(p, y) -> float | None:
    p, y = np.asarray(p, float), np.asarray(y, int)
    a, b = int(y.sum()), int((1 - y).sum())
    if not a or not b:
        return None
    r = pd.Series(p).rank().to_numpy()
    return float((r[y == 1].sum() - a * (a + 1) / 2) / (a * b))


def score(T: pd.DataFrame) -> dict:
    """質問ごと：確率のずれ（二乗の平均）を、いつも同じ確率を言う相手と比べる。t値は、答えが重ならない長さごとにまとめてから出す。"""
    out = {}
    for k, (h, base) in ASKS.items():
        d = T.dropna(subset=[f"y_{k}"]) if len(T) else T
        if not len(d):
            out[k] = dict(n=0)
            continue
        p, y = d[f"p_{k}"].to_numpy(float), d[f"y_{k}"].to_numpy(int)
        gain = (base - y) ** 2 - (p - y) ** 2                                   # プラスなら、相手より近い
        block = pd.Series(gain).groupby(np.arange(len(gain)) // h).mean()
        t = block.mean() / block.std(ddof=1) * math.sqrt(len(block)) if len(block) >= 3 and block.std(ddof=1) > 0 else None
        out[k] = dict(n=len(d), happened=float(y.mean()), said=float(p.mean()), miss=float(((p - y) ** 2).mean()), base_miss=float(((base - y) ** 2).mean()),
                      gain=float(1 - ((p - y) ** 2).mean() / ((base - y) ** 2).mean()), blocks=len(block), t=t, auc=auc(p, y),
                      hit=float(((p > .5) == (y == 1)).mean()), always=float(max(y.mean(), 1 - y.mean())))
    return out


def markdown(T: pd.DataFrame, bad: list[str], asof: str) -> str:
    s = score(T)
    L = ["# 相場観の答え合わせ", "", f"株価は {asof} まで。使えた記録 {len(T)}日、使えなかった記録 {len(bad)}日。どの口座にもつながっていない。", "",
         f"**{ENOUGH}日たまるまで、当てる力があるともないとも言わない。**", "",
         "| 質問 | 答えの出た日 | 実際に起きた割合 | 言った確率の平均 | 確率のずれ（相手より） | t値（重ならない区切り） | 見分ける力 | 当たった割合（いつも同じことを言う人） |", "|---|---|---|---|---|---|---|---|"]
    for k in ASKS:
        r = s[k]
        if not r["n"]:
            L.append(f"| {LABEL[k]} | 0 | – | – | – | – | – | – |")
            continue
        f = lambda v, d=2: "–" if v is None else f"{v:.{d}f}"
        L.append(f"| {LABEL[k]} | {r['n']} | {r['happened']:.0%} | {r['said']:.0%} | {r['gain']:+.1%} | {f(r['t'])}（{r['blocks']}） | {f(r['auc'], 3)} | {r['hit']:.0%}（{r['always']:.0%}） |")
    L += ["", "- 確率のずれ：プラスなら、いつも同じ確率（54%、55%、9%）を言う相手より近い。", "- 見分ける力：0.5がでたらめ、1が完全。", ""]
    if bad:
        L += ["## 使えなかった記録", ""] + [f"- {b}" for b in bad] + [""]
    return "\n".join(L)
