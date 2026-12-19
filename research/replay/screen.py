"""全銘柄をテクニカルの条件でふるいにかけ、当たった銘柄を「買うかどうか検討する候補」にする（研究用の部品）

Claude、2026-12-19。持ち主の依頼：「テクニカルな分析を全株で実施して、シグナルに当たるものを購入検討できないか。もっと早く検証してほしい」。

ここにあるもの：
- `fired`：その日に条件に当たった銘柄（条件は下の SIGNALS。どれも、その日の終値までで決まる）
- `pick`：候補が多い日に、結果と関係のない決め方（ハッシュの小さい順）で上限まで選ぶ
- `features`：候補1銘柄の、その日までの状態（移動平均、トレンドライン、値動きの形）。**銘柄名・日付・値段そのものは入れない**
- `render`：判断する側に渡す文章（目隠しの材料）
- `evaluate`：判断の採点（上位半分 − 候補の全部、など）

条件（SIGNALS。2026-12-19 に固定。結果を見て選んでいない）：
- R短・R中・R長：抵抗線（切り下がる高値を結んだ線）を、終値が上に抜けた（短期・中期・長期。`research/technical/trend.py` の決まり）
- MA25↑・MA75↑・MA200↑：終値が、25・75・200日の移動平均を下から上に抜けた（Codex の `technical.py` の cross_up と同じ決まり）
- 高値：終値が前日までの20日の終値の高値を超え、出来高が前20日平均の2倍以上

過去の株価では、こうした条件に当たった銘柄を機械的に買っても、全銘柄の平均を上回らなかった（F-001、F-006、F-020、F-025）。
ふるいは候補を集める道具で、確かめたいのは「その中から選べるか」。
"""

from __future__ import annotations

import hashlib
import json
import math
from statistics import mean, stdev

import numpy as np
import pandas as pd

from research.technical import trend

SIGNALS = ("R短", "R中", "R長", "MA25↑", "MA75↑", "MA200↑", "高値")
SCALE_SIGNAL = {"短期": "R短", "中期": "R中", "長期": "R長"}
CAP = 8                    # 1日に判断する候補の上限
MIN_POOL = 3               # 選ぶ力を出すのに要る候補の数
NEED = 262 + 2             # 長期の線（250日＋10日＋2日）と、250日の値動きに要る日数
VIEWS = ("上昇", "下降", "もみ合い", "分からない")


def _h(*parts) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()


def series(closes: pd.DataFrame, code: str) -> pd.Series:
    """値のある日だけをつないだ終値（線や平均は、これで計算する）。"""
    return closes[code].dropna().astype(float)


def fired(closes: pd.DataFrame, volumes: pd.DataFrame, days: pd.DatetimeIndex) -> dict:
    """days の各日に、条件に当たった銘柄と、当たった条件。戻り値は {日付: {コード: [条件…]}}。

    どの日の印も、その日までの終値と出来高だけで決まる（`trend.history_flags` と、前日までの平均・高値を使う）。
    """
    out = {d: {} for d in days}
    first = days[0]
    for code in closes.columns:
        p = series(closes, code)
        if len(p) < NEED or p.index[-1] < first:
            continue
        start = max(0, int(p.index.searchsorted(first)) - NEED)
        p = p.iloc[start:]
        marks = {}
        for scale, s in trend.SCALES.items():
            marks[SCALE_SIGNAL[scale]] = trend.history_flags(p, **s)["resistance_break"]
        for w in (25, 75, 200):
            delta = p - p.rolling(w).mean()
            marks[f"MA{w}↑"] = (delta > 0) & (delta.shift() <= 0)
        v = pd.to_numeric(volumes[code].reindex(p.index), errors="coerce") if code in volumes else pd.Series(np.nan, index=p.index)
        base = v.shift().rolling(20).mean()
        marks["高値"] = (p > p.shift().rolling(20).max()) & (v >= 2 * base.where(base > 0))
        table = pd.DataFrame(marks).fillna(False)
        enough = pd.Series(np.arange(len(p)) >= NEED - 1, index=p.index)      # 日数が足りない間は、候補にしない
        for d in table.index.intersection(days):
            if enough[d]:
                hit = [name for name in SIGNALS if bool(table.at[d, name])]
                if hit:
                    out[d][code] = hit
    return out


def pick(codes, seed: str, day, cap: int = CAP) -> list:
    """候補が上限より多い日に、結果と関係のない決め方で選ぶ：sha256("v1|種|日付|コード") の小さい順（議論004の決め方）。"""
    day = pd.Timestamp(day).date().isoformat()
    return sorted(codes, key=lambda c: _h("v1", seed, day, c))[:cap]


def day_keys(days, seed: str) -> dict:
    """日付 → 目隠しの名前（d001…）。日付の順番が分からないように、ハッシュの順に並べる。"""
    order = sorted(days, key=lambda d: _h("day", seed, pd.Timestamp(d).date().isoformat()))
    return {d: f"d{i + 1:03d}" for i, d in enumerate(order)}


def _ret(p: pd.Series, n: int):
    return float(p.iloc[-1] / p.iloc[-1 - n] - 1) if len(p) > n else None


def market(closes: pd.DataFrame, day, n_signals: int) -> dict:
    """その日の相場全体の状態（対象の銘柄の平均）。"""
    c = closes.loc[:day]
    last = c.iloc[-1]
    out = {"signals_today": int(n_signals)}
    for n in (5, 20, 60):
        prev = c.iloc[-1 - n] if len(c) > n else None
        out[f"r{n}"] = None if prev is None else float((last / prev - 1).mean())
    for w in (25, 200):
        ma = c.tail(w).mean() if len(c) >= w else None
        out[f"above_ma{w}"] = None if ma is None else float((last > ma)[last.notna() & ma.notna()].mean())
    return out


def features(p: pd.Series, v: pd.Series | None, mkt: dict, signals: list) -> dict:
    """候補1銘柄の状態。p は、その日までの終値（最後がその日）。銘柄名・日付・値段そのものは入れない。"""
    last = float(p.iloc[-1])
    f = {"signals": list(signals), "ret": {f"r{n}": _ret(p, n) for n in (1, 5, 20, 60, 120, 250)}}
    for n in (20, 60):
        f[f"rel{n}"] = None if f["ret"][f"r{n}"] is None or mkt.get(f"r{n}") is None else f["ret"][f"r{n}"] - mkt[f"r{n}"]
    f["ma_gap"] = {str(w): (float(last / p.tail(w).mean() - 1) if len(p) >= w else None) for w in (5, 25, 75, 200)}
    f["ma200_slope20"] = float(p.tail(200).mean() / p.iloc[:-20].tail(200).mean() - 1) if len(p) >= 220 else None
    year = p.tail(250)
    hi, lo = float(year.max()), float(year.min())
    f["range250_pos"] = None if hi <= lo else (last - lo) / (hi - lo)
    f["drawdown250"] = last / hi - 1
    f["vol_ratio20"] = None
    if v is not None:
        v = pd.to_numeric(v.reindex(p.index), errors="coerce")
        base = v.iloc[-21:-1].mean()
        if len(v) > 20 and base == base and base > 0 and v.iloc[-1] == v.iloc[-1]:
            f["vol_ratio20"] = float(v.iloc[-1] / base)
    f["sd20"] = float(p.pct_change().tail(20).std()) if len(p) > 21 else None
    f["trend"] = {}
    for scale, s in trend.SCALES.items():
        need = s["window"] + s["k"] + 2
        if len(p) < need:
            f["trend"][scale] = None
            continue
        r = trend.analyze(p.iloc[-need:], **s)
        lines = {}
        for side in ("support", "resistance"):
            ln = r[side]
            if ln["status"] == "none":
                lines[side] = {"status": "none"}
                continue
            lines[side] = {"status": ln["status"], "slope20": ln["slope_pct_per_20d"] / 100, "touches": ln["touches"], "span": ln["span_days"]}
            if ln["status"] == "intact":
                lines[side]["gap"] = ln["gap_pct"] / 100
            else:
                lines[side]["broken_days_ago"] = ln["days_since_break"]
        f["trend"][scale] = {"direction": r["direction"], **lines, "support_break_today": r["support_break_today"],
                             "resistance_break_today": r["resistance_break_today"],
                             "reg_slope20": r["regression"]["slope_pct_per_20d"] / 100, "reg_r2": r["regression"]["r2"]}
    weekly = p.iloc[::-1].iloc[::5].iloc[:53].iloc[::-1]                     # その日から5営業日おきにさかのぼった終値（約1年）
    f["weekly"] = [round(float(x / last * 100), 1) for x in weekly]
    f["daily"] = [round(float(x / last * 100), 1) for x in p.tail(21)]
    return f


# ---- 判断する側に渡す文章（目隠し） ----

def _p(x, d=1, sign=True) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    return f"{x * 100:+.{d}f}" if sign else f"{x * 100:.{d}f}"


def _line(ln: dict) -> str:
    if ln["status"] == "none":
        return "なし"
    base = f"傾き{_p(ln['slope20'])}%/20日・触れた数{ln['touches']}・{ln['span']}日前から"
    if ln["status"] == "intact":
        return f"有効（終値は線の{_p(ln['gap'])}%）{base}"
    return f"{ln['broken_days_ago']}日前に抜けた・{base}"


def render_candidate(cid: str, f: dict) -> list[str]:
    r, g = f["ret"], f["ma_gap"]
    L = [f"### {cid}　当たった条件：{'、'.join(f['signals'])}",
         f"- 騰落(%)：1日 {_p(r['r1'])}｜5日 {_p(r['r5'])}｜20日 {_p(r['r20'])}｜60日 {_p(r['r60'])}｜120日 {_p(r['r120'])}｜250日 {_p(r['r250'])}"
         f"｜相場平均との差 20日 {_p(f['rel20'])}・60日 {_p(f['rel60'])}",
         f"- 移動平均からの離れ(%)：5日 {_p(g['5'])}｜25日 {_p(g['25'])}｜75日 {_p(g['75'])}｜200日 {_p(g['200'])}｜200日平均の向き(20日前比) {_p(f['ma200_slope20'])}%",
         f"- 250日の値幅の中の位置 {_p(f['range250_pos'], 0, False)}%（100が高値）｜250日高値から {_p(f['drawdown250'])}%"
         f"｜出来高 {'–' if f['vol_ratio20'] is None else format(f['vol_ratio20'], '.1f')}倍（前20日平均比）｜1日の値動きの荒さ {_p(f['sd20'], 1, False)}%"]
    for scale, t in f["trend"].items():
        if t is None:
            L.append(f"- {scale}の線：日数が足りない")
            continue
        today = "・".join(x for x, hit in (("きょう支持線を割り込んだ", t["support_break_today"]), ("きょう抵抗線を上抜けた", t["resistance_break_today"])) if hit)
        r2 = "–" if t["reg_r2"] is None else f"{t['reg_r2']:.2f}"
        L.append(f"- {scale}の線：高値・安値の向き {t['direction']}｜支持線 {_line(t['support'])}｜抵抗線 {_line(t['resistance'])}"
                 f"｜回帰の傾き {_p(t['reg_slope20'])}%/20日（当てはまり{r2}）" + (f"｜{today}" if today else ""))
    L.append("- 週ごとの終値（古い→新しい。きょう=100）：" + " ".join(f"{x:g}" for x in f["weekly"]))
    L.append("- 直近21日の終値（古い→新しい。きょう=100）：" + " ".join(f"{x:g}" for x in f["daily"]))
    return L


def render_day(key: str, mkt: dict, cands: dict) -> list[str]:
    L = [f"## {key}　候補 {len(cands)} 件",
         f"相場全体（対象の全銘柄の平均）：5日 {_p(mkt['r5'])}%｜20日 {_p(mkt['r20'])}%｜60日 {_p(mkt['r60'])}%"
         f"｜25日平均より上の銘柄 {_p(mkt['above_ma25'], 0, False)}%｜200日平均より上 {_p(mkt['above_ma200'], 0, False)}%"
         f"｜きょう条件に当たった銘柄の数 {mkt['signals_today']}", ""]
    for cid, f in cands.items():
        L += render_candidate(cid, f) + [""]
    return L


def commitment(mapping: dict) -> str:
    """目隠しの対応表（日の名前 → 日付、候補の名前 → コード）の指紋。判断の前に残し、採点のときに同じかを確かめる。"""
    return hashlib.sha256(json.dumps(mapping, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


# ---- 採点 ----

def _t(xs):
    xs = [x for x in xs if x is not None]
    return mean(xs) / stdev(xs) * math.sqrt(len(xs)) if len(xs) >= 3 and stdev(xs) > 0 else None


def _stats(xs) -> dict:
    xs = [x for x in xs if x is not None]
    return {"n": len(xs), "mean": mean(xs) if xs else None, "t": _t(xs), "win": (sum(x > 0 for x in xs) / len(xs)) if xs else None}


def check_answer(ans: dict, ids: list) -> list[str]:
    """判断1日ぶんの形を確かめる。問題があれば、その内容を返す。"""
    errs = []
    rank = ans.get("rank")
    if not isinstance(rank, list) or sorted(rank) != sorted(ids):
        errs.append("rank が、候補の全部を1回ずつ並べたものになっていない")
    buy = ans.get("buy", [])
    if not isinstance(buy, list) or not set(buy) <= set(ids) or len(set(buy)) != len(buy):
        errs.append("buy が、候補の中から選んだものになっていない")
    view = ans.get("view", {})
    if not isinstance(view, dict) or not set(view) <= set(ids) or any(v not in VIEWS for v in view.values()):
        errs.append("view が、決まった4つの見立てになっていない")
    return errs


def _spearman(a, b):
    if len(a) < 3:
        return None
    ra, rb = pd.Series(a).rank(), pd.Series(b).rank()
    if ra.nunique() < 2 or rb.nunique() < 2:
        return None
    return float(ra.corr(rb))


def evaluate(days: list[dict]) -> dict:
    """days の1件は {"key", "week", "returns": {候補: 騰落}, "rank": [候補…], "buy": [候補…], "view": {候補: 見立て}, "universe": 全銘柄の平均}。

    騰落が欠けた候補は外す。残りが MIN_POOL 件以上の日だけ、選ぶ力を出す。
    - top_half：順位の上位半分（切り捨て。最低1件）の平均 − 候補の全部の平均。**主に見る数字**
    - top1：1位 − 候補の全部の平均
    - buy：買うとしたものの平均 − 候補の全部の平均（買いが0件か全部の日は出さない）
    - ic：順位と騰落の順位相関（1位ほど上がれば＋）
    - screen：候補の全部の平均 − 対象の全銘柄の平均（ふるいそのものの成績。選ぶ力ではない）
    まとめは、日を単位にした平均とt値、週を単位にした平均とt値（保有期間が重なるので、週のほうを判定に使う）。
    """
    rows, by_view = [], {v: [] for v in VIEWS}
    for d in days:
        rets = {c: r for c, r in d["returns"].items() if r is not None and r == r}
        row = {"key": d["key"], "week": d["week"], "n": len(rets), "k": len([c for c in d.get("buy", []) if c in rets])}
        if len(rets) >= MIN_POOL:
            avg = mean(rets.values())
            rank = [c for c in d["rank"] if c in rets]
            top = rank[:max(1, len(rank) // 2)]
            row["top_half"] = mean(rets[c] for c in top) - avg
            row["top1"] = rets[rank[0]] - avg
            bought = [c for c in d.get("buy", []) if c in rets]
            if 0 < len(bought) < len(rets):
                row["buy"] = mean(rets[c] for c in bought) - avg
            row["ic"] = _spearman([-rank.index(c) for c in rets], [rets[c] for c in rets])
            if d.get("universe") is not None:
                row["screen"] = avg - d["universe"]
            for c, v in d.get("view", {}).items():
                if c in rets and v in by_view:
                    by_view[v].append(rets[c] - avg)
        rows.append(row)
    out = {"days": rows, "by_view": {v: _stats(xs) for v, xs in by_view.items()}}
    for name in ("top_half", "top1", "buy", "ic", "screen"):
        vals = [r[name] for r in rows if r.get(name) is not None]
        weeks = {}
        for r in rows:
            if r.get(name) is not None:
                weeks.setdefault(r["week"], []).append(r[name])
        out[name] = {"day": _stats(vals), "week": _stats([mean(v) for v in weeks.values()])}
    return out


def mechanical_rank(feats: dict, how: str, seed: str = "", key: str = "") -> list:
    """機械的な決め方での順位（比べる相手）。feats は {候補: features の戻り値}。

    momentum：20日の騰落が高い順。reversal：低い順。near_high：250日の値幅の中の位置が高い順。random：ハッシュの順（でたらめ）。
    """
    def val(c, name, sub=None):
        x = feats[c][name] if sub is None else feats[c][name][sub]
        return -math.inf if x is None else x
    if how == "momentum":
        return sorted(feats, key=lambda c: -val(c, "ret", "r20"))
    if how == "reversal":
        return sorted(feats, key=lambda c: val(c, "ret", "r20"))
    if how == "near_high":
        return sorted(feats, key=lambda c: -val(c, "range250_pos"))
    if how == "random":
        return sorted(feats, key=lambda c: _h("mech", seed, key, c))
    raise ValueError(how)
