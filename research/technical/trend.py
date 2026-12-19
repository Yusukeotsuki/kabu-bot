"""トレンドラインを、決まりで引く（研究用。Codex の technical.py と同じ作法で、手元の株価ファイルを読むだけ）

Claude、2026-12-19。持ち主の依頼：「シグナルを受けて売買判断するときに、道具を使いながらトレンドを作る」。

線の引き方（誰が引いても同じ線になるように、数字で決めてある）：
1. **目立つ高値・安値**：その日の終値が、前後 k 営業日の中でいちばん高い（低い）日。後ろの k 日がたつまでは確定しないので、
   基準日から k 営業日以内の日は、まだ使わない（先の値を見ない）。
2. **支持線（上昇の線）**：直近 window 営業日の「目立つ安値」を2つ結んだ線のうち、あとの安値が前の安値より高い（か、tol% 以内でほぼ同じ）もので、
   結んだあと基準日まで、終値が線を tol% より下に割り込んでいないもの。その中で、線に触れた安値がいちばん多い線を選ぶ
   （同じなら、長い線、新しい線の順）。**抵抗線（下降の線）**は、切り下がる（か、ほぼ同じ）高値で同じことをする。
   右下がりの支持線や右上がりの抵抗線は引かない（終値から遠く離れた、意味のない線になるため。2026-12-19 に、実際の線を見て決めた）。
   線は、値段の対数の上でまっすぐ引く（傾きが「1日あたり何%」になる）。
3. **割り込み・上抜け**：前の営業日までの値で引いた線を、きょうの終値が tol% を超えて抜けたかどうか。線を引くときに、きょうの値は使っていない。
4. **向き**：直近の「目立つ高値」2つと「目立つ安値」2つが、どちらも切り上がっていれば上昇、どちらも切り下がっていれば下降、それ以外はもみ合い。
5. **回帰の線**：直近 window 営業日の終値（対数）に、まっすぐな線を当てはめたときの傾きと、当てはまりの良さ（R²）。

3つの長さ（短期・中期・長期）を、いつも同じ数字で出す。都合のいい長さだけを選ばないため。

    python -m research.technical.trend lines 6501 --asof 2026-12-18 --cache data_cache_lab
    python -m research.technical.trend chart 6501 --asof 2026-12-18 --cache data_cache_lab --out research/lab/charts/6501.png

外部と通信しない。口座や判断のファイルに触れない。**線は、いまの状態を数字にしたもので、この先の値動きを示すものではない。**
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .technical import price, read
except ImportError:                                    # ファイルを直接動かした場合（分析の実験室の lab-run）
    from research.technical.technical import price, read

SCALES = {"短期": {"k": 3, "window": 60, "tol": 1.0},
          "中期": {"k": 5, "window": 120, "tol": 1.5},
          "長期": {"k": 10, "window": 250, "tol": 2.0}}
MIN_SPAN = 2          # 結ぶ2点は、少なくとも k × MIN_SPAN 営業日あける


def pivots(values: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """前後 k 日の中でいちばん低い日（安値）と、いちばん高い日（高値）の位置。端の k 日は含まない。"""
    n = len(values)
    if n < 2 * k + 1:
        return np.array([], dtype=int), np.array([], dtype=int)
    win = np.lib.stride_tricks.sliding_window_view(values, 2 * k + 1)
    mid = np.arange(k, n - k)
    lows = mid[(win.argmin(axis=1) == k)]              # 同じ値が並んだら、最初の日だけ
    highs = mid[(win.argmax(axis=1) == k)]
    return lows, highs


def fit_line(logp: np.ndarray, piv: np.ndarray, tol: float, side: str, k: int) -> dict | None:
    """logp（対数の終値。最後が基準日）と、目立つ安値（side="support"）か高値（"resistance"）の位置から、線を1本選ぶ。

    戻り値の位置は logp の中の番号。割り込まれていない線があれば status="intact"、なければ、いちばん最近まで持った線を
    status="broken" として返す（broken_at が、最初に抜けた日の番号）。線が引けなければ None。
    """
    if len(piv) < 2:
        return None
    i, j = np.triu_indices(len(piv), 1)
    a, b = piv[i], piv[j]
    sign = 1.0 if side == "support" else -1.0
    keep = ((b - a) >= k * MIN_SPAN) & (sign * (logp[b] - logp[a]) >= -tol)       # 支持線は切り上がり、抵抗線は切り下がり（ほぼ水平も可）
    a, b = a[keep], b[keep]
    if not len(a):
        return None
    slope = (logp[b] - logp[a]) / (b - a)
    t = np.arange(len(logp))
    line = logp[a][:, None] + slope[:, None] * (t[None, :] - a[:, None])          # 線の値（組 × 日）
    out = (sign * (logp[None, :] - line) < -tol) & (t[None, :] >= a[:, None])     # 線を tol より外に抜けた日
    any_out = out.any(axis=1)
    first = np.where(any_out, out.argmax(axis=1), len(logp))
    ok = first > b                                                                # 2点の間で抜けている線は、線として成り立たない
    if not ok.any():
        return None
    near = np.abs(logp[piv][None, :] - line[:, piv]) <= tol                        # 線に触れた「目立つ点」
    touches = (near & (piv[None, :] >= a[:, None]) & (piv[None, :] < first[:, None])).sum(axis=1)
    intact = ok & ~any_out
    if intact.any():
        pool, status = np.flatnonzero(intact), "intact"
        order = np.lexsort((b[pool], b[pool] - a[pool], touches[pool]))            # 触れた数、長さ、新しさの順
    else:
        pool, status = np.flatnonzero(ok), "broken"
        order = np.lexsort((b[pool] - a[pool], touches[pool], first[pool]))        # いちばん最近まで持った線
    c = pool[order[-1]]
    last_touch = piv[(near[c]) & (piv >= a[c]) & (piv < first[c])]
    return {"status": status, "a": int(a[c]), "b": int(b[c]), "slope": float(slope[c]), "touches": int(touches[c]),
            "value_now": float(line[c, -1]), "broken_at": None if status == "intact" else int(first[c]),
            "last_touch": int(last_touch[-1]) if len(last_touch) else int(b[c])}


def _describe(line: dict | None, days: pd.DatetimeIndex, p: np.ndarray, offset: int) -> dict:
    if line is None:
        return {"status": "none"}
    d = lambda i: days[offset + i].date().isoformat()
    now = float(np.exp(line["value_now"]))
    out = {"status": line["status"], "from": d(line["a"]), "to": d(line["b"]),
           "from_close": float(p[offset + line["a"]]), "to_close": float(p[offset + line["b"]]),
           "slope_pct_per_20d": float(100 * np.expm1(20 * line["slope"])), "line_now": now,
           "gap_pct": float(100 * (p[-1] / now - 1)), "touches": line["touches"],
           "span_days": int(len(p) - 1 - offset - line["a"]), "last_touch": d(line["last_touch"])}
    if line["status"] == "broken":
        out["broken_on"] = d(line["broken_at"])
        out["days_since_break"] = int(len(p) - 1 - offset - line["broken_at"])
    return out


def analyze(p: pd.Series, k: int, window: int, tol: float) -> dict:
    """p は終値（最後が基準日）。基準日までの値だけで、線・向き・回帰を出す。"""
    v = p.to_numpy(dtype=float)
    need = window + k + 2
    if len(v) < need:
        raise ValueError(f"線を引くのに必要な日数が足りない（{need} 営業日）")
    logv, t = np.log(v), tol / 100.0
    lows, highs = pivots(logv, k)                         # 位置は p 全体の中の番号。確定したもの（基準日の k 日前まで）だけ

    def lines(end: int) -> dict:
        """end 日までの値で引いた線（end は p の中の番号）。"""
        start = end - window
        seg = logv[start:end + 1]
        res = {}
        for side, piv in (("support", lows), ("resistance", highs)):
            use = piv[(piv >= start) & (piv <= end - k)] - start
            res[side] = fit_line(seg, use, t, side, k)
        return res, start

    today, start = lines(len(v) - 1)
    before, start_prev = lines(len(v) - 2)                # 前の営業日までの値で引いた線
    out = {"k": k, "window": window, "tol_pct": tol,
           "support": _describe(today["support"], p.index, v, start),
           "resistance": _describe(today["resistance"], p.index, v, start)}
    for side, sign, key in (("support", 1.0, "support_break_today"), ("resistance", -1.0, "resistance_break_today")):
        ln = before[side]
        hit = False
        if ln is not None and ln["status"] == "intact":
            at_today = ln["value_now"] + ln["slope"]      # 線をきょうまで1日のばす
            hit = bool(sign * (logv[-1] - at_today) < -t)
        out[key] = hit
    seg_start = len(v) - 1 - window
    lo = lows[(lows >= seg_start) & (lows <= len(v) - 1 - k)]
    hi = highs[(highs >= seg_start) & (highs <= len(v) - 1 - k)]
    if len(lo) >= 2 and len(hi) >= 2:
        up_l, up_h = v[lo[-1]] > v[lo[-2]], v[hi[-1]] > v[hi[-2]]
        out["direction"] = "上昇" if (up_l and up_h) else "下降" if (not up_l and not up_h) else "もみ合い"
    else:
        out["direction"] = "判定できない"
    out["swing_lows"] = [{"day": p.index[i].date().isoformat(), "close": float(v[i])} for i in lo[-3:]]
    out["swing_highs"] = [{"day": p.index[i].date().isoformat(), "close": float(v[i])} for i in hi[-3:]]
    y = logv[seg_start:]
    x = np.arange(len(y), dtype=float)
    sl, ic = np.polyfit(x, y, 1)
    resid = y - (sl * x + ic)
    ss = float(((y - y.mean()) ** 2).sum())
    out["regression"] = {"slope_pct_per_20d": float(100 * np.expm1(20 * sl)),
                         "r2": float(1 - (resid ** 2).sum() / ss) if ss > 0 else None,
                         "position_sd": float(resid[-1] / resid.std(ddof=1)) if resid.std(ddof=1) > 0 else None}
    return out


def history_flags(p: pd.Series, k: int, window: int, tol: float, near: float = 3.0) -> pd.DataFrame:
    """過去のすべての日について、その日の引け時点の印を出す（検証用。analyze を毎日呼ぶのと同じ答えを、速く出す）。

    - support_break / resistance_break：前の営業日までの値で引いた線を、その日の終値が抜けた
    - near_support：その日までの値で引いた支持線が有効で、終値が線の上 near% 以内にある
    - has_support / has_resistance：その日、有効な線がある
    どの印も、その日より後の値を使っていない。
    """
    v = p.to_numpy(dtype=float)
    n, t = len(v), tol / 100.0
    cols = ["support_break", "resistance_break", "near_support", "has_support", "has_resistance"]
    out = pd.DataFrame(False, index=p.index, columns=cols)
    if n < window + k + 2:
        return out
    logv = np.log(v)
    lows, highs = pivots(logv, k)
    arr = {c: np.zeros(n, dtype=bool) for c in cols}
    for end in range(window + k, n):                      # end 日の引け時点の線
        start = end - window
        seg = logv[start:end + 1]
        for side, piv, sign in (("support", lows, 1.0), ("resistance", highs, -1.0)):
            use = piv[(piv >= start) & (piv <= end - k)] - start
            ln = fit_line(seg, use, t, side, k)
            if ln is None or ln["status"] != "intact":
                continue
            if end > window + k:                          # 状態の印は、analyze が答えを出せる日から（1日目は、割り込みの判定のためだけに使う）
                arr[f"has_{side}"][end] = True
                if side == "support" and 0 <= (logv[end] - ln["value_now"]) <= np.log1p(near / 100.0):
                    arr["near_support"][end] = True
            if end + 1 < n and sign * (logv[end + 1] - (ln["value_now"] + ln["slope"])) < -t:
                arr[f"{side}_break"][end + 1] = True
    for c in cols:
        out[c] = arr[c]
    return out


def load_close(cache: Path, code: str, asof, rows: int) -> pd.Series:
    cutoff = pd.Timestamp(asof)
    close = read(cache / "close.csv", cutoff)
    if close.empty or close.index[-1] != cutoff:
        raise ValueError("指定日の価格なし。休場・キャッシュの最終日を確認")
    if len(close) < rows:
        raise ValueError("線を引くのに必要な日数が不足")
    return price(close, code, close.index[-rows:])


def query(code: str, asof, cache: Path, scales: dict | None = None) -> dict:
    scales = scales or SCALES
    rows = max(s["window"] + s["k"] + 2 for s in scales.values())
    p = load_close(cache, code, asof, rows)
    return {"mode": "lines", "code": code, "asof": str(asof), "close": float(p.iloc[-1]), "research_only": True,
            "scales": {name: analyze(p.iloc[-(s["window"] + s["k"] + 2):], **s) for name, s in scales.items()}}


def chart(code: str, asof, cache: Path, out: Path, rows: int = 320) -> Path:
    """終値と、3つの長さの線を描いた画像（研究用。目で確かめるためのもの）。文字は英数字だけ（どの環境でも表示できるように）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    need = max(s["window"] + s["k"] + 2 for s in SCALES.values())
    p = load_close(cache, code, asof, max(rows, need))
    res = {name: analyze(p.iloc[-(s["window"] + s["k"] + 2):], **s) for name, s in SCALES.items()}
    fig, ax = plt.subplots(figsize=(11, 6), dpi=110)
    x = np.arange(len(p))
    ax.plot(x, p.to_numpy(), color="#222222", lw=1.3, label="close")
    for w, col in ((25, "#9aa5b1"), (75, "#c9b458"), (200, "#b07aa1")):
        ax.plot(x, p.rolling(w).mean().to_numpy(), color=col, lw=0.8, alpha=0.9, label=f"MA{w}")
    pos = {d: i for i, d in enumerate(p.index)}
    style = {"短期": ("short", ":"), "中期": ("mid", "-"), "長期": ("long", "--")}
    for name, r in res.items():
        eng, ls = style[name]
        for side, col in (("support", "#2a9d8f"), ("resistance", "#e76f51")):
            ln = r[side]
            if ln["status"] == "none":
                continue
            i0 = pos[pd.Timestamp(ln["from"])]
            slope = np.log1p(ln["slope_pct_per_20d"] / 100) / 20
            end = pos[pd.Timestamp(ln["broken_on"])] if ln["status"] == "broken" else len(p) - 1
            xs = np.arange(i0, end + 1)
            ys = ln["from_close"] * np.exp(slope * (xs - i0))
            ax.plot(xs, ys, color=col, ls=ls, lw=1.6 if name == "中期" else 1.1, alpha=1.0 if ln["status"] == "intact" else 0.45,
                    label=f"{side} ({eng}{', broken' if ln['status'] == 'broken' else ''}, touches {ln['touches']})")
        s = SCALES[name]
        if name == "中期":
            lo, hi = pivots(np.log(p.to_numpy()), s["k"])
            ax.scatter(lo, p.to_numpy()[lo], marker="^", s=22, color="#2a9d8f", zorder=3)
            ax.scatter(hi, p.to_numpy()[hi], marker="v", s=22, color="#e76f51", zorder=3)
    ax.set_yscale("log")
    ticks = np.linspace(0, len(p) - 1, 8).astype(int)
    ax.set_xticks(ticks)
    ax.set_xticklabels([p.index[i].strftime("%Y-%m-%d") for i in ticks], fontsize=8)
    lo_, hi_ = float(p.min()), float(p.max())
    yt = np.linspace(lo_, hi_, 7)
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{v:,.0f}" for v in yt], fontsize=8)
    ax.minorticks_off()
    ax.grid(True, alpha=0.25)
    ax.set_title(f"{code}  close and rule-based trend lines  (as of {p.index[-1].date()}, log scale, triangles = mid-scale swing points)",
                 fontsize=10)
    ax.legend(fontsize=7, loc="best", ncol=2, framealpha=0.85)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def parser():
    ap = argparse.ArgumentParser(description="決まりで引くトレンドライン（研究用）", allow_abbrev=False)
    ap.add_argument("action", choices=["lines", "chart"])
    ap.add_argument("code")
    ap.add_argument("--asof", type=date.fromisoformat, required=True)
    ap.add_argument("--cache", type=Path, default=Path("data_cache"))
    ap.add_argument("--k", type=int, help="1つの長さだけを試すとき：前後何営業日でいちばんの高値・安値か")
    ap.add_argument("--window", type=int, help="1つの長さだけを試すとき：何営業日ぶんで線を引くか")
    ap.add_argument("--tol", type=float, help="1つの長さだけを試すとき：線からのずれを何%まで許すか")
    ap.add_argument("--out", type=Path, help="chart の出力先（.png）")
    return ap


def main(argv=None) -> int:
    try:
        a = parser().parse_args(argv)
        if a.action == "chart":
            if not a.out or a.out.suffix != ".png":
                raise ValueError("chart は --out に .png の出力先を指定")
            print(f"保存：{chart(a.code, a.asof, a.cache, a.out)}")
            return 0
        custom = [a.k, a.window, a.tol]
        scales = None
        if any(v is not None for v in custom):
            if not all(v is not None for v in custom) or not (1 <= a.k <= 60 and 20 <= a.window <= 1000 and 0 < a.tol <= 20):
                raise ValueError("k・window・tol は3つそろえて指定（k は1〜60、window は20〜1000、tol は0より大きく20以下）")
            scales = {"指定": {"k": a.k, "window": a.window, "tol": a.tol}}
        print(json.dumps(query(a.code, a.asof, a.cache, scales), ensure_ascii=False, allow_nan=False, indent=2))
        return 0
    except (ValueError, OSError, KeyError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
