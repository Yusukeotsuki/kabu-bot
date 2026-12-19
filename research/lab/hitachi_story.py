"""日立製作所（6501）の株価の形を、数字で整理する（説明のための集計。検証ではない。何も残さない）

Claude、2026-12-19。持ち主の問い：「日立の株価がなぜこの形をしているか。低いときに、買いどきを予想できたか」。
ここは、株価の形（年ごとの動き、大きな下げと底、底のときの状態）を数字にするだけ。理由は、公開の資料で別に調べる。
底を「あとから見て」選んでいるので、ここに出る「底のあとの騰落」は、あと知恵の数字。

    tools/lab.sh research/lab/hitachi_story.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from kabu import lab
from kabu.runner import load_config, settled_cutoff

CODE = "6501"


def troughs(p: pd.Series, depth: float = 0.25):
    """高値から depth 以上下げた区間ごとに、高値・底・高値を取り戻した日。"""
    out, peak_i, i = [], 0, 1
    v = p.to_numpy()
    while i < len(v):
        if v[i] >= v[peak_i]:
            peak_i = i
            i += 1
            continue
        if v[i] / v[peak_i] - 1 <= -depth:
            j = i
            low_i = i
            while j < len(v) and v[j] < v[peak_i]:
                if v[j] < v[low_i]:
                    low_i = j
                j += 1
            out.append((p.index[peak_i], p.index[low_i], p.index[j] if j < len(v) else None, v[low_i] / v[peak_i] - 1))
            peak_i, i = j if j < len(v) else len(v) - 1, j + 1
            continue
        i += 1
    return out


def main():
    panel = lab.load(load_config(), cutoff=settled_cutoff())
    p = panel.closes[CODE].dropna()
    nk = panel.index_closes["^N225"].reindex(p.index)
    tp = panel.index_closes["1306"].reindex(p.index) if "1306" in panel.index_closes else None
    print(f"日立（6501）：{p.index[0].date()}〜{p.index[-1].date()}、{len(p)}日。Yahoo Finance の調整済みの終値（分割と配当で調整）。")
    raw = getattr(panel, "raw_closes", None)
    if raw is not None and CODE in raw:
        r = raw[CODE].dropna()
        print(f"調整前の終値（分割だけ調整）：最初 {r.iloc[0]:,.0f}円、最後 {r.iloc[-1]:,.0f}円")
    print("\n## 年ごと（調整済み）")
    print("| 年 | 年末 | 年の高値 | 年の安値 | 日立 | 日経平均 | 1306 |")
    print("|---|---|---|---|---|---|---|")
    for y, g in p.groupby(p.index.year):
        prev = p[p.index.year < y]
        base = prev.iloc[-1] if len(prev) else g.iloc[0]
        nky = nk[nk.index.year == y].dropna()
        nkp = nk[nk.index.year < y].dropna()
        nkr = (nky.iloc[-1] / (nkp.iloc[-1] if len(nkp) else nky.iloc[0]) - 1) if len(nky) else np.nan
        tr = np.nan
        if tp is not None:
            ty, tpv = tp[tp.index.year == y].dropna(), tp[tp.index.year < y].dropna()
            if len(ty) and len(tpv):
                tr = ty.iloc[-1] / tpv.iloc[-1] - 1
        print(f"| {y} | {g.iloc[-1]:,.0f} | {g.max():,.0f} | {g.min():,.0f} | {lab.pct(g.iloc[-1] / base - 1, 0)} | {lab.pct(nkr, 0)} | {lab.pct(tr, 0)} |")
    ma200 = p.rolling(200).mean()
    rel60 = (p / p.shift(60)) / (nk / nk.shift(60)) - 1
    print("\n## 高値から25%以上下げた区間（底は、あとから見たもの）")
    print("| 高値の日 | 底の日 | 下げ | 同じ期間の日経平均 | 高値を取り戻した日 | 底で200日平均から | 底までの60日、日経平均との差 | 底から60日 | 底から250日 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for peak, low, back, dd in troughs(p):
        nkd = nk.loc[low] / nk.loc[peak] - 1
        i = p.index.get_loc(low)
        f60 = p.iloc[i + 60] / p.iloc[i] - 1 if i + 60 < len(p) else np.nan
        f250 = p.iloc[i + 250] / p.iloc[i] - 1 if i + 250 < len(p) else np.nan
        print(f"| {peak.date()} | {low.date()} | {lab.pct(dd, 0)} | {lab.pct(nkd, 0)} | {back.date() if back is not None else 'まだ'} | "
              f"{lab.pct(p.loc[low] / ma200.loc[low] - 1, 0)} | {lab.pct(rel60.loc[low], 0)} | {lab.pct(f60, 0)} | {lab.pct(f250, 0)} |")
    print("\n## 目立つ底（前後120営業日で最も安く、直前250日の高値から25%以上下）")
    print("| 底の日 | 底値 | 直前250日の高値から | 同じ期間の日経平均 | 底の前60日の日経平均との差 | 底で200日平均から | 底から20日 | 底から60日 | 底から250日 |")
    print("|---|---|---|---|---|---|---|---|---|")
    v = p.to_numpy()
    for i in range(len(v)):
        lo, hi = max(0, i - 120), min(len(v), i + 121)
        if v[i] != v[lo:hi].min() or i < 250:
            continue
        j = int(np.argmax(v[i - 250:i])) + i - 250
        dd = v[i] / v[j] - 1
        if dd > -0.25:
            continue
        d = p.index[i]
        f = lambda n: lab.pct(v[i + n] / v[i] - 1, 0) if i + n < len(v) else "–"
        print(f"| {d.date()} | {v[i]:,.0f} | {lab.pct(dd, 0)}（{p.index[j].date()}） | {lab.pct(nk.iloc[i] / nk.iloc[j] - 1, 0)} | "
              f"{lab.pct(rel60.iloc[i], 0)} | {lab.pct(v[i] / ma200.iloc[i] - 1, 0)} | {f(20)} | {f(60)} | {f(250)} |")
    print("\n## 直近の状態")
    for n in (20, 60, 120, 250):
        print(f"- {n}日の騰落：日立 {lab.pct(p.iloc[-1] / p.iloc[-1 - n] - 1, 1)}、日経平均 {lab.pct(nk.iloc[-1] / nk.iloc[-1 - n] - 1, 1)}")
    print(f"- 200日平均から：{lab.pct(p.iloc[-1] / ma200.iloc[-1] - 1, 1)}。上場来（このデータの中）の高値から：{lab.pct(p.iloc[-1] / p.max() - 1, 1)}（高値 {p.idxmax().date()}）")
    print("\n## 月末の終値（直近24か月、調整済み）")
    m = p.groupby(p.index.to_period("M")).last().tail(24)
    print("  ".join(f"{k}: {v:,.0f}" for k, v in m.items()))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 6), dpi=110)
    ax.plot(p.index, p.values, color="#222", lw=1.1, label="Hitachi 6501 (adjusted)")
    ax.plot(ma200.index, ma200.values, color="#b07aa1", lw=0.9, label="200-day average")
    nkr = nk / nk.dropna().iloc[0] * p.iloc[0]
    ax.plot(nkr.index, nkr.values, color="#9aa5b1", lw=0.9, label="Nikkei 225 (rebased)")
    for peak, low, back, dd in troughs(p):
        ax.scatter([low], [p.loc[low]], color="#e76f51", s=30, zorder=3)
        ax.annotate(f"{low.date()}\n{dd * 100:.0f}%", (low, p.loc[low]), textcoords="offset points", xytext=(0, -26), ha="center", fontsize=7)
    ax.set_yscale("log")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title(f"Hitachi (6501) since {p.index[0].year}, log scale. Red dots: lows after 25%+ declines (chosen in hindsight)", fontsize=10)
    fig.tight_layout()
    out = Path("lab_charts") / str(p.index[-1].date()) / f"{CODE}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"\nチャート：{out}")


if __name__ == "__main__":
    main()
