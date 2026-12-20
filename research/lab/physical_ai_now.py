"""物理AIの銘柄の、いまの位置と株価の倍率を表にする（説明のための集計。検証ではない。売買の判断ではない）

Claude、2026-12-20。持ち主の問い：「フィジカルAIの銘柄の中で、いま割安と考えられる株は」。
地図（ai_map/map_v1.csv、2026-12-18 に固定）で物理AIの経路 P が 1 以上の、対象内の銘柄を並べる。
株価の位置は lab.load の終値から。PER・PBR は Yahoo Finance の会社情報から取り、取れなければ「取れず」と書く（埋めない）。

    tools/lab.sh research/lab/physical_ai_now.py
"""

import csv

import numpy as np

from kabu import lab
from kabu.runner import load_config, settled_cutoff


def info(code):
    try:
        import yfinance as yf
        d = yf.Ticker(f"{code}.T").info or {}
    except Exception:
        return {}
    return {k: d.get(k) for k in ("trailingPE", "forwardPE", "priceToBook", "dividendYield")}


def f(x, nd=1, suffix=""):
    return "取れず" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}{suffix}"


def main():
    panel = lab.load(load_config(), cutoff=settled_cutoff())
    with open("ai_map/map_v1.csv", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if int(r["P"]) >= 1 and r["in_universe"] == "1"]
    closes = panel.closes
    last = closes.index[-1]
    print(f"株価は {last.date()} の終値まで。{len(rows)}銘柄。PER・PBR は Yahoo Finance の会社情報（取得した時点の値）。\n")
    out = []
    for r in rows:
        c = r["code"]
        if c not in closes:
            out.append((r, None))
            continue
        p = closes[c].dropna()
        if len(p) < 260:
            out.append((r, None))
            continue
        now = p.iloc[-1]
        hi = p.iloc[-250:].max()
        ma200 = p.iloc[-200:].mean()
        y1 = now / p.iloc[-250] - 1
        y5 = p.iloc[-1250:]
        pos5 = (now - y5.min()) / (y5.max() - y5.min()) if y5.max() > y5.min() else np.nan
        out.append((r, dict(now=now, dd=now / hi - 1, gap=now / ma200 - 1, y1=y1, pos5=pos5, **info(c))))
    out.sort(key=lambda t: (-int(t[0]["P"]), t[1]["dd"] if t[1] else 9))
    print("| コード | 名前 | P | 終値 | 1年の高値から | 200日平均から | 1年の騰落 | 5年の幅の中の位置 | PER（実績） | PER（予想） | PBR | 配当利回り |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r, d in out:
        if d is None:
            print(f"| {r['code']} | {r['name']} | {r['P']} | 株価が足りない | | | | | | | | |")
            continue
        dy = d.get("dividendYield")
        print(f"| {r['code']} | {r['name']} | {r['P']} | {d['now']:,.0f} | {lab.pct(d['dd'], 0)} | {lab.pct(d['gap'], 0)} | {lab.pct(d['y1'], 0)} | "
              f"{f(d['pos5'] * 100, 0, '%')} | {f(d.get('trailingPE'))} | {f(d.get('forwardPE'))} | {f(d.get('priceToBook'), 2)} | {f(dy, 2, '%') if dy is not None else '取れず'} |")
    print("\n5年の幅の中の位置：直近5年の最安値を0%、最高値を100%としたときの、いまの終値の位置。")


if __name__ == "__main__":
    main()
