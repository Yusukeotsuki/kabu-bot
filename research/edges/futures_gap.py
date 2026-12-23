"""指数先物の、期限違いの値段の差を全商品で比べる（F-043）。

使い方：python research/edges/futures_gap.py 置き場のフォルダ
取引所が公開している月間相場表（直近3年ぶん）を、無ければ取りに行く。1ファイルごとに1秒待つ。
表そのものはリポジトリに入れない（取引所の決まりで再配信できない）。置き場はリポジトリの外を指定する。

問い1（結果を見る前に決めた）：差は、期限に近づくと決まった向きに動くか。
問い2（問い1の結果を見たあとに立てた）：差は、理論上の差からどれだけずれているか。
"""
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

BASE = "https://www.jpx.co.jp/automation/markets/statistics-derivatives/monthly_quotations/files"
MONTHS = [f"{y}{m:02d}" for y in (2024, 2025, 2026) for m in range(1, 13)][:35]  # 2024-01〜2026-11


def num(x):
    return float(str(x).replace(",", "")) if x is not None and re.match(r"^-?[\d,]+(\.\d+)?$", str(x)) else np.nan


def tval(v):
    v = np.asarray(v, float)
    return v.mean() / (v.std(ddof=1) / len(v) ** 0.5)


def load(folder: Path) -> pd.DataFrame:
    rows = []
    for m in MONTHS:
        f = folder / f"SIF_M_{m}.xlsx"
        if not f.exists():
            time.sleep(1)
            f.write_bytes(urllib.request.urlopen(f"{BASE}/{m[:4]}/{f.name}", timeout=60).read())
        for s in openpyxl.load_workbook(f, read_only=True, data_only=True):
            for r in s.iter_rows(values_only=True):
                if not all(isinstance(r[i], str) and re.match(r"\d{4}/\d\d$", r[i]) for i in (0, 4)) or r[3]:
                    continue
                rows.append(dict(ym=r[0], prod=r[1], con=r[4], end=pd.Timestamp(r[6]) if r[6] else None,
                                 day=num(r[17]), close=num(r[18]), settle=num(r[19]), vol=num(r[20])))
    return pd.DataFrame(rows)


def spreads(d: pd.DataFrame) -> pd.DataFrame:
    d["ok"] = d.day == d.ym.map(d.groupby("ym").day.max())  # 月の最後の営業日に約定しているものだけ
    out = []
    for (p, ym), g in d.groupby(["prod", "ym"]):
        end = pd.Timestamp(ym.replace("/", "-") + "-01") + pd.offsets.MonthEnd(0)
        g = g[(g.end > end) & g.con.str[-2:].isin(["03", "06", "09", "12"])].sort_values("con")
        if len(g) < 2:
            continue
        a, b = g.iloc[0], g.iloc[1]
        gap = (a.close - b.close) / a.close * 100 if a.ok and b.ok else np.nan
        out.append(dict(prod=p, ym=ym, near=a.con, left=(a.end - end).days, gap=gap,
                        dev=gap - (a.settle - b.settle) / a.settle * 100, vol=b.vol))
    return pd.DataFrame(out)


def main():
    folder = Path(sys.argv[1]).resolve()
    if Path(__file__).resolve().parents[2] in (folder, *folder.parents):
        sys.exit("置き場は、リポジトリの外にしてください")
    folder.mkdir(parents=True, exist_ok=True)
    s = spreads(load(folder))
    q1, q2 = [], []
    for p, g in s.groupby("prod"):
        g = g.dropna(subset=["gap"]).sort_values("left", ascending=False)
        v = [h.gap.iloc[-1] - h.gap.iloc[0] for _, h in g.groupby("near")
             if len(h) >= 2 and h.left.iloc[0] >= 55 and h.left.iloc[-1] <= 20]
        if len(v) >= 5:
            q1.append((p, len(v), np.mean(v), tval(v)))
        w = g[g.left <= 20].groupby("near").tail(1).dev.dropna()
        if len(w) >= 5:
            q2.append((p, len(w), w.mean(), w.min(), w.max(), tval(w), g.vol.median()))
    print("問い1 期限までの変化（%）")
    print(pd.DataFrame(q1, columns=["商品", "回数", "平均", "t値"]).round(2).to_string(index=False))
    print("問い2 理論上の差からのずれ（%）")
    print(pd.DataFrame(q2, columns=["商品", "回数", "平均", "最小", "最大", "t値", "先の期限の月間取引高"])
          .sort_values("平均", key=abs, ascending=False).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
