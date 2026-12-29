"""提案019の準備：データがあるかだけを数える（日付と件数だけ。値動きの結果は一切出さない）。

    tools/lab.sh research/verification/names_edges_check.py

2019-12-31 より後の行は、読み込んだ直後に捨てる。
"""
import tempfile
import tomllib

import numpy as np
import pandas as pd

from kabu import lab, research

END = pd.Timestamp("2019-12-31")


def main():
    panel = lab.load(tomllib.load(open("config.toml", "rb")), cutoff=END).dev()
    codes = panel.codes("original")
    O, C, S = panel.opens[codes], panel.closes[codes], panel.splits[codes]
    print(f"株価：{C.index[0].date()}〜{C.index[-1].date()}、もとからの銘柄 {len(codes)}")

    print("\n[42 分割] 記録の件数（もとからの銘柄、2019年まで）")
    raw = pd.read_csv("data_cache_lab/splits.csv", index_col=0, parse_dates=True)
    raw = raw[raw.index <= END].reindex(columns=codes).fillna(0)
    ev = [(d, c, raw.at[d, c]) for c in codes for d in raw.index[raw[c] != 0]]
    bins = lambda r: "併合(<1)" if r < 1 else "1〜1.5未満" if r < 1.5 else "1.5〜10未満" if r < 10 else "10以上"
    rows = []
    for d, c, r in ev:
        s = C[c].dropna()
        i = s.index.searchsorted(d)
        have = i > 0 and i < len(s) and s.index[i] == d
        near = None
        if have and r > 1:
            jump = abs(np.log(O.at[d, c] / s.iloc[i - 1]))
            near = bool(jump >= 0.5 * np.log(r))
        rows.append({"day": d, "code": c, "ratio": r, "bin": bins(r), "株価あり": have, "調整漏れの疑い": bool(near)})
    e = pd.DataFrame(rows)
    print(e.groupby("bin")[["株価あり", "調整漏れの疑い"]].agg(["size", "sum"]).to_string())
    u = e[e["株価あり"]]
    print(u.pivot_table(index=u.day.dt.year, columns="bin", values="code", aggfunc="count", fill_value=0).to_string())
    for lo in ("2000-01-01", "2006-01-04", "2012-01-01"):
        k = u[(u.day >= lo) & (u.bin == "1.5〜10未満")]
        print(f"1.5〜10未満：{lo}〜 {len(k)}件、{k.day.dt.to_period('M').nunique()}か月、{k.code.nunique()}銘柄")
    print("10以上と併合：" + "、".join(f"{r.code} {r.day.date()} {r.ratio:g}" for r in e[e.bin.isin(["10以上", "併合(<1)"])].itertuples()))

    print("\n[8 伊藤園] 2593 と 25935")
    with tempfile.TemporaryDirectory() as tmp:
        meta = research.fetch(["2593", "25935"], "2004-01-01", tmp)
        frames, _ = research.load(tmp)
    frames = {k: f[f.index <= END] for k, f in frames.items()}
    print("取得できなかったもの：", meta["missing"] or "なし")
    clean, issues = research.assets(frames, END)
    print("切れ目：", issues["trimmed"] or "なし")
    if {"2593", "25935"} <= set(clean):
        for c in ("2593", "25935"):
            s, v = clean[c].c, frames["Volume"][c].reindex(clean[c].index).fillna(0)
            to = (s * v).groupby(s.index.year).median() / 1e6
            same = (s.diff() == 0).groupby(s.index.year).mean()
            print(f"{c}：{s.index[0].date()}〜{s.index[-1].date()}、{len(s)}日、出来高0の日 {(v == 0).sum()}")
            print("  売買代金の中央値（百万円）：" + "、".join(f"{y} {x:.0f}" for y, x in to.items()))
            print("  終値が前日と同じ日の割合：" + "、".join(f"{y} {x:.0%}" for y, x in same.items()))
        g = np.log(clean["25935"].c / clean["2593"].c).dropna()
        g = (g - g.rolling(120, min_periods=90).median().shift(1)).dropna()
        for th in (0.02, 0.03, 0.05, 0.08):
            f = g.abs() >= th
            print(f"ふだんの差から {th:.0%} 以上：{f.sum()}日、{g[f].index.to_period('M').nunique()}か月（全 {len(g)}日）")


if __name__ == "__main__":
    main()
