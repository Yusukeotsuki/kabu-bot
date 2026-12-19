"""円相場と日経平均の連動を、年ごとに数字にする（説明のための集計。検証ではない。何も残さない）

Claude、2026-12-19。持ち主の問い：「円安・円高と日経平均には相関があるか」。
ドル円は Yahoo Finance の JPY=X（1ドル何円。上がると円安）。週ごとの騰落（金曜の終値どうし）で相関を出す。

    tools/lab.sh research/lab/yen_nikkei.py
"""

import numpy as np
import pandas as pd

from kabu import lab
from kabu.runner import load_config, settled_cutoff


def main():
    panel = lab.load(load_config(), cutoff=settled_cutoff())
    nk = panel.index_closes["^N225"].dropna()
    try:
        import yfinance as yf                      # 為替は東証の銘柄ではないので、そのままの名前で取る（research.fetch は .T を付けるため）
        df = yf.download("JPY=X", start="2000-01-01", auto_adjust=True, progress=False)
        fx = df["Close"].squeeze().dropna()
        fx.index = pd.to_datetime(fx.index).tz_localize(None)
        fx = fx[(fx > 50) & (fx < 300)]
    except Exception as exc:
        print(f"ドル円を取得できなかった（{type(exc).__name__}）。止める。")
        return
    print(f"ドル円：{fx.index[0].date()}〜{fx.index[-1].date()}、{len(fx)}日。日経平均：〜{nk.index[-1].date()}")
    w = pd.DataFrame({"nk": nk.resample("W-FRI").last(), "fx": fx.resample("W-FRI").last()}).dropna()
    r = np.log(w).diff().dropna()
    r["nk_usd"] = r["nk"] - r["fx"]
    print("\n## 年ごと：週ごとの騰落の相関（＋なら、円安の週に日経平均が上がりやすい）")
    print("| 年 | 相関 | 1%の円安あたりの日経平均（回帰の傾き） | 年のドル円 | 年の日経平均 | ドルで見た日経平均 |")
    print("|---|---|---|---|---|---|")
    for y, g in r.groupby(r.index.year):
        if len(g) < 30:
            continue
        c = g["nk"].corr(g["fx"])
        b = np.cov(g["nk"], g["fx"])[0, 1] / g["fx"].var()
        print(f"| {y} | {c:+.2f} | {b:+.2f}% | {lab.pct(np.expm1(g['fx'].sum()), 0)} | {lab.pct(np.expm1(g['nk'].sum()), 0)} | {lab.pct(np.expm1(g['nk_usd'].sum()), 0)} |")
    print("\n## 時期ごと")
    for name, a, b in [("2000〜2007", "2000", "2007"), ("2008〜2012", "2008", "2012"), ("2013〜2019", "2013", "2019"),
                       ("2020〜2022", "2020", "2022"), ("2023〜2024", "2023", "2024"), ("2025〜2026", "2025", "2026")]:
        g = r.loc[a:b]
        c = g["nk"].corr(g["fx"])
        print(f"- {name}：相関 {c:+.2f}（{len(g)}週）。ドル円 {lab.pct(np.expm1(g['fx'].sum()), 0)}、日経平均 {lab.pct(np.expm1(g['nk'].sum()), 0)}、ドルで見た日経平均 {lab.pct(np.expm1(g['nk_usd'].sum()), 0)}")
    print("\n## 直近26週ごとの相関（2025年〜）")
    roll = r["nk"].rolling(26).corr(r["fx"]).loc["2025":]
    print("  ".join(f"{d.date()}: {v:+.2f}" for d, v in roll.iloc[::4].items()))
    big = r[r["nk"].abs() > 0.05]
    print(f"\n## 日経平均が1週で5%以上動いた週（{len(big)}週）のうち、同じ週に円安だった割合")
    for side, g in (("上げた週", big[big["nk"] > 0]), ("下げた週", big[big["nk"] < 0])):
        print(f"- {side}：{len(g)}週、円安だった週 {(g['fx'] > 0).mean() * 100:.0f}%")
    late = big.loc["2022":]
    for side, g in (("上げた週（2022年〜）", late[late["nk"] > 0]), ("下げた週（2022年〜）", late[late["nk"] < 0])):
        if len(g):
            print(f"- {side}：{len(g)}週、円安だった週 {(g['fx'] > 0).mean() * 100:.0f}%")


if __name__ == "__main__":
    main()
