"""1306（比べる相手）の記録に、日経平均や別の TOPIX 連動ETF と食い違う日が無いかを調べる。戦略の成績は出さない。

    tools/lab.sh research/lab/check_1306.py
"""
import numpy as np
import pandas as pd
import yfinance as yf

NAMES = {"1306.T": "1306", "1305.T": "1305（同じ指数のETF）", "1308.T": "1308（同じ指数のETF）", "^N225": "日経平均"}
d = yf.download(list(NAMES), start="2008-06-01", auto_adjust=False, actions=True, progress=False, group_by="ticker")
adj = pd.DataFrame({t: d[t]["Adj Close"] for t in NAMES}).dropna(how="all")
raw = pd.DataFrame({t: d[t]["Close"] for t in NAMES}).reindex(adj.index)
r = adj.ffill().pct_change()
print("記録の期間", adj.index[0].date(), adj.index[-1].date(), {NAMES[t]: int(adj[t].notna().sum()) for t in NAMES})
mid = r[["1305.T", "1308.T", "^N225"]].median(axis=1)
bad = r[(r["1306.T"] - mid).abs() > .03]
print("\n1306 が、ほか3つの中央の動きと3ポイントより離れた日：", len(bad))
for t in bad.index:
    s = d["1306.T"].loc[t]
    print(t.date(), "1306 %+.1f%%" % (r.loc[t, "1306.T"] * 100), "ほか %+.1f%%" % (mid[t] * 100), "終値", s["Close"], "調整後", round(s["Adj Close"], 2), "配当", s["Dividends"], "分割", s["Stock Splits"])
    i = adj.index.get_loc(t)
    print("   前後の終値", raw["1306.T"].iloc[i - 3:i + 3].round(2).tolist(), "調整後", adj["1306.T"].iloc[i - 3:i + 3].round(2).tolist())
y = adj.ffill().groupby(adj.index.year).last().pct_change().dropna(how="all") * 100
print("\n年ごと（配当込み。日経平均は配当なし）")
print(y.rename(columns=NAMES).round(1).to_string())
