"""急落の戻りを、元手を回す形で動かした場合（提案012の最後の節。参考）。

    tools/lab.sh research/verification/rebound_money.py
"""
import importlib.util

import numpy as np
import pandas as pd

from kabu import lab
from kabu.runner import load_config, settled_cutoff

spec = importlib.util.spec_from_file_location("r12", "research/verification/rebound_2012.py")
r12 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r12)
u, rb = r12.u, r12.u.rb
SLOTS, COST = 5, 0.002


def run(C, O, Ic, Io, picks, start, idle):
    """毎日の資産。picks は、日 → [銘柄の番号（買いたい順）]。判定は終値、売買は翌日の始値。idle：現金か、市場平均のETFか。"""
    ic, io = (Ic, Io) if idle else (np.ones(len(C)), np.ones(len(C)))
    fee = COST if idle else 0.0
    units, held, eq, n, busy = (1 - fee) / io[start], {}, [], 0, 0
    sells, buys = [], []
    for t in range(start, len(C)):
        for j in sells:
            if np.isfinite(O[t, j]):
                units += held.pop(j)[0] * O[t, j] * (1 - COST) * (1 - fee) / io[t]
        total = units * io[t] + sum(h[0] * (O[t, j] if np.isfinite(O[t, j]) else h[4]) for j, h in held.items())
        for i, j in buys:
            if len(held) < SLOTS and j not in held and np.isfinite(O[t, j]):
                cash = min(total / SLOTS, units * io[t] * (1 - fee))
                units -= cash / (io[t] * (1 - fee))
                held[j] = [cash / (O[t, j] * (1 + COST)), i, C[i - rb.PRE, j], t, O[t, j]]
                n += 1
        for j, h in held.items():
            if np.isfinite(C[t, j]):
                h[4] = C[t, j]
        eq.append(units * ic[t] + sum(h[0] * h[4] for h in held.values()))
        busy += len(held)
        sells = [j for j, h in held.items() if h[4] >= h[2] or t - h[1] >= 60]
        buys = [(t, j) for j in picks.get(t, [])]
    return np.array(eq), n, busy / SLOTS / len(eq)


def line(name, eq, days, n=None, use=None):
    years = (days[-1] - days[0]).days / 365.25
    dd = (eq / np.maximum.accumulate(eq) - 1).min()
    return f"| {name} | {lab.pct(eq[-1] - 1, 0)} | {lab.pct(eq[-1] ** (1 / years) - 1, 1)} | {lab.pct(dd, 0)} | {'–' if n is None else n} | {'–' if use is None else f'{use * 100:.0f}%'} |"


def study(title, closes, opens, M, etf_c, etf_o, allowed=None):
    C, O, m = closes.to_numpy(float), opens.to_numpy(float), M.to_numpy(float)
    days = closes.index
    R = np.full_like(C, np.nan)
    R[1:] = C[1:] / C[:-1] - 1
    mr = np.r_[np.nan, m[1:] / m[:-1] - 1]
    start = days.searchsorted(pd.Timestamp("2012-01-04"))
    picks = {}
    for i, j, c in rb.events(C, O, m, -0.15):
        if c == "ext" and i >= start and (allowed is None or allowed(closes.columns[j], days[i])) and rb.entry_day(C, i, j, "A") is not None:
            picks.setdefault(i, []).append((-rb.share(R, mr, i, j), j))
    picks = {i: [j for _, j in sorted(v)] for i, v in picks.items()}
    ic, io = etf_c.reindex(days).ffill().to_numpy(float), etf_o.reindex(days).fillna(etf_c.reindex(days).ffill()).to_numpy(float)
    d = days[start:]
    L = [f"## {title}（{d[0].date()}〜{d[-1].date()}）", "", "| | 増えた割合 | 年率 | 最大の下落 | 買った回数 | お金を使っていた割合 |", "|---|---|---|---|---|---|"]
    a, n, use = run(C, O, ic, io, picks, start, False)
    b, n2, use2 = run(C, O, ic, io, picks, start, True)
    hold = ic[start:] / io[start] * (1 - COST)
    L += [line("①急落のときだけ買う、ふだんは現金", a, d, n, use), line("②急落のときだけ買う、ふだんは市場平均のETF", b, d, n2, use2), line("③市場平均のETFを持ち続ける", hold, d), ""]
    rng, many = np.random.default_rng(0), []
    for _ in range(200):
        shuffled = {i: list(rng.permutation(v)) for i, v in picks.items()}
        e, *_ = run(C, O, ic, io, shuffled, start, True)
        many.append((e[-1] ** (365.25 / (d[-1] - d[0]).days) - 1, (e / np.maximum.accumulate(e) - 1).min()))
    g, w = np.array(many).T
    base = hold[-1] ** (365.25 / (d[-1] - d[0]).days) - 1
    L += [f"②で、候補の中から選ぶ順番をでたらめに200通り変えた場合：年率の中央値 {lab.pct(np.median(g), 1)}（下から1割 {lab.pct(np.quantile(g, .1), 1)}、上から1割 {lab.pct(np.quantile(g, .9), 1)}）。③を上回ったのは {(g > base).mean() * 100:.0f}%。最大の下落の中央値 {lab.pct(np.median(w), 0)}。", ""]
    y = pd.DataFrame({"②": b, "③": hold}, index=d).groupby(d.year).last()
    r = y / y.shift(1).fillna(1) - 1
    L += ["年ごとの②と③：" + "、".join(f"{k}年 {lab.pct(v['②'], 0)} / {lab.pct(v['③'], 0)}" for k, v in r.iterrows()), "", f"候補が出た日：{len(picks)}日、のべ {sum(map(len, picks.values()))} 銘柄。", ""]
    return L


def main():
    import yfinance as yf
    panel = lab.load(load_config(), cutoff=settled_cutoff())
    codes = panel.codes("original")
    L = ["# 急落の戻り：元手を回した場合（提案012、参考）", "", f"Claude、{lab._today()}。**過去の動きであり、将来を保証しない。売買はしていない。** 税金と100株単位は入っていない。日本の市場平均は、1306 の2015年より前に切れ目があるので、同じ TOPIX に連動する 1305 を使う。", ""]
    L += study("日本の大型株（すでに見たもの）", panel.closes[codes], panel.opens[codes], panel.index_closes["^N225"].reindex(panel.closes.index), panel.index_closes["1305"], panel.index_opens["1305"])
    C, O, M = u.stocks()
    s = yf.download(["SPY"], start="1994-01-01", auto_adjust=True, progress=False, group_by="column")
    spy = {k: pd.Series(s[k].to_numpy(float).ravel(), index=pd.to_datetime(s.index).tz_localize(None)) for k in ("Open", "Close")}
    since = r12.members()
    L += study("米国の大型株（その時点で S&P500 の会社）", C, O, M, spy["Close"], spy["Open"], lambda n, d: since.get(n) is not None and since[n] == since[n] and since[n] <= d)
    L += ["## 限界", "", "- 急落のあとに消えた会社、S&P500 から外れた会社が入っていない。良く出る。", "- 2012年以降は上げ相場。", "- 候補が5つを超える日が多く、どの5つを選ぶかで結果が変わる。ここでは1通りだけ。"]
    path = f"research/verification/{lab._today()}-rebound-money.md"
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
