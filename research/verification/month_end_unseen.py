"""下げた月の月末に買う（19-1）を、まだ見ていないデータで1回だけ確かめる。決まりは research/proposals/021-month-end-unseen.md。

    tools/lab.sh research/verification/month_end_unseen.py
"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

MAIN, OTHERS, FALL, NEAR = "^N225", ["^GSPC", "^FTSE", "^GDAXI", "^HSI"], 0.03, 250
NAMES = {"^N225": "日経平均", "^GSPC": "S&P500（米国）", "^FTSE": "FTSE100（英国）", "^GDAXI": "DAX（ドイツ）", "^HSI": "ハンセン（香港）"}


def events(c: pd.Series):
    """月ごとに (月, 前の月末から最後から5番目までの騰落, 買う日の番号, 日数)。月の途中で終わる最後の月は使わない。"""
    key = c.index.to_period("M")
    last = np.where(key[:-1] != key[1:])[0]
    out = []
    for a, b in zip(last[:-1], last[1:]):
        if b - a >= 10 and key[b] == key[a] + 1:
            out.append((key[b], c.iloc[b - 4] / c.iloc[a] - 1, b - 3, b - 4 - a))
    return out


def study(c: pd.Series) -> pd.DataFrame:
    p = c.to_numpy(float)
    move = np.full(len(p), np.nan)
    move[:-3] = p[3:] / p[:-3] - 1                      # その日の終値で買い、3営業日後の終値で売る
    ev = events(c)
    busy = np.zeros(len(p), bool)
    for _, r, i, _ in ev:
        if abs(r) >= FALL:
            busy[max(i - 3, 0):i + 4] = True            # 取引と少しでも重なる日
    month_end = np.zeros(len(p), bool)
    for _, _, i, _ in ev:
        month_end[max(i - 3, 0):i + 4] = True
    rows = []
    for m, r, i, n in ev:
        if abs(r) < FALL:
            continue
        near = np.arange(max(i - NEAR, 0), min(i + NEAR + 1, len(p)))
        use = near[~busy[near] & np.isfinite(move[near])]
        # 月末でない時期に、同じ日数で3%以上下げた次の日に買った場合
        fell = near[(near - 1 - n >= 0) & ~month_end[near] & np.isfinite(move[near])]
        fell = fell[p[fell - 1] / p[fell - 1 - n] - 1 <= -FALL]
        rows.append(dict(month=m, fall=r, move=move[i], ex=move[i] - move[use].mean(),
                         strict=move[i] - move[fell].mean() if len(fell) >= 5 else np.nan))
    return pd.DataFrame(rows)


def tstat(x):
    x = pd.Series(x).dropna()
    return len(x), x.mean() if len(x) else np.nan, x.mean() / x.std(ddof=1) * len(x) ** 0.5 if len(x) >= 3 else np.nan


def main():
    from kabu import research
    with tempfile.TemporaryDirectory() as tmp:
        meta = research.fetch([MAIN, *OTHERS], "1950-01-01", tmp)
        close = research.load(tmp)[0]["Close"]
    close = close[close.index < "2020-01-01"]
    got = {t: study(s) for t, s in
           ((t, close[t].where(close[t] > 0).dropna()) for t in [MAIN, *OTHERS] if t in close)
           if len(s) > 1000}
    span = {t: (close[t].dropna().index[0].date(), close[t].dropna().index[-1].date()) for t in got}
    got[MAIN] = got[MAIN][got[MAIN].month < pd.Period("2000-01", "M")]
    f = lambda v, cost=0.0: "{:+.2f}%（{:.2f}、{}回）".format((tstat(v)[1] - cost) * 100, tstat(v - cost)[2], tstat(v)[0])
    L = ["# 下げた月の月末に買う：まだ見ていないデータでの確認（提案021、1回だけ）", "",
         f"Claude、{pd.Timestamp.now(tz='Asia/Tokyo').date()}。指数の終値は Yahoo Finance（{meta['fetched_on']} 取得）。2020年以降は使っていない。"
         "過去の動きであり、将来を保証しない。売買はしていない。かっこ内は t値と回数。配当は入っていない。", "",
         "| 指数 | 期間 | 費用0.10%込みの差（判定） | 費用0.40%込み | 10%以上下げた月を除く（0.10%込み） | 月末以外で同じくらい下げたあととの差（費用前） | 上げた月の月末（費用前） |", "|---|---|---|---|---|---|---|"]
    down = {}
    for t, d in got.items():
        x, up = d[d.fall <= -FALL], d[d.fall >= FALL]
        down[t] = x
        a, b = span[t]
        L.append(f"| {NAMES[t]} | {a}〜{'1999-12' if t == MAIN else b} | {f(x.ex, .001)} | {f(x.ex, .004)} | {f(x[x.fall > -.10].ex, .001)} | {f(x.strict)} | {f(up.ex)} |")
    n, m, t = tstat(down[MAIN].ex - .001)
    ok1 = n >= 20 and m > 0 and t >= 2
    pool = pd.concat([down[k].assign(k=k) for k in OTHERS if k in down]).groupby("month").ex.mean() - .001
    pos = sum(tstat(down[k].ex - .001)[1] > 0 for k in OTHERS if k in down)
    n2, m2, t2 = tstat(pool)
    ok2 = pos >= 3 and t2 >= 2
    L += ["", f"- 主（1999年までの日経平均）：{m * 100:+.2f}%、t値 {t:.2f}、{n}回 → **{'支持' if ok1 else '支持しない'}**",
          f"- 副（ほかの国）：4つのうち {pos} つで正。同じ月をまとめると {m2 * 100:+.2f}%、t値 {t2:.2f}、{n2}か月 → **{'支持' if ok2 else '支持しない'}**", "",
          "## 10年ごと（費用0.10%込みの差の平均、回数）", "", "| 指数 | 内訳 |", "|---|---|"]
    for k, x in down.items():
        g = (x.ex - .001).groupby(x.month.dt.year // 10 * 10).agg(["mean", "count"])
        L.append(f"| {NAMES[k]} | " + "、".join(f"{y}年代 {r['mean'] * 100:+.2f}%（{int(r['count'])}）" for y, r in g.iterrows()) + " |")
    out = Path("research/verification") / f"{pd.Timestamp.now(tz='Asia/Tokyo').date()}-month-end-unseen.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
