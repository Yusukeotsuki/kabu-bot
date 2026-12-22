"""dividend_runup.py の点検：権利落ちの日のずれを調べて直し、疑って確かめる

書いた人：Claude、2026-12-22（最初の結果を見たあとに足した。点検の項目は、直した結果を見る前に決めた）

- 最初の版は、暦から決めた権利落ちの日が、配当の記録と 34 / 52 回しか合わなかった。1日遅い回があると、
  売る日がもう権利落ちのあとで、調整済みの株価では配当を受け取ったことになる（高配当の側に有利な誤り）。
- 直し方：2009-11-15 までに来る月は、月の最後の営業日の3営業日前。ほかは最初の版と同じ。記録の最多日と合うかで確かめる。
- 合格の条件は変えない（権利前のコスト込みの差、権利前への集中、どちらも2019年までで t値2.0以上）。
- 点検：コスト2倍／買う日を1日遅らせる／売る日を1日早める／良い2回を除く／年代ごと／上位5銘柄だけ／
  権利落ちの日からの距離ごとの差（権利前だけが高いか）／その月に権利落ちしない銘柄での同じ比較（にせの区間）。

    tools/lab.sh research/verification/dividend_runup_check.py
"""

import numpy as np
import pandas as pd

import importlib.util
from pathlib import Path

from kabu import factors, lab
from kabu.runner import load_config, settled_cutoff

_s = importlib.util.spec_from_file_location("dividend_runup", Path(__file__).with_name("dividend_runup.py"))
base = importlib.util.module_from_spec(_s)
_s.loader.exec_module(base)
OLD_RULE = pd.Timestamp("2009-11-16")


def ex_dates(days):
    out = []
    for (y, m), g in pd.Series(days, index=days).groupby([days.year, days.month]):
        if m not in (3, 9) or days[-1] <= pd.Timestamp(y, m, 1) + pd.offsets.MonthEnd(0) or len(g) < 10:
            continue
        k = 2 if g.iloc[-1] >= base.T2_FROM else 3 if g.iloc[-1] >= OLD_RULE else 4
        out.append(g.iloc[-k])
    return out


def mode_day(div, e):
    m = div[(div.index.year == e.year) & (div.index.month == e.month)]
    return (m > 0).sum(axis=1).idxmax()


def pre(opens, yld, dividends, late=0, early=0, top=None, invert=False, min_names=30):
    days, out = opens.index, {}
    for e in ex_dates(days):
        i = days.get_loc(e)
        ok = base.paid_last_year(dividends, e) > 0
        ok = ~ok if invert else ok
        b, s = i - base.BEFORE, i - 1 - early
        if b < 1 or s >= len(days):
            continue
        ret = opens.iloc[s] / opens.iloc[b + late] - 1
        df = pd.DataFrame({"s": yld.iloc[b - 1], "r": ret})[ok].dropna().sort_values("s", ascending=False, kind="stable")
        if len(df) < min_names:
            continue
        k = top or max(1, len(df) // base.TOP)
        out[e] = df["r"].iloc[:k].mean() - df["r"].mean()
    return pd.Series(out)


def main():
    panel = lab.load(load_config(), cutoff=settled_cutoff())
    codes = panel.codes("original")
    opens, prices, div, spl = panel.opens[codes], panel.raw_closes[codes], panel.dividends[codes], panel.splits[codes]
    panel.touched.update({"dev", "holdout"})
    yld, trip, cut = factors.dividend_yield(prices, div, spl, lag=base.LAG), 2 * panel.cost, pd.Timestamp(lab.HOLDOUT_FROM)
    rep = lab.Report("dividend-runup-check", "高配当の上乗せと権利日：誤りを直した結果と点検", panel,
                     question="最初の版の合格は、権利落ちの日のずれ（配当を利益に数えた誤り）のせいではないか。直しても残るか。",
                     rules=[x.strip()[2:] for x in __doc__.split("）\n\n")[1].split("    tools/")[0].splitlines() if x.strip().startswith("- ")])
    old, new = base.ex_dates(opens.index), ex_dates(opens.index)
    real = [mode_day(div, e) for e in new]
    rep.h("権利落ちの日")
    rep.p(f"記録でいちばん多くの銘柄が権利落ちした日との一致：最初の版 {sum(a == b for a, b in zip(old, real))} / {len(old)}、"
          f"直した版 {sum(a == b for a, b in zip(new, real))} / {len(new)}。最初の版が1日遅かった回：{sum(a > b for a, b in zip(old, real))}。"
          f"合わない回（直した版）：{[(str(a.date()), str(b.date())) for a, b in zip(new, real) if a != b]}")
    base.ex_dates = ex_dates
    r = base.rows(opens, prices, div, spl)
    split = lambda s: (("2019年まで", s[s.index < cut]), ("2020年以降", s[s.index >= cut]))
    rep.h("直した結果（上位5分の1 − 対象の全部）")
    t = []
    for name, s in (("**権利前（コスト込み）**", r["pre"] - trip), ("権利前（コスト前）", r["pre"]), ("権利後（コスト前）", r["post"]),
                    ("中間（コスト前）", r["mid"]), ("**権利前 − ほかの2つの平均**", r["gap"])):
        t += [rep.stats_row(f"{name}、{p}", lab.stats(d)) for p, d in split(s)]
    head = ["", "回数", "平均", "t値", "プラスの割合", "最悪の回"]
    rep.table(head, t)
    a, b = lab.stats((r["pre"] - trip)[r.index < cut]), lab.stats(r["gap"][r.index < cut])
    ok = [s["mean"] > 0 and s["t"] >= 2.0 for s in (a, b)]
    rep.p(f"もとの合格の条件に当てると：条件1 {'満たした' if ok[0] else '満たさない'}、条件2 {'満たした' if ok[1] else '満たさない'} → **{'合格' if all(ok) else '不合格'}**")
    rep.h("疑って確かめた結果（コスト込みの権利前の差）")
    p0, t = r["pre"], []
    dev0 = p0[p0.index < cut]
    series = [("コスト2倍", p0 - 2 * trip), ("買う日を1日遅らせる", pre(opens, yld, div, late=1) - trip),
              ("売る日を1日早める", pre(opens, yld, div, early=1) - trip), ("上位5銘柄だけ", pre(opens, yld, div, top=5) - trip)]
    for name, s in series:
        t += [rep.stats_row(f"{name}、{p}", lab.stats(d)) for p, d in split(s)]
    t.append(rep.stats_row("良い2回を除く、2019年まで", lab.stats(dev0.drop(dev0.nlargest(2).index) - trip)))
    for name, x, y in (("2001〜2009年", "2001", "2009"), ("2010〜2019年", "2010", "2019")):
        t.append(rep.stats_row(name, lab.stats(p0.loc[x:y] - trip)))
    fake = pre(opens, yld, div, invert=True, min_names=10)
    t += [rep.stats_row(f"にせの区間：その月に権利落ちしない銘柄の中で、{p}（コスト前）", lab.stats(d)) for p, d in split(fake)]
    rep.table(head, t)
    rep.h("権利落ちの日からの距離ごとの差（10営業日ずつ、コスト前。順位は区間の始まりの前の日）")
    days, t = opens.index, []
    for lo in range(-80, 80, 10):
        vals = {}
        for e in new:
            i = days.get_loc(e)
            z = base.block(opens, yld, base.paid_last_year(div, e) > 0, i + lo - 1, i + lo + 9)
            if z:
                vals[e] = z[0] - z[1]
        s = pd.Series(vals)
        cells = [lab.stats(d) for _, d in split(s)]
        t.append([f"{lo - 1:+d} 〜 {lo + 9:+d}" + ("（権利落ちをはさむ）" if lo - 1 < 0 <= lo + 9 else "")]
                 + [v for c in cells for v in (c["n"], lab.pct(c["mean"]), lab.num(c["t"]))])
    rep.table(["始値から始値（E = 0）", "回数（〜2019）", "平均", "t値", "回数（2020〜）", "平均", "t値"], t)
    rep.limit("点検の項目は最初の結果を見たあとに決めた。合否は、もとの条件でだけ読む。")
    print(rep.save(out_dir="research/verification").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
