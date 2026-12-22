"""高配当の上乗せは、配当の権利日の前に集中しているか

書いた人：Claude、2026-12-22（結果を見る前に決まりを固定）

## 問い
配当利回りの高い銘柄は、全銘柄の平均を上回っていた（F-014、F-016）。その上乗せは、3月末・9月末の権利日の前の
「権利を取りたい人の買い」から来ているのか。そうなら、年に2回だけ持つ形にできる。そうでなければ、この案は捨てる。

## 結果を見る前に決めたこと
- 対象：もとからの銘柄のうち、前の年の同じ月（3月か9月）に配当の権利落ちがあったもの。前の年の記録だけを使う。
- 権利落ちの日 E：暦から決める。月の最後の営業日の1営業日前（2019-07-15 までに来る月は、受け渡しが1日長いので2営業日前）。
- 順位：配当利回り（kabu/factors.py の dividend_yield。配当の記録は63営業日遅らせる。F-016）。上位5分の1を同額で持つ。
- 区間（どれも、買う日の前の営業日の終値で順位を付け、始値で買って始値で売る）：
  - 権利前：E の40営業日前に買い、E の1営業日前（権利が付く最後の日）の始値で売る。配当は受け取らない。
  - 権利後：E に買い、39営業日持つ。
  - 中間　：E の40営業日後に買い、39営業日持つ。
- 主に見る数字：権利前の「上位5分の1 − 対象の全部」。上位の側だけから、往復のコスト0.40%を引く。
- 合格（2019年までで決める）：次の2つの両方。
  1. 権利前の差（コスト込み）の平均がプラスで、t値2.0以上。
  2. 「権利前の差 − 権利後と中間の差の平均」（コスト前）がプラスで、t値2.0以上。
- 不合格なら採らない。長さを変えて選び直さない。
- 2020年以降：同じ決まりで1回だけ見る。合否には使わない。
- 参考（合否に使わない）：権利前の長さ20・60営業日、順位を「前の年の同じ月の配当 ÷ 株価」に変えた場合、対象の全部そのものの騰落。
- 分かっている弱点：区間は年に2回しかなく、2019年までで40回に届かない。小さい効果は見つけられない。

    tools/lab.sh research/verification/dividend_runup.py
"""

import numpy as np
import pandas as pd

from kabu import factors, lab
from kabu.runner import load_config, settled_cutoff

BEFORE, HOLD, LAG, TOP, MIN_NAMES = 40, 39, 63, 5, 30
T2_FROM = pd.Timestamp("2019-07-16")


def ex_dates(days: pd.DatetimeIndex) -> list:
    """3月・9月の権利落ちの日。暦だけで決まる。最後の月が途中で終わっている場合は出さない。"""
    out = []
    for (y, m), g in pd.Series(days, index=days).groupby([days.year, days.month]):
        if m not in (3, 9) or days[-1] <= pd.Timestamp(y, m, 1) + pd.offsets.MonthEnd(0) or len(g) < 10:
            continue
        out.append(g.iloc[-2] if g.iloc[-1] >= T2_FROM else g.iloc[-3])
    return out


def paid_last_year(dividends: pd.DataFrame, e: pd.Timestamp) -> pd.Series:
    """前の年の同じ月の、配当の合計（権利落ちの日で数える）。"""
    a = pd.Timestamp(e.year - 1, e.month, 1)
    return dividends[(dividends.index >= a) & (dividends.index <= a + pd.offsets.MonthEnd(0))].sum()


def block(opens, score, eligible, buy: int, sell: int):
    """buy の前の営業日の終値で順位を付け、buy の始値で買い、sell の始値で売る。(上位の平均, 全部の平均, 銘柄数)"""
    if buy < 1 or sell >= len(opens):
        return None
    ret = (opens.iloc[sell] / opens.iloc[buy] - 1).replace([np.inf, -np.inf], np.nan)
    df = pd.DataFrame({"s": score.iloc[buy - 1], "r": ret})[eligible].dropna().sort_values("s", ascending=False, kind="stable")
    if len(df) < MIN_NAMES:
        return None
    return float(df["r"].iloc[:len(df) // TOP].mean()), float(df["r"].mean()), len(df)


def rows(opens, prices, dividends, splits, before=BEFORE, by="yield"):
    days = opens.index
    yld = factors.dividend_yield(prices, dividends, splits, lag=LAG)
    out = []
    for e in ex_dates(days):
        i = days.get_loc(e)
        last = paid_last_year(dividends, e)
        ok = last > 0
        score = yld if by == "yield" else (last / prices).where(yld.notna())
        pre = block(opens, score, ok, i - before, i - 1)
        post = block(opens, score, ok, i, i + HOLD)
        mid = block(opens, score, ok, i + BEFORE, i + BEFORE + HOLD)
        if pre is None:
            continue
        both = post is not None and mid is not None
        out.append({"e": e, "n": pre[2], "pre": pre[0] - pre[1], "pre_all": pre[1],
                    "post": post[0] - post[1] if post else np.nan, "post_all": post[1] if post else np.nan,
                    "mid": mid[0] - mid[1] if mid else np.nan, "mid_all": mid[1] if mid else np.nan,
                    "gap": (pre[0] - pre[1]) - ((post[0] - post[1]) + (mid[0] - mid[1])) / 2 if both else np.nan})
    return pd.DataFrame(out).set_index("e")


def main():
    panel = lab.load(load_config(), cutoff=settled_cutoff())
    codes = panel.codes("original")
    args = (panel.opens[codes], panel.raw_closes[codes], panel.dividends[codes], panel.splits[codes])
    panel.touched.update({"dev", "holdout"})
    trip = 2 * panel.cost
    cut = pd.Timestamp(lab.HOLDOUT_FROM)
    main_rows = rows(*args)
    dev, hold = main_rows[main_rows.index < cut], main_rows[main_rows.index >= cut]

    rep = lab.Report("dividend-runup", "高配当の上乗せは、配当の権利日の前に集中しているか", panel,
                     question="配当利回りの高い銘柄の上乗せは、3月末・9月末の権利日の前の買いから来ているのか。年に2回だけ持つ形にできるか。",
                     rules=[x.strip()[2:] for x in __doc__.split("## 結果を見る前に決めたこと")[1].split("    tools/")[0].splitlines()
                            if x.strip().startswith("- ")])
    rep.h("暦から決めた権利落ちの日の確認")
    div = panel.dividends[codes]
    agree = []
    for e in main_rows.index:
        m = div[(div.index.year == e.year) & (div.index.month == e.month)]
        agree.append((m > 0).sum(axis=1).idxmax() == e)
    rep.p(f"配当の記録でいちばん多くの銘柄が権利落ちした日と、暦から決めた日が一致：{sum(agree)} / {len(agree)} 回。"
          f"対象の銘柄数は1回あたり {main_rows['n'].min():.0f}〜{main_rows['n'].max():.0f}。")
    for name, d in (("2019年まで（合否はこちら）", dev), ("2020年以降（1回だけ見る）", hold)):
        rep.h(f"{name}：上位5分の1 − 対象の全部")
        rep.table(["", "回数", "平均", "t値", "プラスの割合", "最悪の回"], [
            rep.stats_row("**権利前（コスト込み）**", lab.stats(d["pre"] - trip)),
            rep.stats_row("権利前（コスト前）", lab.stats(d["pre"])),
            rep.stats_row("権利後（コスト前）", lab.stats(d["post"])),
            rep.stats_row("中間（コスト前）", lab.stats(d["mid"])),
            rep.stats_row("**権利前 − ほかの2つの平均**", lab.stats(d["gap"])),
            rep.stats_row("参考：対象の全部そのもの、権利前", lab.stats(d["pre_all"])),
            rep.stats_row("参考：同、権利後", lab.stats(d["post_all"])),
            rep.stats_row("参考：同、中間", lab.stats(d["mid_all"]))])
    a, b = lab.stats(dev["pre"] - trip), lab.stats(dev["gap"])
    ok = [s["mean"] is not None and s["mean"] > 0 and (s["t"] or 0) >= 2.0 for s in (a, b)]
    rep.h("判定")
    rep.p(f"条件1（権利前の差、コスト込み）：{'満たした' if ok[0] else '満たさない'}。"
          f"条件2（権利前に集中しているか）：{'満たした' if ok[1] else '満たさない'}。→ **{'合格' if all(ok) else '不合格'}**")
    rep.h("参考：条件を変えた場合（合否に使わない。コスト込みの権利前の差）")
    table = []
    for label, kw in (("20営業日前から", {"before": 20}), ("60営業日前から", {"before": 60}),
                      ("40営業日前から、順位は前の年の同じ月の配当 ÷ 株価", {"by": "month"})):
        r = rows(*args, **kw)
        for p, d in (("2019年まで", r[r.index < cut]), ("2020年以降", r[r.index >= cut])):
            table.append(rep.stats_row(f"{label}（{p}）", lab.stats(d["pre"] - trip)))
    for m in (3, 9):
        for p, d in (("2019年まで", dev), ("2020年以降", hold)):
            table.append(rep.stats_row(f"40営業日前から、{m}月だけ（{p}）", lab.stats(d[d.index.month == m]["pre"] - trip)))
    rep.table(["", "回数", "平均", "t値", "プラスの割合", "最悪の回"], table)
    rep.h("1回ごと（コスト前の差）")
    rep.table(["権利落ちの日", "銘柄数", "権利前", "権利後", "中間"],
              [[e.date(), int(r["n"]), lab.pct(r["pre"]), lab.pct(r["post"]), lab.pct(r["mid"])] for e, r in main_rows.iterrows()])
    rep.limit("区間は年に2回だけ。隣り合う回は独立とみなしている。")
    rep.limit("「前の年に配当があった銘柄」は、その年に無配になった銘柄を含む。配当の記録の誤り（分割と同じ日）は、利回りを欠損にして外している（F-015）。")
    rep.limit("優待の価値は入っていない。優待の記録が手元にない。")
    print(rep.save(out_dir="research/verification").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
