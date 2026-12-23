"""提案018の点検。**2019年までの結果を見たあとに足した確認**（最初の判定は変えない。新しい条件は足していない）。

    tools/lab.sh research/verification/time_of_day_audit.py

最初の判定で合格したのは 50-2（その株だけ -5% 以下で始まった日に、始値で買い終値で売る）だけ。それを壊しにいく。
いちばんの疑い：Yahoo Finance の「始値」に、前日の終値がそのまま入っている日が多い（2008年は 44.6%）。
市場全体が大きく下げて始まった朝に、記録が古い銘柄は「夜は動かず、日中に下げた」ように見える。すると、
(1) 全銘柄の夜の中央値が0に近づき、正しく安く始まった銘柄が「その株だけ下げた」ことになる。
(2) 物差し（全銘柄の日中の平均）に、夜の下げが混じって低くなり、差がかさ上げされる。
2020年以降は読み込まない。
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("time_of_day", Path(__file__).with_name("time_of_day.py"))
td = importlib.util.module_from_spec(spec)
spec.loader.exec_module(td)
STALE_MONTH = 0.25          # 始値の4分の1以上が前日の終値と同じ月は、記録が壊れているとみなす


def stale(O, C):
    """始値が前日の終値とまったく同じ（調整の丸めの分だけ幅を持たせる）。"""
    return (O / C.shift(1) - 1).abs() < 1e-6


def broken_months(O, C):
    known = O.notna() & C.shift(1).notna()
    day = (stale(O, C) & known).sum(axis=1) / known.sum(axis=1).where(lambda n: n >= td.MIN_NAMES)
    m = day.groupby(day.index.to_period("M")).mean()
    return m[m >= STALE_MONTH]


def rule_50_2(O, C, V, shift=0, use=None):
    """50-2 をもう一度作る。use を渡すと、その銘柄×日だけで中央値と物差しを作る。shift は合図の日をずらす営業日の数。"""
    night, mid = td.ratio(O, C.shift(1)), td.ratio(C, O).where(V > 0)
    if use is not None:
        night, mid = night.where(use), mid.where(use)
    own = night.sub(night.median(axis=1).where(night.notna().sum(axis=1) >= td.MIN_NAMES), axis=0)
    flag = (own <= -0.05).astype(float).shift(shift).fillna(0) > 0
    return td.trades("50-2", flag, mid, td.average(mid))


def line(name, d):
    n, m, t = td.monthly(d)
    late = d[d.day >= td.RECENT]
    n2, m2, t2 = td.monthly(late)
    return [name, len(d), n, td.pct(td.monthly(d, "raw")[1]), td.pct(m), td.num(t), f"{td.pct(m2)}（{td.num(t2)}、{n2}か月、{len(late)}回）"]


def main():
    from kabu import lab

    panel, O, C, V, div = td.load()
    bad = broken_months(O, C)
    fine = lambda d: d[~d.day.dt.to_period("M").isin(bad.index)]
    rep = lab.Report("time-of-day-audit", "提案018の点検：50-2 は本物か（2019年まで）", panel,
                     "最初の判定で合格した 50-2（その株だけ -5% 以下で始まった日に買い、その日の終値で売る）は、記録の癖や特定の年のおかげではないか。",
                     ["**この点検は、最初の結果を見たあとに足した。** 最初の判定は変えない。条件（-5%、始値→終値、往復0.40%）も変えない。",
                      f"記録が壊れている月：始値が前日の終値と同じ銘柄が、1日平均で {STALE_MONTH:.0%} 以上の月。",
                      "2020年以降は読み込んでいない。"])
    H = ["見方", "回数", "月の数", "損益そのもの（費用込み）", "物差しとの差（費用込み）", "t値", "2012年〜2019年（t値）"]
    base, ok = rule_50_2(O, C, V), ~stale(O, C)
    good = rule_50_2(O, C, V, use=ok)
    rep.h("1. 古い始値")
    rep.p(f"記録が壊れている月は {len(bad)}：" + ("、".join(f"{k} {v:.0%}" for k, v in bad.items()) or "なし") + "。")
    rep.table(H, [line("最初の結果", base), line("始値が前日の終値と同じ銘柄を、中央値と物差しから除く", good),
                  line("記録が壊れている月を除く", fine(base)), line("両方", fine(good)),
                  line("（逆に）記録が壊れている月だけ", base[base.day.dt.to_period("M").isin(bad.index)])])
    rep.h("2. 年ごとと、いちばん良い年を除いた場合")
    for name, d in (("最初の結果", base), ("両方を除いたあと", fine(good))):
        y = {k: (len(g), td.monthly(g)[1]) for k, g in d.groupby(d.day.dt.year)}
        # 「良い年」は、月の平均の合計で決める
        x = d.groupby("day").ex.mean()
        m = x.groupby(x.index.to_period("M")).mean()
        best = m.groupby(m.index.year).sum().idxmax()
        rep.p(f"{name}（年、差、回数）：" + "、".join(f"{k} {td.pct(v)}（{n}）" for k, (n, v) in y.items()) + "。")
        rep.table(H, [line(f"{name}、{best}年を除く", d[d.day.dt.year != best])])
    rep.h("3. 合図の日をずらす（-0.40% に近ければ、合図の日だけの現象）")
    rep.table(H, [line(f"{k:+d}営業日", rule_50_2(O, C, V, shift=k, use=ok)) for k in (-20, -10, -5, 5, 10, 20)])
    rep.h("4. 記録の誤りと、大きな1回")
    g = fine(good)
    move = g.raw + td.ROUND
    back = pd.Series([C.at[d, c] / C[c].shift(1).at[d] - 1 for d, c in zip(g.day, g.code)], g.index)
    rep.p("ここからは、1の「両方」を除いたあとの取引で見る。始値の記録が誤って低いと、終値は前日の近くに戻り、見かけの利益になる。")
    rep.table(H, [line("終値が前日の終値の ±1% に戻った取引を除く（良い取引を多く除くので、厳しすぎる見方）", g[back.abs() > 0.01]),
                  line("日中の動きが 10% を超えた取引を除く", g[move.abs() <= 0.10]),
                  line("費用を2倍（往復0.80%）", g.assign(ex=g.ex - td.ROUND, raw=g.raw - td.ROUND))])
    rep.p(f"終値が前日の ±1% に戻った取引は {int((back.abs() <= 0.01).sum())} 回（{(back.abs() <= 0.01).mean():.0%}）、日中に10%を超えて動いた取引は {int((move.abs() > 0.10).sum())} 回。")
    rep.p(f"1回ごとの費用込みの差：平均 {td.pct(g.ex.mean())}、中央値 {td.pct(g.ex.median())}、プラスの割合 {(g.ex > 0).mean():.0%}。"
          f"2012年以降は、平均 {td.pct(g[g.day >= td.RECENT].ex.mean())}、中央値 {td.pct(g[g.day >= td.RECENT].ex.median())}、プラスの割合 {(g[g.day >= td.RECENT].ex > 0).mean():.0%}。")
    rep.h("5. ほかの11通りは、記録が壊れている月を除くと変わるか")
    adr, _, _, fx = td.load_abroad()
    d = td.everything(O, C, V, div, adr, fx)
    rep.p("不合格の判定が、壊れた記録のせいではないことを確かめる。判定は変えない。月の始めに買う 49-2・49-3 は、買った月で分けた。")
    rep.table(H, [line(f"{r} {n}", fine(d[d.rule == r])) for r, n in td.NAMES.items()])
    night, mid = td.average(td.ratio(O, C.shift(1))), td.average(td.ratio(C, O))
    keep = ~night.index.to_period("M").isin(bad.index)
    rep.p(f"記録が壊れている月を除いた、全銘柄の平均の1日あたりの値上がり（費用の前。成績ではない）：夜 {night[keep].mean() * 100:+.3f}%、日中 {mid[keep].mean() * 100:+.3f}%。")
    print(rep.save(out_dir="research/verification").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
