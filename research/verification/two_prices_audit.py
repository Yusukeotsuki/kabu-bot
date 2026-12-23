"""提案015の点検。**2019年までの結果を見たあとに足した確認**（最初の判定は変えない）。

    tools/lab.sh research/verification/two_prices_audit.py
    tools/lab.sh research/verification/two_prices_audit.py -- confirm     5「翌朝まで」を2020年以降で1回だけ（提案015の追記）

疑い：5「翌朝まで」の合格は、物差し（前夜の米国の終値）が古いだけではないか。
朝までに米国の先物が下がっていれば、ETFは正しく安く始まり、物差しは翌日になって下がる。ETFが上がらなくても「得」に見える。
確かめ方：物差しの代わりに、同じETFの「ふだんの同じ持ち方」と比べる。物差しとETFのどちらが動いて差が縮んだかも分ける。
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("two_prices", Path(__file__).with_name("two_prices.py"))
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)


def split(O, C, V, US, FX, late=False):
    out, ok = [], tp.liquid(C, V).shift(1, fill_value=False)
    for c, ix in tp.ABROAD.items():
        if c not in C:
            continue
        days = C.index[C[c].notna() & O[c].notna()]
        o, cl, fair = O[c].reindex(days), C[c].reindex(days), tp.fair_open(days, US[ix], FX)
        dev = tp.gap(np.log(o / fair), 20)
        nxt, ref, eve = o.shift(-1) / o - 1, fair.shift(-1) / fair - 1, o.shift(-1) / cl - 1
        usual = lambda s: s.rolling(250, min_periods=60).mean().shift(2)      # 翌朝の値段を使うので、2日前までに分かった分
        for th in (0.005, 0.01):
            for side, flag in (("安い", dev <= -th), ("高い", dev >= th)):
                i = tp.pick(flag & ok[c].reindex(days), 1)
                out.append(pd.DataFrame({"rule": f"{side} {th:.1%}", "code": c, "day": days[i], "dev": dev.to_numpy()[i],
                                         "etf": (nxt - usual(nxt)).to_numpy()[i], "ref": (ref - usual(ref)).to_numpy()[i],
                                         "late": (eve - usual(eve)).to_numpy()[i]}))
    d = pd.concat(out, ignore_index=True).dropna()
    return d[d.day >= tp.HOLDOUT] if late else d[d.day < tp.HOLDOUT - pd.Timedelta(days=35)]


def confirm():
    O, C, V, US, fx, meta, _ = tp.load()
    d = split(O, C, V, US, fx, late=True)
    p, q = (lambda x: f"{x * 100:+.2f}%"), (lambda x: f"{x:.2f}")
    L = ["# 提案015の確認：海外株のETFが朝に安いとき（2020年以降、1回だけ）", "",
         f"Claude、{pd.Timestamp.now(tz='Asia/Tokyo').date()}。株価は {C.index[-1].date()} まで。月ごとの平均、かっこ内は t値。始値で買えたと仮定した甘い見積もり。", "",
         "| 朝の合図 | 回数 | 月の数 | ETFの動き − ふだん（費用前） | 費用込み | 物差しの動き | 終値で買い翌朝売る（費用前） | 判定 |", "|---|---|---|---|---|---|---|---|"]
    for n in ("安い 0.5%", "安い 1.0%"):
        g = d[d.rule == n]
        e, r, l, net = tp.monthly(g, "etf"), tp.monthly(g, "ref"), tp.monthly(g, "late"), tp.monthly(g.assign(x=g.etf - tp.ROUND), "x")
        ok = net[0] >= 20 and net[1] > 0 and net[2] >= 2
        L.append(f"| {n} | {len(g)} | {e[0]} | {p(e[1])}（{q(e[2])}） | {p(net[1])}（{q(net[2])}） | {p(r[1])}（{q(r[2])}） | {p(l[1])}（{q(l[2])}） | {'合格' if ok else '不合格'} |")
    L += ["", "| 朝の合図 | 年ごと（費用込みの平均、回数） | 銘柄ごと |", "|---|---|---|"]
    for n in ("安い 0.5%", "安い 1.0%"):
        g = d[d.rule == n]
        y = g.groupby(g.day.dt.year).etf.agg(["mean", "count"]); c = g.groupby("code").etf.agg(["mean", "count"])
        f = lambda t: "、".join(f"{k} {(v['mean'] - tp.ROUND) * 100:+.2f}%（{int(v['count'])}）" for k, v in t.iterrows())
        L.append(f"| {n} | {f(y)} | {f(c)} |")
    out = Path("research/verification") / f"{pd.Timestamp.now(tz='Asia/Tokyo').date()}-two-prices-confirm.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    O, C, V, US, fx, meta, _ = tp.load()
    d = split(O, C, V, US, fx)
    p, q = (lambda x: f"{x * 100:+.2f}%"), (lambda x: f"{x:.2f}")
    L = ["# 提案015の点検：朝のずれは、ETFが戻ったのか、物差しが追いついたのか", "",
         f"Claude、{pd.Timestamp.now(tz='Asia/Tokyo').date()}。2019年まで。**最初の結果を見たあとに足した確認。** 数字は月ごとの平均、かっこ内は t値。どれも「ふだんの動き」を引いた値。", "",
         "| 朝の合図 | 回数 | ずれ | ETFの動き（翌朝まで、費用前） | 物差しの動き | ETFの動き − 往復の費用0.40% | その日の終値で買い翌朝売る（費用前） |", "|---|---|---|---|---|---|---|"]
    for n, g in d.groupby("rule", sort=False):
        e, r, l = tp.monthly(g, "etf"), tp.monthly(g, "ref"), tp.monthly(g, "late")
        net = tp.monthly(g.assign(x=g.etf - tp.ROUND), "x")
        L.append(f"| {n} | {len(g)} | {p(tp.monthly(g, 'dev')[1])} | {p(e[1])}（{q(e[2])}） | {p(r[1])}（{q(r[2])}） | {p(net[1])}（{q(net[2])}） | {p(l[1])}（{q(l[2])}） |")
    # 4：値段の記録の誤りらしい取引を除いたら変わるか
    s = pd.concat(tp.same_index(O, C, V), ignore_index=True)
    s = s[s.day < tp.HOLDOUT - pd.Timedelta(days=35)]
    L += ["", "## 4（同じ指数のETF）：差が3%を超えた取引を除く", "",
          "同じ指数のETFが数日で3%以上ずれるのは、値段の記録の誤りか、まとまった売買のない値段と考えられる。", "",
          "| 条件 | 回数 | 除いた回数 | 除いたあとの費用込みの差（t値） |", "|---|---|---|---|"]
    for n, g in s.groupby("rule", sort=False):
        k = g[(g.ex + tp.ROUND).abs() <= 0.03]
        _, m, t = tp.monthly(k)
        L.append(f"| {n} | {len(g)} | {len(g) - len(k)} | {p(m)}（{q(t)}） |")
    out = Path("research/verification") / f"{pd.Timestamp.now(tz='Asia/Tokyo').date()}-two-prices-audit.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    confirm() if sys.argv[1:] == ["confirm"] else main()
