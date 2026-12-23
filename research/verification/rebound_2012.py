"""急落の戻り：2012年以降だけ（提案012の「2012年以降だけの検証」）。

    tools/lab.sh research/verification/rebound_2012.py
"""
import importlib.util
import io

import pandas as pd
import requests

from kabu import lab
from kabu.runner import load_config, settled_cutoff

spec = importlib.util.spec_from_file_location("unseen", "research/verification/rebound_unseen.py")
u = importlib.util.module_from_spec(spec)
spec.loader.exec_module(u)
START, END = "2012-01-01", "2026-12-31"


def members():
    """銘柄ごとの、S&P500 に入った日。書かれていない会社は、分からないので使わない。"""
    d = pd.read_csv(io.StringIO(requests.get(u.LIST, headers=u.UA, timeout=60).text))
    return dict(zip(d["Symbol"].str.replace(".", "-", regex=False), pd.to_datetime(d["Date added"], errors="coerce")))


def without_best_year(e, x):
    y = e["day"].dt.year
    best = pd.Series(x).groupby(y.to_numpy()).mean().idxmax()
    k = (y != best).to_numpy()
    return int(best), u.q(e[k], pd.Series(x)[k])


def main():
    panel = lab.load(load_config(), cutoff=settled_cutoff())
    codes = panel.codes("original")
    M = panel.index_closes["^N225"].reindex(panel.closes.index)
    jp = u.play(panel.closes[codes], panel.opens[codes], M, START, END)
    ind = u.play(*u.industries(), START, END)
    us = u.play(*u.stocks(), START, END)
    since = members()
    us["in"] = [since.get(n) is not None and since[n] == since[n] and since[n] <= d for n, d in zip(us["name"], us["day"])]
    sets = {"日本の大型株（すでに見たもの）": jp, "米国の49業種（消えた会社を含む）": ind, "米国の大型株（その時点で S&P500 の会社）": us[us["in"]].reset_index(drop=True), "参考：いまの S&P500 の全社": us}
    L = ["# 急落の戻り：2012年以降だけ（提案012）", "", f"Claude、{lab._today()}。決まりは、2012年以降だけの成績を見る前に提案012に書いた。**過去の動きであり、将来を保証しない。売買はしていない。**", "",
         "## 外の原因の急落（四半期ごとの平均。かっこ内はt値）", "",
         "| データ | 回数 | 四半期 | 損益そのもの | ふだん同じ日数持った平均 | A：その差 | B：同じ日に買った全体との差 | 反応の強さも引いた差 | 勝ち | 最悪 | 持った日数 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    A, B, Cc = {}, {}, {}
    for k, t in sets.items():
        e = t[t["cause"] == "ext"]
        A[k], B[k], Cc[k] = u.q(e, e["ret"] - e["usual"]), u.q(e, e["ex"]), u.welch(e, t[t["cause"] == "own"])
        L.append(f"| {k} | {len(e)} | {B[k]['n']} | {lab.pct(u.q(e, e['ret'])['mean'])} | {lab.pct(u.q(e, e['usual'])['mean'])} | {u.cell(A[k])} | {u.cell(B[k])} | {u.cell(u.q(e, e['adj']))} | {(e['ret'] > 0).mean() * 100:.0f}% | {lab.pct(e['ret'].min(), 0)} | {e['held'].mean():.0f}日 |")
    L += ["", "## 自社の原因の急落と比べる", "", "| データ | 自社の回数 | 損益そのもの | ふだんとの差 | 同じ日に買った全体との差 | C：外 − 自社（全体との差どうし） |", "|---|---|---|---|---|---|"]
    for k, t in sets.items():
        w = t[t["cause"] == "own"]
        L.append(f"| {k} | {len(w)} | {lab.pct(u.q(w, w['ret'])['mean'])} | {u.cell(u.q(w, w['ret'] - w['usual']))} | {u.cell(u.q(w, w['ex']))} | {lab.pct(Cc[k][0])}（{lab.num(Cc[k][1])}） |")
    L += ["", "## 年ごと（外の原因。1回あたりの損益。かっこ内は回数、同じ日に買った全体の損益）", ""]
    for k in list(sets)[:3]:
        e = sets[k][sets[k]["cause"] == "ext"]
        L.append(f"- {k}：" + "、".join(f"{y}年 {lab.pct(g['ret'].mean(), 1)}（{len(g)}、{lab.pct(g['base'].mean(), 1)}）" for y, g in e.groupby(e["day"].dt.year)))
    L += ["", "## いちばん良い年を除いた場合（外の原因）", "", "| データ | A：ふだんとの差 | B：全体との差 |", "|---|---|---|"]
    for k in list(sets)[:3]:
        e = sets[k][sets[k]["cause"] == "ext"].reset_index(drop=True)
        (ya, a), (yb, b) = without_best_year(e, (e["ret"] - e["usual"]).to_numpy()), without_best_year(e, e["ex"].to_numpy())
        L.append(f"| {k} | {u.cell(a)}（{ya}年を除く） | {u.cell(b)}（{yb}年を除く） |")
    main_, others = list(sets)[2], list(sets)[:2]
    L += ["", "## 判定（米国の大型株で t値2以上、かつ、ほかの2つも同じ向き）", ""]
    for name, d in (("A 戻るか（ふだんより良いか）", {k: (v["mean"], v["t"]) for k, v in A.items()}), ("B 選んだ銘柄が、全体より良いか", {k: (v["mean"], v["t"]) for k, v in B.items()}), ("C 外の原因の方が、自社の原因より良いか", Cc)):
        good = u.ok(*d[main_]) == "合格" and all(d[k][0] is not None and d[k][0] > 0 for k in others)
        L.append(f"- {name}：**{'合格' if good else '不合格'}**（" + "、".join(f"{k.split('（')[0]} {lab.pct(d[k][0])}・t値 {lab.num(d[k][1])}" for k in (main_, *others)) + "）")
    L += ["", "## 限界", "", "- 2012年以降の大きな急落は数回しかない。四半期の数は、独立した出来事の数より多く見えている。", "- 米国の大型株は、途中で S&P500 から外れた会社が入っていない。戻りは良く出る。", "- 2012年以降は、全体として上げ相場だった。下げが長く続く時代（2000〜2002年、2008年、1930年代）が入っていない。1926年からの検証では、合格しなかった。",
          "- 日本の2012年以降は、すでに一度見ている。新しい証拠になるのは米国の分だけ。"]
    path = f"research/verification/{lab._today()}-rebound-2012.md"
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
