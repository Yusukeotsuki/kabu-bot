"""権利日の前だけ高配当を持った場合の、損益と下落（説明のための集計。合否は dividend_runup_check.py で決めた）

書いた人：Claude、2026-12-22。条件は dividend_runup_check.py と同じ（40営業日前に買い、権利が付く最後の日の始値で売る）。
区間の外は現金（利息なし）。上位5分の1と、上位5銘柄（口座に近い形）。コスト往復0.40%。日経平均は配当なし。
100株単位と元手の制約は入れていない。何も選び直さない。

    tools/lab.sh research/verification/dividend_runup_money.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from kabu import factors, lab
from kabu.runner import load_config, settled_cutoff

_s = importlib.util.spec_from_file_location("chk", Path(__file__).with_name("dividend_runup_check.py"))
chk = importlib.util.module_from_spec(_s)
_s.loader.exec_module(chk)
base = chk.base


def dd(eq):
    return float((eq / eq.cummax() - 1).min())


def main():
    p = lab.load(load_config(), cutoff=settled_cutoff())
    codes = p.codes("original")
    o, c, div = p.opens[codes], p.closes[codes], p.dividends[codes]
    yld = factors.dividend_yield(p.raw_closes[codes], div, p.splits[codes], lag=base.LAG)
    days, trip = o.index, 2 * p.cost
    idx = {"日経平均": "^N225", "1306": "1306"}
    recs, paths = [], {"top20": [], "top5": [], "all": []}
    for e in chk.ex_dates(days):
        i = days.get_loc(e)
        b, s = i - base.BEFORE, i - 1
        df = pd.DataFrame({"s": yld.iloc[b - 1], "r": o.iloc[s] / o.iloc[b] - 1})[base.paid_last_year(div, e) > 0].dropna().sort_values("s", ascending=False, kind="stable") if b > 0 else []
        if len(df) < 30:
            continue
        sets = {"top20": df.index[:len(df) // 5], "top5": df.index[:5], "all": df.index}
        rec = {"e": e}
        for k, names in sets.items():
            rec[k] = float(df.loc[names, "r"].mean()) - trip
            path = (c[names].iloc[b:s].ffill() / o[names].iloc[b]).mean(axis=1) - trip
            path.loc[days[s]] = 1 + rec[k]
            paths[k].append(path)
        for k, t in idx.items():
            a, z = p.index_opens[t].iloc[b], p.index_opens[t].iloc[s]
            rec[k] = float(z / a - 1) if a == a and z == z else np.nan
        recs.append(rec)
    r = pd.DataFrame(recs).set_index("e")
    for name, x, y in (("2001〜2019年", "2001", "2019"), ("2020年以降", "2020", "2026"), ("1306 がある期間", "2015-06", "2026")):
        q = r.loc[x:y]
        print(f"\n## {name}（{len(q)}回）")
        print("| | 1回の平均 | 累積 | 最大下落（日々の終値） | 最悪の回 | プラスの回 |\n|---|---|---|---|---|---|")
        for k, lab_ in (("top20", "高配当の上位5分の1"), ("top5", "高配当の上位5銘柄"), ("all", "対象の全部"), ("日経平均", "日経平均（同じ区間だけ）"), ("1306", "1306（同じ区間だけ）")):
            v = q[k].dropna()
            if len(v) < len(q):
                print(f"| {lab_} | データが {len(v)} / {len(q)} 回しかないので出さない | | | | |"); continue
            if k in paths:
                eq, lvl = [], 1.0
                for path in [w for w in paths[k] if q.index[0] - pd.Timedelta(days=90) <= w.index[-1] <= q.index[-1]]:
                    eq.append(path * lvl); lvl *= path.iloc[-1]
                m = lab.pct(dd(pd.concat([pd.Series([1.0]), *eq], ignore_index=True)), 1)
            else:
                m = "–"
            print(f"| {lab_} | {lab.pct(v.mean())} | {lab.pct((1 + v).prod() - 1, 1)} | {m} | {lab.pct(v.min(), 1)} | {(v > 0).mean() * 100:.0f}% |")
        d5, d20 = q["top5"] - q["日経平均"], q["top20"] - q["日経平均"]
        print(f"- 日経平均との差（1回平均、t値）：上位5分の1 {lab.pct(d20.mean())}（{lab.num(lab.stats(d20)['t'])}）、上位5銘柄 {lab.pct(d5.mean())}（{lab.num(lab.stats(d5)['t'])}）")
        if q["1306"].notna().all():
            z = q["top20"] - q["1306"]; print(f"- 1306との差：上位5分の1 {lab.pct(z.mean())}（{lab.num(lab.stats(z)['t'])}）")
    full = p.index_closes["1306"].loc["2015-06":].dropna()
    print(f"\n参考：1306 をずっと持つ（2015-06〜）：{lab.pct(full.iloc[-1] / full.iloc[0] - 1, 1)}、最大下落 {lab.pct(dd(full), 1)}")
    for nm, k in (("2020年〜", "2020"),):
        f = full.loc[k:]; print(f"参考：1306 をずっと持つ（{nm}）：{lab.pct(f.iloc[-1] / f.iloc[0] - 1, 1)}、最大下落 {lab.pct(dd(f), 1)}")
    print(f"区間で市場にいる日数の割合：およそ {39 * 2 / 245 * 100:.0f}%")
    try:
        import requests
        for u in ("https://api.edinet-fsa.go.jp/api/v2/documents.json?date=2026-12-22&type=2",):
            x = requests.get(u, timeout=20)
            print(f"\nEDINET API（鍵なし）：HTTP {x.status_code} {x.text[:160]!r}")
    except Exception as exc:
        print(f"\nEDINET API：届かなかった（{type(exc).__name__}）")


if __name__ == "__main__":
    main()
