"""グロース250先物を乗り換えながら持つのと、同じ指数のETF（2516）を持つのを比べる（F-044）。判定はしない。

使い方：python research/edges/futures_roll.py 月間相場表の置き場（リポジトリの外） 提案015の dev レポート
乗り換え：2・5・8・11月末に、次の期限へ。乗り換えのたびに、決めたポイントだけ不利になると置く。担保に付く利息は入れない。
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from futures_gap import load


def roll(px, far, slip):
    v, held, base, path = 1.0, None, None, []
    for ym in px.index:
        cons = [c for c in px.columns if c > ym and not np.isnan(px.loc[ym, c])]
        if held:
            v *= px.loc[ym, held] / base
        turn = ym[-2:] in ("02", "05", "08", "11")
        if held is None or turn:
            to = cons[min(int(far) + int(turn), len(cons) - 1)]
            if held and to != held:
                v *= 1 - slip / px.loc[ym, to]
            held = to
        base = px.loc[ym, held]
        path.append(v)
    return pd.Series(path, px.index)


def line(name, w):
    years = (len(w) - 1) / 12
    return f"| {name} | {(w.iloc[-1] / w.iloc[0] - 1) * 100:+.1f}% | {((w.iloc[-1] / w.iloc[0]) ** (1 / years) - 1) * 100:+.2f}% | {(w / w.cummax() - 1).min() * 100:.1f}% |"


d = load(Path(sys.argv[1]))
px = d[d["prod"].str.contains("グロース")].pivot_table(index="ym", columns="con", values="close")
r = [float(x) / 100 for x in re.findall(r"202\d-\d\d ([+-][\d.]+)%", Path(sys.argv[2]).read_text(encoding="utf-8"))]
assert len(r) == len(px) - 1
print("| 持ち方 | 合計 | 1年あたり | 最大下落（月末） |\n|---|---|---|---|")
for far, name in ((False, "近い期限"), (True, "先の期限")):
    for slip in (1, 5, 10):
        print(line(f"先物・{name}（乗り換えで {slip}pt 不利）", roll(px, far, slip)))
print(line("ETF（2516）", pd.Series(np.cumprod([1.0] + [1 + x for x in r]))))
