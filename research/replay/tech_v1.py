"""目隠しの再現 tech-v1 の決まりと、材料づくり（build.py と score.py が共通で使う）

Claude、2026-12-19。決まりの全文は `research/replay/tech-v1/README.md`。ここの数字は、結果を見る前に固定した。
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from kabu import lab
from research.replay import screen

NAME = "tech-v1"
SEED = "kabu-replay-tech-v1-2026-12-19"
START = "2026-07-01"          # Claude の知識（2026年6月まで）より後の期間
HOLDS = (20, 5)               # 主に見るのは20営業日。5営業日は参考
BATCH = 6                     # 材料のファイル1つに入れる日数
MIN_UNIVERSE = 60             # その日の「全銘柄の平均」を出すのに要る銘柄の数
OUT = Path("research/replay") / NAME
PASS_MEAN, PASS_T = 0.005, 2.0   # 材料にしてよい条件：上位半分 − 候補の全部（20営業日）が、週を単位に、平均 +0.5ポイント以上・t値2以上


def prepare(panel: lab.Panel) -> dict:
    """対象の日、候補、目隠しの対応表、材料、その後の騰落（採点用）を作る。

    材料（packets）は、その日までの値だけで作る。その後の騰落（forward）は、採点のときだけ使う。
    """
    codes = panel.codes("original")                       # あとから足した銘柄は、あと知恵になるので除く
    closes, volumes, opens = panel.closes[codes], panel.volumes[codes], panel.opens[codes]
    forward = {h: lab.forward(opens, hold=h, cost=panel.cost) for h in HOLDS}
    short = forward[min(HOLDS)]
    days = [d for d in closes.index[closes.index >= pd.Timestamp(START)] if short.loc[d].notna().sum() >= MIN_UNIVERSE]
    days = pd.DatetimeIndex(days)
    hits = screen.fired(closes, volumes, days)
    keys = screen.day_keys(days, SEED)
    mapping, packets = {}, {}
    for d in days:
        chosen = screen.pick(hits[d].keys(), SEED, d)
        mkt = screen.market(closes, d, len(hits[d]))
        upto = closes.loc[:d]
        cands = {f"c{i + 1}": screen.features(screen.series(upto, code), volumes[code].loc[:d], mkt, hits[d][code])
                 for i, code in enumerate(chosen)}
        mapping[keys[d]] = {"date": d.date().isoformat(), "cands": {f"c{i + 1}": code for i, code in enumerate(chosen)}}
        packets[keys[d]] = {"market": mkt, "cands": cands}
    return {"days": days, "hits": hits, "keys": keys, "mapping": mapping, "packets": packets, "forward": forward, "codes": codes}


def judged_keys(mapping: dict) -> list:
    """判断してもらう日（候補が3件以上の日）。名前の順（＝日付とは関係のない順）。"""
    return sorted(k for k, m in mapping.items() if len(m["cands"]) >= screen.MIN_POOL)
