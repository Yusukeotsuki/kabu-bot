"""トレンドラインを抜けたあとの値動きを、過去の株価で確かめる

書いた人：Claude、2026-12-19

## 問い
決まりで引いたトレンドライン（`research/technical/trend.py`）は、その後の値動きについて何か教えてくれるか。
夕方の判断で「線を割り込んだ」「線を上抜けた」「線の近くにある」を、買う・見送るの材料にしてよいかを決めたい。

## 結果を見る前に決めたこと
- 対象：もとからの122銘柄（あとから足した銘柄は除く）。株価は分析の実験室の長い期間のもの（2000年〜）。
- 線の引き方：`trend.SCALES` のまま（短期 k=3・60日・ずれ1.0%、中期 k=5・120日・ずれ1.5%、長期 k=10・250日・ずれ2.0%）。
  この数字と「支持線は切り上がる安値、抵抗線は切り下がる高値だけ」という決まりは、2026-12-18 時点の5銘柄の線の形を見て決めた。
  その後の値動き（この検証の結果）は、まだ1度も見ていない。この検証のあとで、線の引き方を変えない。
- 印（どれも、その日の終値までで決まる）：
  A. **支持線を割り込んだ日**（前の営業日までの値で引いた線を、終値が下に抜けた）。言い伝えでは、その後は弱い。
  B. **抵抗線を上抜けた日**（同じく、上に抜けた）。言い伝えでは、その後は強い。
  C. **支持線の近くにある日**（有効な支持線があり、終値が線の上3%以内）。言い伝えでは、押し目で、その後は強い。
- 売買：印の日の次の営業日の始値で買い、20営業日あとの始値で売る。コストは片道0.2%。
- 物差し：同じ日に、同じ売買をした全銘柄の平均。印の付いた銘柄の平均との差を、日ごとに出す。
- 主に見る数字：**中期・20営業日の A と B の差**。日を単位にし、保有期間が重ならないように、20営業日以上あいた日だけを使ったt値。
  ほかの組み合わせ（短期・長期、5営業日、C、すべての日を使ったt値）は参考。試した組み合わせは全部書く（3つの印 × 3つの長さ × 2つの期間 = 18通り）。
- どうなったら「材料にしてよい」とするか：2019年までで、言い伝えの向きに、差が0.5ポイント以上、t値が2以上。かつ、取り分けた年（2020年〜）でも同じ向き。
  満たさなければ、線は「いまの状態の説明」としてだけ使い、買う・売るの理由にはしない。
- 見る期間：条件は選ばない（上の決まりを1回当てるだけ）。2019年までと、取り分けた年（2020年〜）を、それぞれ1回。

`tools/lab.sh research/verification/trendline_check.py` で動かす。口座、判断、きっかけには触れない。
"""

from __future__ import annotations

from multiprocessing import Pool

import numpy as np
import pandas as pd

from kabu import lab
from kabu.runner import load_config, settled_cutoff
from research.technical import trend

HOLDS = (20, 5)
EVENTS = {"A 支持線を割り込んだ": ("support_break", -1), "B 抵抗線を上抜けた": ("resistance_break", +1),
          "C 支持線の近く（上3%以内）": ("near_support", +1)}
PRIMARY = ("中期", 20, ("A 支持線を割り込んだ", "B 抵抗線を上抜けた"))
MIN_DIFF, MIN_T = 0.005, 2.0


def _one(job):
    code, values, index = job
    p = pd.Series(values, index=index).dropna()
    return code, {name: trend.history_flags(p, **s) for name, s in trend.SCALES.items()}


def flags_for(closes: pd.DataFrame) -> dict:
    """長さ → 印 → 表（行=日付、列=銘柄）。銘柄ごとに、値のある日だけをつないで線を引く。"""
    jobs = [(c, closes[c].to_numpy(), closes.index) for c in closes.columns]
    with Pool(2) as pool:
        done = dict(pool.map(_one, jobs, chunksize=4))
    out = {}
    for scale in trend.SCALES:
        out[scale] = {}
        for col in ("support_break", "resistance_break", "near_support", "has_support", "has_resistance"):
            out[scale][col] = pd.DataFrame({c: done[c][scale][col] for c in closes.columns}).reindex(closes.index).fillna(False).astype(bool)
    return out


def study(panel: lab.Panel, codes: list, mask: pd.DataFrame, hold: int) -> dict:
    fwd = lab.forward(panel.opens[codes], hold=hold, cost=panel.cost)
    res = lab.event_study(fwd, mask.reindex(fwd.index))
    days = res["days"]
    on = pd.Series(fwd.index.isin(days.index), index=fwd.index)
    keep = lab.spaced(on, hold)
    res["spaced"] = lab.stats(days.loc[days.index.intersection(keep[keep].index), "diff"])
    return res


def verdict(dev: dict, hold_: dict, sign: int) -> str:
    d, h = dev["spaced"], hold_["spaced"]
    if d["mean"] is None or d["t"] is None or h["mean"] is None:
        return "判定できない（日数が足りない）"
    ok_dev = sign * d["mean"] >= MIN_DIFF and sign * d["t"] >= MIN_T
    ok_hold = sign * h["mean"] > 0
    if ok_dev and ok_hold:
        return "満たす"
    if sign * d["mean"] < 0:
        return "満たさない（2019年までで、言い伝えと逆向き）"
    if not ok_dev:
        return "満たさない（2019年までで、差か t値が足りない）"
    return "満たさない（取り分けた年で逆向き）"


def main():
    cfg = load_config()
    panel = lab.load(cfg, cutoff=settled_cutoff())
    codes = panel.codes("original")
    flags = flags_for(panel.closes[codes])              # どの日の印も、その日までの値だけで決まる
    parts = {"2019年まで": panel.dev(), "取り分けた年（2020年〜）": panel.holdout()}

    rep = lab.Report("trendline", "トレンドラインを抜けたあとの値動き（過去の株価での確認）", panel,
                     question="決まりで引いたトレンドラインを、割り込んだ・上抜けた・近くにある、という印は、その後20営業日の値動き（全銘柄の平均との差）について何か教えてくれるか。",
                     rules=["線の引き方は `research/technical/trend.py` の決まりのまま（短期・中期・長期）。この検証のあとで変えない。",
                            "印の日の次の営業日の始値で買い、20営業日（参考：5営業日）あとの始値で売る。コストは片道0.2%。",
                            "物差しは、同じ日に同じ売買をした全銘柄の平均。差を日ごとに出し、保有期間が重ならない日だけでt値を出す。",
                            "主に見るのは、中期・20営業日の「支持線を割り込んだ」と「抵抗線を上抜けた」。ほか16通りは参考で、全部書く。",
                            "材料にしてよい条件：2019年までで、言い伝えの向きに、差が0.5ポイント以上・t値が2以上。かつ、取り分けた年でも同じ向き。",
                            "条件は選ばない。2019年までと、取り分けた年を、それぞれ1回だけ見る。"])

    results = {}
    for scale in trend.SCALES:
        for hold in HOLDS:
            for name, (col, sign) in EVENTS.items():
                results[(scale, hold, name)] = {part: study(p, codes, flags[scale][col], hold) for part, p in parts.items()}

    rep.h("主に見る数字（中期・20営業日）")
    rows = []
    for name in PRIMARY[2]:
        r = results[(PRIMARY[0], PRIMARY[1], name)]
        sign = EVENTS[name][1]
        for part in parts:
            x = r[part]
            rows.append([name, part, x["n_events"], x["spaced"]["n"], lab.pct(x["picked"]["mean"]), lab.pct(x["all"]["mean"]),
                         lab.pct(x["spaced"]["mean"]), lab.num(x["spaced"]["t"]), lab.pct(x["diff"]["mean"]), lab.num(x["diff"]["t"])])
        rows.append([name, "**判定**", "", "", "", "", "", "", "", verdict(r["2019年まで"], r["取り分けた年（2020年〜）"], sign)])
    rep.table(["印", "期間", "件数（銘柄×日）", "重ならない日数", "印の銘柄の平均", "全銘柄の平均", "差（重ならない日）", "t値（重ならない日）",
               "差（すべての日）", "t値（すべての日。大きく出る）"], rows)
    rep.p("「差」は、印の付いた銘柄の平均から、同じ日の全銘柄の平均を引いたもの。「すべての日」のt値は、保有期間が重なる日を別々に数えるので、大きく出る。判定には「重ならない日」を使う。")

    rep.h("試した組み合わせの全部（18通り）")
    rows = []
    for (scale, hold, name), r in results.items():
        sign = EVENTS[name][1]
        d, h = r["2019年まで"], r["取り分けた年（2020年〜）"]
        rows.append([name, scale, f"{hold}営業日", d["n_events"], lab.pct(d["spaced"]["mean"]), lab.num(d["spaced"]["t"]),
                     h["n_events"], lab.pct(h["spaced"]["mean"]), lab.num(h["spaced"]["t"]),
                     "低い" if sign < 0 else "高い", verdict(d, h, sign) if hold == 20 else "（参考。5営業日は、差0.5ポイントの条件を当てない）"])
    rep.table(["印", "長さ", "保有", "件数（〜2019）", "差（〜2019）", "t値（〜2019）", "件数（2020〜）", "差（2020〜）", "t値（2020〜）",
               "言い伝えの向き", "判定"], rows)

    rep.h("時期ごと（中期・20営業日、差。重ならない日）")
    bounds = [("2001〜2009", "2001-01-01", "2009-12-31"), ("2010〜2019", "2010-01-01", "2019-12-31"), ("2020〜", "2020-01-01", None)]
    rows = []
    for name in EVENTS:
        r = results[("中期", 20, name)]
        days = pd.concat([r[part]["days"] for part in parts])
        fwd_index = panel.opens.index
        on = pd.Series(fwd_index.isin(days.index), index=fwd_index)
        keep = lab.spaced(on, 20)
        per = lab.by_period(days.loc[days.index.intersection(keep[keep].index), "diff"], bounds)
        rows.append([name] + [f"{lab.pct(per[b[0]]['mean'])}（t {lab.num(per[b[0]]['t'])}、{per[b[0]]['n']}日）" for b in bounds])
    rep.table(["印"] + [b[0] for b in bounds], rows)

    rep.h("印の出る頻度（中期）")
    years = (panel.closes.index[-1] - panel.closes.index[0]).days / 365.25
    live = panel.closes[codes].notna().sum().sum() / 245.0          # 銘柄×年（およそ）
    rows = []
    for name, (col, _) in EVENTS.items():
        n = int(flags["中期"][col].sum().sum())
        rows.append([name, n, f"{n / live:.1f}"])
    rows.append(["有効な支持線がある日の割合", f"{flags['中期']['has_support'].sum().sum() / panel.closes[codes].notna().sum().sum() * 100:.0f}%", ""])
    rows.append(["有効な抵抗線がある日の割合", f"{flags['中期']['has_resistance'].sum().sum() / panel.closes[codes].notna().sum().sum() * 100:.0f}%", ""])
    rep.table(["印", "件数（全期間）", "1銘柄・1年あたり"], rows)
    rep.p(f"全期間は約{years:.0f}年。")

    rep.limit("線の引き方（3つの長さの数字、支持線は切り上がる安値だけ、など）は、2026年12月の5銘柄の線の形を見て決めた。値動きの結果を見て選んではいないが、ほかの引き方なら結果は変わりうる。")
    rep.limit("終値で線を引いている（高値・安値のひげは使っていない）。日中に線を抜けて戻った日は、抜けたと数えない。")
    rep.limit("比べる相手は、同じ日の全銘柄の平均。印の銘柄も全銘柄も、同じコストを引いている。")
    rep.limit("18通りを試している。偶然に t値が2を超える組み合わせが1つくらい出ても不思議はない。主に見る2つ以外は、参考。")
    path = rep.save(out_dir="research/verification")
    print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
