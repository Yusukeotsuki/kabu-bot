"""テクニカルの状態を、何銘柄かまとめて見る（Codex の道具 `research/technical/technical.py` を、実際の株価で動かす）

書いた人：Claude、2026-12-19

## 何をするか
指定した日の引け時点で、銘柄ごとに、終値、移動平均（5・25・75・200日）からの離れ方、200日平均の向き、
平均を上抜け・下抜けしたか、直近20日の終値の範囲、出来高の倍率を表にする。計算はすべて Codex の `technical.query` に任せる。
成績の検証ではなく、いまの状態を見るための道具。買う・売るの判断はしない。

2026-12-19 から、**トレンドラインの表**も出す（`research/technical/trend.py`。目立つ高値・安値を決まりで結んだ支持線・抵抗線を、
短期・中期・長期の3つの長さで）。`--charts` をつけると、終値と線を描いた画像も作る（リポジトリには入れず、手元の `lab_charts/` に届く）。

## 使い方
    tools/lab.sh research/lab/ta.py -- latest 6501 6723 6324        # 株価のある最後の確定日
    tools/lab.sh research/lab/ta.py -- 2026-12-16 6501 --json       # 日付を指定。--json で元の出力も表示
    tools/lab.sh research/lab/ta.py -- latest 6501 --save           # レポートとして research/lab/ に残す
    tools/lab.sh research/lab/ta.py -- latest 6501 6723 --charts    # チャートの画像も作る（lab_charts/日付/コード.png）
    tools/lab.sh research/lab/ta.py -- latest 6501 --scale 8,180,1.5   # 決まりの3つのほかに、自分で決めた長さの線も出す（k,日数,許すずれ%）

## 決まり
- 値が取れない銘柄（欠損、40%以上の値動き）は、理由を書いて空欄にする。値を作らない。
- 日付は、引けが確定した取引日だけ（`latest` は、確定した最後の日）。
- トレンドラインは、決まりの3つの長さをいつも全部出す。`--scale` で足した線は「指定」と表示し、決まりの線を置きかえない
  （都合のいい線だけを残さないため）。
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from kabu import data, lab
from kabu.runner import load_config, settled_cutoff
from research.technical import technical, trend

MAS = ("5", "25", "75", "200")


def snapshot(code: str, asof: str, cache: Path) -> dict:
    args = technical.parser().parse_args(["snapshot", code, "--asof", asof, "--cache", str(cache)])
    try:
        return technical.query(args)
    except (ValueError, OSError, KeyError) as exc:        # Codex の道具が止まる条件（欠損、40%以上の値動き、日付なし）
        return {"error": str(exc)}


def row(code: str, name: str, res: dict) -> list:
    if "error" in res:
        return [f"{code} {name}", "–", "–", "–", "–", "–", "–", "–", "–", "–", f"取れない：{res['error']}"]
    o = res["observations"][0]
    ma = res["other_ma"]
    gap = [("–" if ma.get(w) is None or ma[w]["gap_pct"] is None else f"{ma[w]['gap_pct']:+.1f}%") for w in MAS]
    slope = ma.get("200")
    crosses = [f"{w}日を{'上' if ma[w]['cross_up'] else '下'}抜け" for w in MAS if ma.get(w) and (ma[w]["cross_up"] or ma[w]["cross_down"])]
    lo, hi = o.get("prior20_close_low"), o.get("prior20_close_high")
    where = "–"
    if lo is not None and hi is not None:
        where = "範囲の上" if o["close"] > hi else "範囲の下" if o["close"] < lo else f"{lo:,.0f}〜{hi:,.0f} の中"
    vol = o.get("volume_ratio20")
    return [f"{code} {name}", f"{o['close']:,.1f}", "–" if o["day_pct"] is None else f"{o['day_pct']:+.1f}%", *gap,
            "–" if not slope or slope["ma_change20_pct"] is None else f"{slope['ma_change20_pct']:+.1f}%",
            where, "–" if vol is None else f"{vol:.1f}倍", "、".join(crosses) or "なし"]


def trend_query(code: str, asof: str, cache: Path, extra: dict) -> dict:
    try:
        return trend.query(code, asof, cache, {**trend.SCALES, **extra})
    except (ValueError, OSError, KeyError) as exc:
        return {"error": str(exc)}


def line_cell(ln: dict) -> str:
    """線1本を、短い文にする。"""
    if ln["status"] == "none":
        return "引けない"
    base = f"{ln['from']}〜、20日で{ln['slope_pct_per_20d']:+.1f}%、触れた数{ln['touches']}"
    if ln["status"] == "intact":
        return f"有効。終値は線の{ln['gap_pct']:+.1f}%（線は{ln['line_now']:,.0f}）。{base}"
    return f"{ln['broken_on']}に抜けた（{ln['days_since_break']}営業日前）。{base}"


def trend_rows(code: str, name: str, res: dict) -> list[list]:
    if "error" in res:
        return [[f"{code} {name}", "–", "–", "–", "–", "–", f"取れない：{res['error']}"]]
    rows = []
    for scale, r in res["scales"].items():
        today = "、".join(x for x, hit in (("支持線を割り込んだ", r["support_break_today"]),
                                           ("抵抗線を上抜けた", r["resistance_break_today"])) if hit) or "なし"
        reg = r["regression"]
        fit = "–" if reg["r2"] is None else f"20日で{reg['slope_pct_per_20d']:+.1f}%（当てはまり{reg['r2']:.2f}）"
        rows.append([f"{code} {name}", f"{scale}（{r['window']}日）", r["direction"], line_cell(r["support"]),
                     line_cell(r["resistance"]), today, fit])
    return rows


TREND_HEADERS = ["銘柄", "長さ", "高値・安値の向き", "支持線（安値を結んだ線）", "抵抗線（高値を結んだ線）", "きょう線を抜けたか", "回帰の線の傾き"]


def parse_scale(text: str) -> dict:
    try:
        k, window, tol = text.split(",")
        k, window, tol = int(k), int(window), float(tol)
    except ValueError:
        raise argparse.ArgumentTypeError("--scale は k,日数,許すずれ% の形（例：8,180,1.5）")
    if not (1 <= k <= 60 and 20 <= window <= 1000 and 0 < tol <= 20):
        raise argparse.ArgumentTypeError("k は1〜60、日数は20〜1000、ずれは0より大きく20以下")
    return {"k": k, "window": window, "tol": tol}


HEADERS = ["銘柄", "終値", "前日比", "5日平均から", "25日平均から", "75日平均から", "200日平均から",
           "200日平均の向き（20営業日前比）", "前日までの20日の終値の範囲", "出来高（前20日平均比）", "平均の上抜け・下抜け"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("asof", help="YYYY-MM-DD、または latest")
    ap.add_argument("codes", nargs="+")
    ap.add_argument("--json", action="store_true", help="Codex の道具の出力をそのまま表示する")
    ap.add_argument("--save", action="store_true", help="research/lab/ にレポートとして残す")
    ap.add_argument("--charts", action="store_true", help="終値と線を描いた画像を lab_charts/ に作る（リポジトリには入れない）")
    ap.add_argument("--scale", action="append", type=parse_scale, default=[],
                    help="決まりの3つのほかに試す線（k,日数,許すずれ%）。3つまで")
    a = ap.parse_args()
    cfg = load_config()
    cache = Path(lab.settings(cfg)["cache_dir"])
    days = pd.read_csv(cache / "close.csv", index_col=0, usecols=[0], parse_dates=True).index
    asof = str(days[days <= settled_cutoff()][-1].date()) if a.asof == "latest" else a.asof
    names = dict(zip(*[data.load_universe(cfg["data"]["universe_file"])[k] for k in ("code", "name")]))
    if len(a.scale) > 3:
        ap.error("--scale は3つまで")
    extra = {f"指定{i + 1}（k={s['k']}、ずれ{s['tol']}%）": s for i, s in enumerate(a.scale)}
    results = {c: snapshot(c, asof, cache) for c in a.codes}
    trends = {c: trend_query(c, asof, cache, extra) for c in a.codes}
    lines = [f"# テクニカルの状態（{asof} の引け）", "",
             "Codex の `research/technical/technical.py` の snapshot を、実際の株価で動かした結果。Yahoo Finance の調整済みの株価。"
             "**いまの状態を数字にしただけで、この先の値動きは示さない。**", "",
             "| " + " | ".join(HEADERS) + " |", "|" + "---|" * len(HEADERS)]
    lines += ["| " + " | ".join(row(c, names.get(c, ""), results[c])) + " |" for c in a.codes]
    lines += ["", f"- この表の日付は {asof}。きっかけのファイル（signals/）の日付と違うときは、株価がまだ入っていないので、使わない。",
              "- 「平均から」は、終値が移動平均より何%上（+）か下（−）か。「向き」は、200日平均そのものが20営業日前より上がったか下がったか。",
              "- 過去の検証では、値動きや移動平均だけで買っても、全銘柄の平均を上回らなかった（F-001、F-006、F-020）。これは調べる材料で、買う理由ではない。"]
    lines += ["", f"## トレンドライン（{asof} の引け）", "",
              "`research/technical/trend.py` が、決まりで引いた線。支持線は「目立つ安値」を、抵抗線は「目立つ高値」を2つ結び、"
              "そのあと終値に抜かれていない線のうち、触れた数がいちばん多いもの。**線は、いまの状態で、この先の値動きは示さない。**", "",
              "| " + " | ".join(TREND_HEADERS) + " |", "|" + "---|" * len(TREND_HEADERS)]
    for c in a.codes:
        lines += ["| " + " | ".join(r) + " |" for r in trend_rows(c, names.get(c, ""), trends[c])]
    lines += ["", "- 「有効」は、線を引いてからきょうまで、終値が線の外に抜けていないこと。「終値は線の+3%」は、終値が線より3%上にあること。",
              "- 「きょう線を抜けたか」は、前の営業日までの値で引いた線を、きょうの終値が抜けたかどうか（線を引くのに、きょうの値は使っていない）。",
              "- 目立つ高値・安値は、前後の何日か（短期3、中期5、長期10営業日）の中でいちばんの日。直近のその日数ぶんは、まだ確定しないので使っていない。",
              "- 過去で確かめた結果は `research/verification/` の「トレンドライン」のレポートと F-024。"]
    text = "\n".join(lines) + "\n"
    print(text)
    if a.json:
        print(json.dumps({"snapshot": results, "trend": trends}, ensure_ascii=False, indent=1))
    if a.charts:
        for c in a.codes:
            try:
                print(f"チャート：{trend.chart(c, asof, cache, Path('lab_charts') / asof / f'{c}.png')}")
            except (ValueError, OSError, KeyError) as exc:
                print(f"チャートを作れない：{c}（{exc}）")
    if a.save:
        out = Path(lab.settings(cfg)["out_dir"]) / f"{asof}-テクニカルの状態.md"
        out.write_text(text, encoding="utf-8")
        print(f"保存：{out}")
    if all("error" in r for r in results.values()):
        sys.exit(2)


if __name__ == "__main__":
    main()
