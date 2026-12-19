"""テクニカルの状態を、何銘柄かまとめて見る（Codex の道具 `research/technical/technical.py` を、実際の株価で動かす）

書いた人：Claude、2026-12-19

## 何をするか
指定した日の引け時点で、銘柄ごとに、終値、移動平均（5・25・75・200日）からの離れ方、200日平均の向き、
平均を上抜け・下抜けしたか、直近20日の終値の範囲、出来高の倍率を表にする。計算はすべて Codex の `technical.query` に任せる。
成績の検証ではなく、いまの状態を見るための道具。買う・売るの判断はしない。

## 使い方
    tools/lab.sh research/lab/ta.py -- latest 6501 6723 6324        # 株価のある最後の確定日
    tools/lab.sh research/lab/ta.py -- 2026-12-16 6501 --json       # 日付を指定。--json で元の出力も表示
    tools/lab.sh research/lab/ta.py -- latest 6501 --save           # レポートとして research/lab/ に残す

## 決まり
- 値が取れない銘柄（欠損、40%以上の値動き）は、理由を書いて空欄にする。値を作らない。
- 日付は、引けが確定した取引日だけ（`latest` は、確定した最後の日）。
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from kabu import data, lab
from kabu.runner import load_config, settled_cutoff
from research.technical import technical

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


HEADERS = ["銘柄", "終値", "前日比", "5日平均から", "25日平均から", "75日平均から", "200日平均から",
           "200日平均の向き（20営業日前比）", "前日までの20日の終値の範囲", "出来高（前20日平均比）", "平均の上抜け・下抜け"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("asof", help="YYYY-MM-DD、または latest")
    ap.add_argument("codes", nargs="+")
    ap.add_argument("--json", action="store_true", help="Codex の道具の出力をそのまま表示する")
    ap.add_argument("--save", action="store_true", help="research/lab/ にレポートとして残す")
    a = ap.parse_args()
    cfg = load_config()
    cache = Path(lab.settings(cfg)["cache_dir"])
    days = pd.read_csv(cache / "close.csv", index_col=0, usecols=[0], parse_dates=True).index
    asof = str(days[days <= settled_cutoff()][-1].date()) if a.asof == "latest" else a.asof
    names = dict(zip(*[data.load_universe(cfg["data"]["universe_file"])[k] for k in ("code", "name")]))
    results = {c: snapshot(c, asof, cache) for c in a.codes}
    lines = [f"# テクニカルの状態（{asof} の引け）", "",
             "Codex の `research/technical/technical.py` の snapshot を、実際の株価で動かした結果。Yahoo Finance の調整済みの株価。"
             "**いまの状態を数字にしただけで、この先の値動きは示さない。**", "",
             "| " + " | ".join(HEADERS) + " |", "|" + "---|" * len(HEADERS)]
    lines += ["| " + " | ".join(row(c, names.get(c, ""), results[c])) + " |" for c in a.codes]
    lines += ["", f"- この表の日付は {asof}。きっかけのファイル（signals/）の日付と違うときは、株価がまだ入っていないので、使わない。",
              "- 「平均から」は、終値が移動平均より何%上（+）か下（−）か。「向き」は、200日平均そのものが20営業日前より上がったか下がったか。",
              "- 過去の検証では、値動きや移動平均だけで買っても、全銘柄の平均を上回らなかった（F-001、F-006、F-020）。これは調べる材料で、買う理由ではない。"]
    text = "\n".join(lines) + "\n"
    print(text)
    if a.json:
        print(json.dumps(results, ensure_ascii=False, indent=1))
    if a.save:
        out = Path(lab.settings(cfg)["out_dir"]) / f"{asof}-テクニカルの状態.md"
        out.write_text(text, encoding="utf-8")
        print(f"保存：{out}")
    if all("error" in r for r in results.values()):
        sys.exit(2)


if __name__ == "__main__":
    main()
