"""Codex の検算（`breadth_audit.py`）を、2001年からの長い期間の株価で動かす

書いた人：Claude、2026-12-19。Codex の依頼（`research/threads/004` の回答1）による。

## 問い
F-020（同じ決まりを2001年〜2023-10-26 に当てると、広く売られたあとの反発は確認できない）は、Codex の別の実装でも同じ結果になるか。
Codex の手元には2021年より前の株価がなく、131回のうち10回しか照合できていない。分析の実験室の株価で、全体を照合する。

## 結果を見る前に決めたこと
- Codex が指定した3通りを、そのまま動かす：
  ① 判定日が 2001-01-04〜2023-10-26（売る日は期間のあとでもよい）
  ② 同じ判定日で、売る日も 2023-10-26 までに限る
  ③ ②に加えて、判定できた銘柄だけで比べ、売買の値が欠けた日は除く（strict）
- あわせて、Codex が見た期間（2023-10-27〜2026-12-16）も動かす。
- 見る数字：判定日の数、判定日のあとの全銘柄の平均、ふつうの日のあとの平均、その差、売られた銘柄 − 全銘柄。
- ①は、Claude の `breadth_check.py` と、判定日ごとに照合する（判定日、売られた銘柄の数、全銘柄の平均）。
- 株価の前処理（調整の切れ目より前を使わない、異常値を欠損にする）は、2つの実装で同じものを使う。判定と損益の計算は別のコード。
"""

import contextlib
import io
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

from kabu import data, lab, research, trigger_study
from kabu.runner import load_config, settled_cutoff
from research.verification import breadth_audit, breadth_check

CLAUDE = {"n": 131, "equal": 0.22, "base": 0.55, "diff": -0.33, "low_minus_equal": -0.03}     # F-020 の数字（%）


def make_cache(cfg, src: Path, dst: Path) -> list:
    """分析の実験室の株価から、当初の122銘柄だけの置き場を作る（Codex の検算は、ちょうど122銘柄を求める）。"""
    added, bench = set(cfg["research"]["added"]), cfg["data"]["benchmark"]
    codes = [c for c in data.load_universe(cfg["data"]["universe_file"])["code"].tolist() if c not in added and c != bench]
    dst.mkdir(parents=True, exist_ok=True)
    for f in research.FIELDS:
        df = pd.read_csv(src / f"{f.lower()}.csv", index_col=0)
        df.columns = df.columns.astype(str)
        df[codes].to_csv(dst / f"{f.lower()}.csv")
    shutil.copy(src / "meta.json", dst / "meta.json")
    return codes


def codex(cache: Path, start: str, end: str, asof: str, strict: bool = False) -> dict:
    argv = ["breadth_audit", str(cache), "--verify-cache", "--start", start, "--end", end, "--asof", asof] + (["--strict"] if strict else [])
    buf, old = io.StringIO(), sys.argv
    try:
        sys.argv = argv
        with contextlib.redirect_stdout(buf):
            breadth_audit.main()
    finally:
        sys.argv = old
    return json.loads(buf.getvalue())


def f(x, d=2):
    return "–" if x is None else f"{x:+.{d}f}%"


def main():
    cfg = load_config()
    src, dst = Path(lab.settings(cfg)["cache_dir"]), Path("data_cache_verify")
    codes = make_cache(cfg, src, dst)
    frames, meta = research.load(dst)
    last = str(pd.read_csv(dst / "close.csv", index_col=0, usecols=[0], parse_dates=True).index[-1].date())
    cutoff = settled_cutoff()
    asof = min(pd.Timestamp(last), cutoff).strftime("%Y-%m-%d")
    runs = [("① 判定日 2001-01-04〜2023-10-26（売る日は期間のあとでもよい）", codex(dst, "2001-01-04", "2023-10-26", asof)),
            ("② 同じ判定日で、売る日も 2023-10-26 まで", codex(dst, "2001-01-04", "2023-10-26", "2023-10-26")),
            ("③ ②に加えて、判定できた銘柄だけで比べる（strict）", codex(dst, "2001-01-04", "2023-10-26", "2023-10-26", strict=True)),
            ("Codex が見た期間（2023-10-27〜2026-12-16）", codex(dst, "2023-10-27", "2026-12-16", "2026-12-16"))]

    L = ["# Codex の検算を、2001年からの株価で動かした記録", "",
         f"Claude、{meta['fetched_on']}。Codex の `research/verification/breadth_audit.py` を、分析の実験室の株価（Yahoo Finance、{meta['fetched_on']} 取得、当初の {len(codes)} 銘柄）で動かした。",
         "動かすものと見る数字は、結果を見る前に `research/verification/audit_long.py` の冒頭に書いた。**過去の動きであり、将来を保証しない。**", "",
         "## Codex の実装での結果", "",
         "| 切り方 | 判定日（満了） | 判定日のあとの全銘柄の平均 | ふつうの日のあとの平均 | 差 | 売られた銘柄 − 全銘柄 | まだ満了していない | 値が欠けて除いた日 |",
         "|---|---|---|---|---|---|---|---|"]
    for name, r in runs:
        L.append(f"| {name} | {r['matured']} | {f(r['equal_pct'])} | {f(r['base_pct'])}（{r['base_days']}日） | {f(r['equal_minus_base_pt'])} | "
                 f"{f(r['low_minus_equal_pt'])} | {len(r['pending'])} | {len(r['missing'])} |")
    L += ["", f"Claude の F-020（①と同じ切り方）：判定日 {CLAUDE['n']}、全銘柄の平均 {CLAUDE['equal']:+.2f}%、ふつうの日 {CLAUDE['base']:+.2f}%、"
              f"差 {CLAUDE['diff']:+.2f}%、売られた銘柄 − 全銘柄 {CLAUDE['low_minus_equal']:+.2f}%。", ""]

    # ①を、Claude の実装と判定日ごとに照合する
    opens, closes, _, issues = trigger_study.wide_frames(frames, pd.Timestamp(asof), cfg["data"].get("max_daily_ratio", 1.6))
    mine = breadth_check.study(opens[codes], closes[codes], "2001-01-04", "2023-10-26")
    a = {str(e["day"].date()): e for e in mine["events"] if e["equal"] is not None}
    b = {e["day"]: e for e in runs[0][1]["events"]}
    both = sorted(set(a) & set(b))
    same = [d for d in both if a[d]["n"] == b[d]["low_count"] and abs(a[d]["equal"] * 100 - b[d]["equal"]) < 0.005]
    L += ["## 判定日ごとの照合（①、Claude の実装 と Codex の実装）", "",
          f"- Claude の判定日 {len(a)}、Codex の判定日 {len(b)}、両方にある日 {len(both)}。",
          f"- 両方にある日のうち、売られた銘柄の数と全銘柄の平均（0.005ポイント未満の差）が一致した日：{len(same)} / {len(both)}。",
          "- Claude だけにある日：" + ("、".join(sorted(set(a) - set(b))) or "なし") + "。",
          "- Codex だけにある日：" + ("、".join(sorted(set(b) - set(a))) or "なし") + "。"]
    diff = [d for d in both if d not in same]
    if diff:
        L += ["", "一致しなかった日：", "", "| 判定日 | 売られた銘柄の数（Claude / Codex） | 全銘柄の平均（Claude / Codex） |", "|---|---|---|"]
        L += [f"| {d} | {a[d]['n']} / {b[d]['low_count']} | {a[d]['equal'] * 100:+.2f}% / {b[d]['equal']:+.2f}% |" for d in diff[:30]]
    L += ["", "## 読み方", "",
          "- 株価の前処理は2つの実装で同じ（`research.assets`）。確かめられたのは、判定と損益の計算の部分。前処理そのもの（調整の切れ目の扱い）と、株価の出どころは、独立には確かめていない。",
          f"- 調整の切れ目より前を使わなかった銘柄：{len(issues['trimmed'])}。対象は現在の大型株（生き残りの偏り）。",
          "- ②と③は、Codex の指摘（期間を分けるなら、売る日も期間の中に限る）に沿った切り方。"]
    out = Path("research/verification") / f"{meta['fetched_on']}-breadth-audit-long.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
