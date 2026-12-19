"""営業利益の予測（op-v2）を、実際の株価と、コミットの時刻で採点する

書いた人：Claude、2026-12-19

## 何をするか
`research/earnings/records/op-v2/forecasts/` の予測の記録と、`actuals.json` の実績を読み、Codex の `research/earnings/valuation.py`（op-v2）で採点する。
決まりは `research/earnings/records/op-v2/README.md`。口座にも日々の判断にも触れない。

## 使い方
    tools/lab.sh research/lab/op_forecast.py              # 画面に出す
    tools/lab.sh research/lab/op_forecast.py -- --save    # research/earnings/records/op-v2/score.md に残す

## 決まり
- コミットの時刻が、判定日の翌日9時（日本時間）に間に合った記録だけを数える。間に合わなかった記録、時刻を確かめられない記録は、数に入れず、件数だけ出す。
- 値を作らない。実績がまだない会社、株価が出そろっていない日は、そのまま「まだ」と出す。
"""

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

from kabu import decisions, lab
from kabu.runner import load_config, settled_cutoff
from research.earnings import valuation as v
from research.earnings.common import JST, read

ROOT = Path("research/earnings/records/op-v2")
NAMES = {"company": "会社予想", "naive": "機械的な予測", "prior": "前期の実績", "consensus": "コンセンサス"}


def pct(x, d=1):
    return "–" if x is None else f"{x * 100:+.{d}f}%"


def ratio(x):
    return "–" if x is None else f"{x * 100:.1f}%"


def verdict(r: dict) -> str:
    """README の「主に見る数字」の3つ。"""
    c, n = r["paired"]["company"], r["paired"]["naive"]
    if not r["actual_count"]:
        return "実績待ち（まだ判定できない）"
    checks = [("向きの的中が、でたらめを片側5%で上回る", c["direction_p"] is not None and c["direction_p"] < 0.05),
              ("誤差の割合の中央値が、会社予想より小さい", c["model_median_ape"] is not None and c["model_median_ape"] < c["ref_median_ape"]),
              ("誤差の割合の中央値が、機械的な予測より小さい", n["model_median_ape"] is not None and n["model_median_ape"] < n["ref_median_ape"])]
    failed = [name for name, ok in checks if not ok]
    return "3つとも満たす" if not failed else "満たさない：" + "、".join(failed)


def markdown(r: dict, asof: str) -> str:
    pd_ = r["price_days"]
    L = [f"# 営業利益の予測の採点（op-v2、株価は〜{asof}）", "",
         "**模擬の研究。売買はしていない。** 決まりは `README.md`。",  "",
         f"- 採点に入れた予測：{r['n']} 件（実績が出たもの {r['actual_count']}、まだ {r['pending_actual']}）。",
         f"- 数に入れなかった記録の日：期限に間に合わなかった {pd_['late']}、コミットの時刻を確かめられない {pd_['unverified']}。",
         f"- 株価：60営業日が出そろった日 {pd_['scored']}、まだ {pd_['pending']}、価格が欠けた日 {pd_['missing']}。",
         f"- **判定：{verdict(r)}**", "",
         "## 利益の当たり外れ（同じ会社どうしで比べる）", "",
         "| 比べる相手 | 件数 | 向きの的中 | でたらめでもこうなる確率 | 誤差の割合の中央値（Claude） | 同（相手） | 誤差の合計の比（Claude） | 同（相手） | Claude の方が近い |",
         "|---|---|---|---|---|---|---|---|---|"]
    for k in ("company", "naive", "prior"):
        x = r["paired"][k]
        hit = "–" if not x["direction_n"] else f"{x['direction_hits']} / {x['direction_n']}（{x['direction_rate'] * 100:.0f}%）"
        L.append(f"| {NAMES[k]} | {x['n']} | {hit} | {ratio(x['direction_p'])} | {ratio(x['model_median_ape'])} | {ratio(x['ref_median_ape'])} | "
                 f"{ratio(x['model_wape'])} | {ratio(x['ref_wape'])} | {x['wins']} 勝 {x['ties']} 分 |")
    up = r["upside"]
    t_text = "–" if up["t"] is None else f"{up['t']:.2f}"
    L += ["", f"- 弱気〜強気に実績が入った割合：{ratio(r['coverage'])}（ねらいは {r['coverage_target'] * 100:.0f}%）。",
          f"- 符号つきの誤差の平均（プラスなら、上に外しがち）：{pct(r['bias'])}。", "",
          "## 上振れの見込みと、その後60営業日の値動き（参考）", "",
          "予測が会社予想より上の会社と、下の会社の、全銘柄の平均との差。日を単位にまとめる。コスト片道0.2%込み。", "",
          f"- 上の会社：{pct(up['up']['mean_vs_equal'], 2)}（{up['up']['days']} 日）。下の会社：{pct(up['down']['mean_vs_equal'], 2)}（{up['down']['days']} 日）。",
          f"- 上 − 下：{pct(up['mean_up_minus_down'], 2)}（両方ある日 {up['days']} 日、t値 {t_text}）。",
          "", "## 限界", "",
          "- 対象は現在の大型株。営業黒字の会社だけ。1回の決算期では、株価の側の日数は足りない。",
          "- 会社予想は、その時点のもの。あとで会社が修正しても、比べる相手は変えない。"]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    folder = ROOT / "forecasts"
    if not list(folder.glob("*.json")):
        print("予測の記録は、まだありません（research/earnings/records/op-v2/forecasts/ が空）。採点するものがないので、何もしません。")
        return
    actuals = read(ROOT / "actuals.json") if (ROOT / "actuals.json").exists() else []
    panel = lab.load(load_config(), cutoff=settled_cutoff())
    opens = pd.concat([panel.opens, panel.index_opens[[v.INDEX]]], axis=1)
    closes = pd.concat([panel.closes, panel.index_closes[[v.INDEX]]], axis=1)
    r = v.score(folder, actuals, opens, closes, datetime.now(JST), committed=decisions.committed_at)
    text = markdown(r, str(closes.index[-1].date()))
    print(text)
    if a.save:
        (ROOT / "score.md").write_text(text, encoding="utf-8")
        print(f"保存：{ROOT / 'score.md'}")


if __name__ == "__main__":
    main()
