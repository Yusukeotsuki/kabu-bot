"""目隠しの再現 tech-v1：判断を、実際の株価で採点する

書いた人：Claude、2026-12-19

## 問い
テクニカルの条件に当たった銘柄の中から、Claude は「その後に上がるもの」を選べるか。

## 結果を見る前に決めたこと
`research/replay/tech-v1/README.md` に全文。このスクリプトは、判断（`judgments.json`）がコミットされたあとに、1回だけ動かす。
- 材料を作り直し、対応表の指紋が、判断の前に残したもの（`commitment.json`）と同じことを確かめる。違えば止まる。
- 主に見る数字：順位の上位半分 − 候補の全部（次の営業日の始値で買い、20営業日あとの始値で売る。コスト片道0.2%）。週を単位にした平均とt値。
- 材料にしてよい条件：平均 +0.5ポイント以上、かつ t値2以上。

    tools/lab.sh research/replay/score.py
"""

import json
import sys

from kabu import lab
from kabu.runner import load_config, settled_cutoff
from research.replay import screen, tech_v1

MECH = {"momentum": "20日の騰落が高い順", "reversal": "20日の騰落が低い順", "near_high": "250日の高値に近い順", "random": "でたらめ（ハッシュの順）"}
LABEL = {"top_half": "上位半分 − 候補の全部", "top1": "1位 − 候補の全部", "buy": "買うとしたもの − 候補の全部", "ic": "順位と騰落の順位相関"}


def cell(s, pct=True):
    if s["mean"] is None:
        return "–"
    m = lab.pct(s["mean"]) if pct else f"{s['mean']:+.3f}"
    return f"{m}（t {lab.num(s['t'])}、{s['n']}）"


def main():
    out = tech_v1.OUT
    committed = json.loads((out / "commitment.json").read_text(encoding="utf-8"))
    judged = json.loads((out / "judgments.json").read_text(encoding="utf-8"))
    panel = lab.load(load_config(), cutoff=settled_cutoff())
    prep = tech_v1.prepare(panel)
    mapping, packets = prep["mapping"], prep["packets"]
    if screen.commitment(mapping) != committed["mapping_sha256"]:
        print("対応表の指紋が、判断の前に残したものと違う。株価が取り直しで変わった可能性がある。採点しない。")
        sys.exit(2)
    panel.cut(start=tech_v1.START)                                      # 取り分けた年を見た、と記録する
    keys = tech_v1.judged_keys(mapping)
    answers, problems = judged["days"], []
    for k in keys:
        if k not in answers:
            problems.append(f"{k}：判断がない")
        else:
            problems += [f"{k}：{e}" for e in screen.check_answer(answers[k], list(mapping[k]["cands"]))]
    if problems:
        print("判断の形に問題がある。採点しない。\n" + "\n".join(problems[:40]))
        sys.exit(2)

    results = {}
    for h in tech_v1.HOLDS:
        fwd = prep["forward"][h]
        base = []
        for k in keys:
            day = prep["days"][[d.date().isoformat() for d in prep["days"]].index(mapping[k]["date"])]
            row = fwd.loc[day]
            iso = day.isocalendar()
            base.append({"key": k, "week": f"{iso[0]}-{iso[1]:02d}", "month": day.strftime("%Y-%m"),
                         "returns": {c: (None if row[code] != row[code] else float(row[code])) for c, code in mapping[k]["cands"].items()},
                         "universe": float(row.mean()) if row.notna().sum() >= tech_v1.MIN_UNIVERSE else None})
        claude = screen.evaluate([dict(b, rank=answers[b["key"]]["rank"], buy=answers[b["key"]].get("buy", []),
                                       view=answers[b["key"]].get("view", {})) for b in base])
        mech = {how: screen.evaluate([dict(b, rank=screen.mechanical_rank(packets[b["key"]]["cands"], how, tech_v1.SEED, b["key"]), buy=[], view={})
                                      for b in base]) for how in MECH}
        results[h] = {"claude": claude, "mech": mech, "base": base}

    main_ = results[20]["claude"]["top_half"]["week"]
    ok = main_["mean"] is not None and main_["t"] is not None and main_["mean"] >= tech_v1.PASS_MEAN and main_["t"] >= tech_v1.PASS_T
    rep = lab.Report("結果", "目隠しの再現 tech-v1：テクニカルの候補から、Claude は選べるか", panel,
                     question="テクニカルの条件に当たった銘柄の中から、別のセッションの Claude が、銘柄名・日付・値段を隠した材料だけを見て順位をつけた。上位にしたものは、その後に、候補の全部より上がったか。",
                     rules=["期間は 2026-07-01 から（Claude の知識より後）。対象は、もとからの122銘柄。条件・候補の選び方・材料・判断の指示は、結果を見る前に固定してコミットした。",
                            "判断（judgments.json）をコミットしたあとで、この採点を1回だけ動かした。対応表の指紋が、判断の前と同じことを確かめた。",
                            "次の営業日の始値で買い、20営業日（参考：5営業日）あとの始値で売る。コストは片道0.2%。",
                            "主に見る数字は、順位の上位半分 − 候補の全部（20営業日）。日ごとに出し、週を単位にまとめた平均とt値で判定する。",
                            f"材料にしてよい条件：平均 +{tech_v1.PASS_MEAN * 100:.1f}ポイント以上、かつ t値 {tech_v1.PASS_T:.0f} 以上。",
                            "機械的な決め方（20日の騰落の高い順・低い順、250日の高値に近い順、でたらめ）を、同じ候補・同じ日で比べる。"])
    rep.h("判定")
    rep.p(f"**{'条件を満たす' if ok else '条件を満たさない'}。** 上位半分 − 候補の全部（20営業日、週を単位）：平均 {lab.pct(main_['mean'])}、t値 {lab.num(main_['t'])}、{main_['n']}週。")
    rep.h("Claude の順位の成績")
    rows = []
    for h in tech_v1.HOLDS:
        c = results[h]["claude"]
        for name in ("top_half", "top1", "buy", "ic"):
            rows.append([f"{h}営業日", LABEL[name], cell(c[name]["week"], name != "ic"), cell(c[name]["day"], name != "ic"),
                         "–" if c[name]["day"]["win"] is None else f"{c[name]['day']['win'] * 100:.0f}%"])
    rep.table(["保有", "数字", "週を単位（平均、t値、週の数）", "日を単位（平均、t値、日の数）", "プラスの日の割合"], rows)
    rep.p("「日を単位」のt値は、保有期間が重なる日を別々に数えるので、大きめに出る。判定には「週を単位」を使う。順位相関は、1位にしたものほど上がれば＋。")
    rep.h("機械的な決め方との比較（上位半分 − 候補の全部、週を単位）")
    rows = [["Claude"] + [cell(results[h]["claude"]["top_half"]["week"]) for h in tech_v1.HOLDS]]
    rows += [[text] + [cell(results[h]["mech"][how]["top_half"]["week"]) for h in tech_v1.HOLDS] for how, text in MECH.items()]
    rep.table(["順位のつけ方"] + [f"{h}営業日" for h in tech_v1.HOLDS], rows)
    rep.h("ふるいそのものの成績（候補の全部 − 対象の全銘柄の平均）")
    rep.table(["保有", "週を単位", "日を単位"], [[f"{h}営業日", cell(results[h]["claude"]["screen"]["week"]), cell(results[h]["claude"]["screen"]["day"])]
                                               for h in tech_v1.HOLDS])
    rep.p("これは選ぶ力ではなく、「条件に当たった銘柄をそのまま全部買ったら、全銘柄の平均と比べてどうだったか」。")
    rep.h("見立てごと（20営業日。候補の全部の平均との差）")
    bv = results[20]["claude"]["by_view"]
    rep.table(["見立て", "件数", "平均", "t値（件数を単位。参考）"], [[v, s["n"], lab.pct(s["mean"]), lab.num(s["t"])] for v, s in bv.items()])
    rep.h("月ごと（上位半分 − 候補の全部、20営業日、日の平均）")
    months = {}
    for b, r in zip(results[20]["base"], results[20]["claude"]["days"]):
        if r.get("top_half") is not None:
            months.setdefault(b["month"], []).append(r["top_half"])
    rep.table(["月", "日の数", "平均"], [[m, len(v), lab.pct(sum(v) / len(v))] for m, v in sorted(months.items())])
    d20 = results[20]["claude"]["days"]
    scored = [r for r in d20 if r.get("top_half") is not None]
    rep.h("件数")
    rep.bullets([f"判断した日：{len(keys)}。うち、20営業日の結果が出そろって採点できた日：{len(scored)}（5営業日：{len([r for r in results[5]['claude']['days'] if r.get('top_half') is not None])}）。",
                 f"候補の数（採点できた日の平均）：{sum(r['n'] for r in scored) / max(1, len(scored)):.1f} 件。買うとした数の平均：{sum(r['k'] for r in scored) / max(1, len(scored)):.1f} 件。"
                 f"買いが0件の日：{sum(1 for r in scored if r['k'] == 0)}。",
                 f"判断した Claude：{judged.get('judge', {}).get('model', '–')}、{judged.get('judge', {}).get('sessions', '–')} セッション。"])
    rep.limit("期間は半年たらずで、1つの相場だけ。この期間に効いた（効かなかった）ことが、ほかの時期にも当てはまるとは限らない。")
    rep.limit("判断の材料は株価と出来高だけ。実際の運用で使う、開示やニュースを読む判断は試していない。")
    rep.limit("Claude の知識の境目（2026年6月）は、きっちりした線ではない。銘柄名と日付を隠したので、覚えている値動きを使う余地は小さいが、ゼロとは言い切れない。")
    rep.limit("判断は1回きり（同じ材料でもう1度判断させると、答えは少し変わる）。この期間は、同じ決まりではもう使えない。")
    rep.limit("対象は現在の大型株（生き残りの偏り）。選ぶ力は候補どうしの差なので、この偏りの影響は小さい。")
    path = rep.save(out_dir=str(out))
    print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
