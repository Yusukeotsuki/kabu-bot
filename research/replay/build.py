"""目隠しの再現 tech-v1：判断する側に渡す材料を作る（その後の値動きは、ここでは一切出さない）

書いた人：Claude、2026-12-19

## 問い
テクニカルの条件に当たった銘柄の中から、Claude は「その後に上がるもの」を選べるか。

## 結果を見る前に決めたこと
`research/replay/tech-v1/README.md` に全文。要点：
- 期間は 2026-07-01 から（Claude の知識より後）。対象は、もとからの122銘柄。条件は `screen.SIGNALS`。候補は1日に8件まで（ハッシュの順）。
- 判断する側には、銘柄名・日付・値段を隠した材料だけを渡す。日の順番も隠す。
- このスクリプトは、材料と、対応表の指紋だけを残す。その後の値動きは計算しても出力しない。採点は、判断をコミットしたあとに `score.py` で1回だけ。

    tools/lab.sh research/replay/build.py
"""

import json
from collections import Counter

from kabu import lab
from kabu.runner import load_config, settled_cutoff
from research.replay import screen, tech_v1


def main():
    panel = lab.load(load_config(), cutoff=settled_cutoff())
    prep = tech_v1.prepare(panel)
    mapping, packets = prep["mapping"], prep["packets"]
    keys = tech_v1.judged_keys(mapping)
    out = tech_v1.OUT
    (out / "packets").mkdir(parents=True, exist_ok=True)
    batches = [keys[i:i + tech_v1.BATCH] for i in range(0, len(keys), tech_v1.BATCH)]
    for n, batch in enumerate(batches, start=1):
        lines = [f"# 材料 {tech_v1.NAME} b{n:02d}（{len(batch)}日ぶん）", "",
                 "読み方は JUDGE.md。銘柄名・日付・値段は隠してある。日の並びは、時間の順ではない。", ""]
        for key in batch:
            lines += screen.render_day(key, packets[key]["market"], packets[key]["cands"])
        (out / "packets" / f"b{n:02d}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    sizes = Counter(len(m["cands"]) for m in mapping.values())
    raw = Counter(len(h) for h in prep["hits"].values())
    sig = Counter(s for h in prep["hits"].values() for hit in h.values() for s in hit)
    info = {"name": tech_v1.NAME, "seed": tech_v1.SEED, "start": tech_v1.START, "first_day": str(prep["days"][0].date()),
            "last_day": str(prep["days"][-1].date()), "days": len(mapping), "judged_days": len(keys), "batches": len(batches),
            "candidates_judged": sum(len(mapping[k]["cands"]) for k in keys),
            "days_by_candidates_after_cap": {str(k): v for k, v in sorted(sizes.items())},
            "signals": {s: sig.get(s, 0) for s in screen.SIGNALS},
            "mean_fired_per_day": sum(k * v for k, v in raw.items()) / max(1, sum(raw.values())),
            "universe": len(prep["codes"]), "prices_until": str(panel.closes.index[-1].date()),
            "fetched_on": panel.meta.get("fetched_on"), "mapping_sha256": screen.commitment(mapping)}
    (out / "commitment.json").write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=1))
    print("材料を書いた：", ", ".join(f"b{n:02d}" for n in range(1, len(batches) + 1)))


if __name__ == "__main__":
    main()
