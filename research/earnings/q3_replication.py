"""研究006の別業種の追試。2社で固定した予測式と採点を呼ぶ。"""
import csv
from pathlib import Path

from research.earnings.q3_guidance import evaluate, predict, summarize


def sample():
    data = {}
    with Path(__file__).with_suffix(".csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            year = int(row["march"])
            vals = tuple(int(row[k]) for k in ("ytd", "company", "actual"))
            if (row["code"] != "7974" or year in data or min(vals) <= 0
                    or not row["q3_url"] or not row["fy_url"]):
                raise ValueError("入力不備。判定を保留")
            data[year] = vals
    if set(data) != set(range(2017, 2027)):
        raise ValueError("対象の期が不一致。判定を保留")
    for year in range(2020, 2027):
        masked = {y: v for y, v in data.items() if y < year}
        masked[year] = (*data[year][:2], None)
        if predict(masked, year) != predict(data, year):
            raise ValueError("先読み")
    return evaluate({"7974": data})


if __name__ == "__main__":
    rows = sample()
    print("7974 year company actual bias3 naive")
    for code, y, p, a in rows:
        print(code, y, p["company"], a, round(p["bias3"], 2), round(p["naive"], 2))
    up = [a > p["company"] for _, _, p, a in rows if a != p["company"]]
    print("always up", sum(up), "/", len(up))
    stats = summarize(rows)
    for name, s in stats.items():
        print(f"{name:8s} MdAPE {s['mape50']:.3%} WAPE {s['wape']:.3%} "
              f"wins vs G {s['wins']} ties {s['ties']} direction {s['hits']}/{s['n']}")
    print("replicated:", all(stats["bias3"]["mape50"] < stats[m]["mape50"]
                             for m in ("company", "naive")))
