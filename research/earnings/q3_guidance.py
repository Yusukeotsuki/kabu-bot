"""研究006。営業利益のみ。3Q短信からの予測を評価する。Python 3.10+、標準ライブラリのみ。"""
import csv
from pathlib import Path
from statistics import median


def read():
    series = {}
    with Path(__file__).with_suffix(".csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            code = row["code"]
            year = int(row["march"])
            years = series.setdefault(code, {})
            data = tuple(int(row[k]) for k in ("ytd", "company", "actual"))
            if year in years or min(data) <= 0 or not all(row[k] for k in ("q3_url", "fy_url")):
                raise ValueError((code, year))
            years[year] = data
    if set(series) != {"6954", "8035"} or any(set(d) != set(range(2016, 2027)) for d in series.values()):
        raise ValueError("入力の不足または対象外の行")
    return series


def predict(years, year):
    ytd, guidance = years[year][:2]
    prev_ytd, _, prev = years[year - 1]
    ratios = [years[t][2] / years[t][1] for t in range(year - 3, year)]
    return dict(company=guidance, bias3=guidance * median(ratios),
                naive=ytd * prev / prev_ytd, prior=prev)


def evaluate(series):
    return [(code, y, predict(data, y), data[y][2])
            for code, data in series.items() for y in range(2020, 2027)]


def summarize(rows):
    summary = {}
    for method in rows[0][2]:
        points = [(p[method], p["company"], a) for _, _, p, a in rows]
        calls = [(x > g) == (a > g) for x, g, a in points if x != g and a != g]
        summary[method] = dict(
            mape50=median(abs(x-a) / a for x, g, a in points),
            wape=sum(abs(x-a) for x, g, a in points) / sum(a for _, _, a in points),
            wins=sum(abs(x-a) < abs(g-a) for x, g, a in points),
            ties=sum(abs(x-a) == abs(g-a) for x, g, a in points),
            hits=sum(calls), n=len(calls))
    return summary


def main():
    rows = evaluate(read())
    print("code year company actual bias3 naive prior")
    for code, year, p, a in rows:
        print(code, year, p["company"], a, *(round(p[k], 2) for k in ("bias3", "naive", "prior")))
    gates = []
    for group in ("all", "6954", "8035"):
        part = [r for r in rows if group == "all" or r[0] == group]
        calls = [a > p["company"] for _, _, p, a in part if a != p["company"]]
        print(group, "n", len(part), "always up", sum(calls), "/", len(calls))
        stats = summarize(part)
        for name, s in stats.items():
            print(f"{name:8s} MdAPE {s['mape50']:.3%} WAPE {s['wape']:.3%} "
                  f"wins vs G {s['wins']} ties {s['ties']} direction {s['hits']}/{s['n']}")
        gates.append(stats["bias3"]["mape50"] < stats["company"]["mape50"])
        if group == "all":
            gates.append(stats["bias3"]["mape50"] < stats["naive"]["mape50"])
    print("expand:", all(gates))


if __name__ == "__main__":
    main()
