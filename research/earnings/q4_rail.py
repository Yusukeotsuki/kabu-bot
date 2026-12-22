"""研究007の鉄道追試と事後の誤差分解。単位は百万円。"""
import csv
from fractions import Fraction as F
from pathlib import Path

from research.earnings import q4_auto as auto

RAIL = ("9020", "9021", "9022")


def read():
    data = {}
    with Path(__file__).with_suffix(".csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = row["code"], int(row["fy"])
            if key in data or not row["q3_url"] or not row["fy_url"]:
                raise ValueError(key)
            for k in ("sales9", "op9", "sales_plan", "op_plan", "sales_actual", "op_actual"):
                if key == ("9021", 2022) and k in ("sales_plan", "op_plan"):
                    if row[k]:
                        raise ValueError("レンジ予想を点にしない")
                    row[k] = None
                else:
                    row[k] = int(row[k])
            data[key] = row
    if set(data) != {(c, y) for c in RAIL for y in range(2021, 2027)}:
        raise ValueError("期間・対象不一致")
    return data


def evaluate(data):
    rows, excluded = [], []
    for code in RAIL:
        for year in auto.YEARS:
            now = data[code, year]
            known = {k: now[k] for k in ("standard", "sales9", "op9", "sales_plan", "op_plan")}
            if known["sales_plan"] is None or known["op_plan"] is None:
                excluded.append((code, year))
                continue
            result = auto.forecast(data[code, year-1], known)
            if result is None:
                excluded.append((code, year))
                continue
            rows.append(dict(code=code, year=year, **result, actual=now["op_actual"], size=now["sales_plan"]))
    return rows, excluded


def bridge(r, full):
    """実績を見た後だけ使う。計画→実績の差を、売上、営業利益率の順で分解。"""
    realized = full["sales_actual"] - full["sales9"]
    if realized <= 0:
        raise ValueError("4Q売上が非正")
    delta_sales = full["sales_actual"] - full["sales_plan"]
    effect_s = r["required"] * delta_sales
    margin = F(full["op_actual"] - full["op9"], realized)
    effect_m = (margin-r["required"]) * realized
    if effect_s+effect_m != r["actual"]-r["company"]:
        raise ValueError("差額不一致")
    return effect_s, effect_m


def diagnose(rows, data):
    print("code year type sales_effect margin_effect")
    for r in rows:
        if r["actual"] >= r["company"]:
            continue
        effects = bridge(r, data[r["code"], r["year"]])
        print(r["code"], r["year"], "TP" if r["seasonal"] < r["company"] else "FN",
              *(round(x) for x in effects))


def main():
    rail = read()
    rows, excluded = evaluate(rail)
    print("excluded", excluded)
    print("code year required estimated plan predicted actual")
    for r in rows:
        print(r["code"], r["year"], f"{float(r['required']):.2%}", f"{float(r['rate']):.2%}",
              r["company"], round(r["seasonal"]), r["actual"])
    print("subset method n TP FN FP TN balanced_accuracy median_error_bp wins ties")
    for method in ("seasonal", "flat", "company"):
        auto.describe("all", rows, method)
    for code in RAIL:
        auto.describe(code, [r for r in rows if r["code"] == code], "seasonal")
        auto.describe("omit"+code, [r for r in rows if r["code"] != code], "seasonal")
    for year in auto.YEARS:
        auto.describe(year, [r for r in rows if r["year"] == year], "seasonal")
    print("verdict", auto.verdict(rows))
    print("post hoc")
    cars = auto.read()
    diagnose(auto.evaluate(cars)[0], cars)
    diagnose(rows, rail)


if __name__ == "__main__":
    main()
