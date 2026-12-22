"""研究007。金額は百万円。標準ライブラリのみ。"""
import csv
from fractions import Fraction as F
from pathlib import Path
from statistics import median

CODES = ("7203", "7267", "7269", "7270")
YEARS = range(2022, 2027)


def read():
    data = {}
    with Path(__file__).with_suffix(".csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["code"], int(row["fy"]))
            if key in data or not row["q3_url"] or not row["fy_url"]:
                raise ValueError(key)
            for k in ("sales9", "op9", "sales_plan", "op_plan", "sales_actual", "op_actual"):
                row[k] = int(row[k])
            data[key] = row
    if set(data) != {(c, y) for c in CODES for y in range(2021, 2027)}:
        raise ValueError("対象または履歴の不足")
    return data


def forecast(prev, now):
    """当期は3Qの累計と通期予想だけで足りる。判定は丸める前に行う。"""
    if prev["standard"] != now["standard"]:
        return None
    left = now["sales_plan"] - now["sales9"]
    last = prev["sales_actual"] - prev["sales9"]
    if min(now["sales9"], prev["sales9"], left, last) <= 0:
        return None
    required = F(now["op_plan"] - now["op9"], left)
    flat = F(now["op9"], now["sales9"])
    shift = F(prev["op_actual"] - prev["op9"], last) - F(prev["op9"], prev["sales9"])
    return dict(required=required, rate=flat+shift, seasonal=now["op9"]+left*(flat+shift),
                flat=now["op9"]+left*flat, company=now["op_plan"])


def evaluate(data):
    rows, excluded = [], []
    for code in CODES:
        for year in YEARS:
            current = data[code, year]
            pred = forecast(data[code, year-1], current)
            if pred is None:
                excluded.append((code, year))
                continue
            rows.append(dict(code=code, year=year, **pred, actual=current["op_actual"],
                             size=current["sales_plan"]))
    return rows, excluded


def stats(rows, model):
    tp = fn = fp = tn = wins = ties = 0
    errors = []
    for r in rows:
        g, a, x = r["company"], r["actual"], r[model]
        tp += (a < g and x < g)
        fn += (a < g and x >= g)
        fp += (a >= g and x < g)
        tn += (a >= g and x >= g)
        wins += abs(x-a) < abs(g-a)
        ties += abs(x-a) == abs(g-a)
        errors.append(abs(x-a) / r["size"])
    ba = (tp/(tp+fn)+tn/(tn+fp))/2 if (tp+fn)*(tn+fp) else None
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, ba=ba, wins=wins, ties=ties,
                err=float(median(errors)) if errors else None)


def verdict(rows):
    s = stats(rows, "seasonal")
    if len(rows) < 15 or min(s["tp"]+s["fn"], s["tn"]+s["fp"]) < 4:
        return "insufficient"
    return "expand" if s["ba"] >= .6 and s["err"] < stats(rows, "company")["err"] else "stop"


def describe(tag, sample, model):
    s = stats(sample, model)
    ba = "-" if s["ba"] is None else f"{s['ba']:.1%}"
    err = "-" if s["err"] is None else f"{s['err']*10000:.2f}"
    print(tag, model, len(sample), s["tp"], s["fn"], s["fp"], s["tn"],
          ba, err, s["wins"], s["ties"])


def main():
    rows, excluded = evaluate(read())
    print("excluded", excluded)
    print("code FY required estimated OP_plan OP_pred OP_actual pred_miss actual_miss")
    for r in rows:
        g = r["company"]
        print(r["code"], r["year"], f"{float(r['required']):.2%}", f"{float(r['rate']):.2%}",
              g, round(r["seasonal"]), r["actual"], int(r["seasonal"] < g), int(r["actual"] < g))
    print("subset method n TP FN FP TN balanced_accuracy median_error_bp wins ties")
    for method in ("seasonal", "flat", "company"):
        describe("all", rows, method)
    for code in CODES:
        describe(code, [r for r in rows if r["code"] == code], "seasonal")
        describe("omit"+code, [r for r in rows if r["code"] != code], "seasonal")
    for year in YEARS:
        describe(year, [r for r in rows if r["year"] == year], "seasonal")
    print("verdict", verdict(rows))


if __name__ == "__main__":
    main()
