"""研究008。2027年3月期の中間開示から計算。単位は百万円。"""
import argparse
import csv
from datetime import date
from pathlib import Path
from statistics import median

from research.earnings import q4_auto, q4_rail
from research.earnings.q4_sensitivity import sensitivity


def inputs():
    historic = {**q4_auto.read(), **q4_rail.read()}
    result = {}
    with Path(__file__).with_suffix(".csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            c = row["code"]
            if c in result or not row["url"] or date.fromisoformat(row["date"]) > date(2026, 12, 23):
                raise ValueError(c)
            last = historic[c, 2026]
            # 研究007の9か月用のキーに、ここでは両年とも6か月の数値を渡す。
            prior = dict(standard=last["standard"], sales_actual=last["sales_actual"],
                         op_actual=last["op_actual"], sales9=int(row["prior_sales_h1"]),
                         op9=int(row["prior_op_h1"]))
            current = dict(standard=last["standard"], sales_plan=int(row["sales_plan"]),
                           op_plan=int(row["op_plan"]), sales9=int(row["sales_h1"]),
                           op9=int(row["op_h1"]))
            result[c] = prior, current
    if set(result) != set(q4_auto.CODES+q4_rail.RAIL):
        raise ValueError("対象7社の不一致")
    return result


def ev_scenario(prev, current):
    """ホンダ中間説明会資料 p.6、14。営業利益に含まれるEV損失のみ。百万円。"""
    last_full, last_h1, plan_full, this_h1 = 1453600, 223700, 520000, 484800
    a = dict(prev, op_actual=prev["op_actual"]+last_full, op9=prev["op9"]+last_h1)
    b = dict(current, op_plan=current["op_plan"]+plan_full, op9=current["op9"]+this_h1)
    m = q4_auto.forecast(a, b)
    return m["required"], m["rate"], m["seasonal"]-plan_full


def forecasts():
    return {c: q4_auto.forecast(*pair) for c, pair in inputs().items()}


def subaru_scenarios(prev, current):
    """前期の税前の営業損益2項目をいずれも下期と仮定。年次報告書注23、24。"""
    return {label: sensitivity(prev, current, amount)["adjusted"]
            for label, amount in (("loss_only", 120574), ("loss_and_reversal", 120574-38978))}


def score(outcomes):
    """全社そろった同一時点の値だけで照合。改定方向と実績の採点は別実行。"""
    estimates = forecasts()
    if set(estimates) != set(outcomes):
        raise ValueError("開示が揃うまで集計を保留")
    sample = inputs()
    for k in ("company", "flat", "seasonal"):
        err = [abs(float(p[k])-outcomes[c])/sample[c][1]["sales_plan"] for c, p in estimates.items()]
        print(k, "median_error_bp", round(10000*median(err), 2))
    for c, p in estimates.items():
        print(c, "prediction_minus_company", round(p["seasonal"]-p["company"]),
              "observed_minus_company", outcomes[c]-p["company"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--observations", type=Path, help="code,op,source のCSV。百万円")
    parser.add_argument("--stage", choices=("q3_guidance", "fy_initial"))
    args = parser.parse_args()
    if args.observations or args.stage:
        if not (args.observations and args.stage):
            parser.error("観測ファイルと区分を両方指定")
        observed = {}
        with args.observations.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["code"] in observed or not r["source"].startswith("https://"):
                    raise ValueError("重複または出典なし")
                observed[r["code"]] = int(r["op"])
        print(args.stage)
        score(observed)
        return
    print("code needed_H2 estimated_H2 company flat seasonal previous_H2_adjustment_to_tie")
    data = inputs()
    for code, (a, b) in data.items():
        m = q4_auto.forecast(a, b)
        print(code, f"{float(m['required']):.2%}", f"{float(m['rate']):.2%}",
              m["company"], round(m["flat"]), round(m["seasonal"]),
              round(sensitivity(a, b, 0)["break_even"]))
    needed, rate, op = ev_scenario(*data["7267"])
    print("Honda EV sensitivity only", f"{float(needed):.2%}", f"{float(rate):.2%}", round(op))
    for name, value in subaru_scenarios(*data["7270"]).items():
        print("Subaru sensitivity only", name, round(value))


if __name__ == "__main__":
    main()
