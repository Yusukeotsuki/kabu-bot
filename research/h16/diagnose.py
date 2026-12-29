"""事後診断。python -m research.h16.diagnose INPUT.json MONTH.json"""
import sys
import json
from statistics import mean
from research.h16.check import signal, hold, fmt


def monthly(s, m, year):
    # Compare opens within the same split basis. Refuse inconsistent snapshots.
    jan = s["p"][str(year+1)][0]
    a = [m.get(f"{year-1999:02}{i:02}") for i in range(1,13)]
    if not all(a) or abs(a[0][0]/jan - 1) > .002:
        return
    peak, dd = jan, 0
    for _, close in a:
        peak = max(peak, close)
        dd = min(dd, close/peak-1)
    return [100*(a[i][0]/jan-1) for i in (3,6)] + [100*dd]


def run(data, months):
    print("\n## 事後診断（主判定には使わない）\n")
    print("各群の1年保有価格変化、1月始値から4月・7月始値までの変化、各銘柄の年内月末最大下落率の平均（%）。1月始値もピークに含める。")
    print("月足は12か月分そろい、年足と1月始値の差が0.2%以内のもの。年単位の等加重。\n")
    print("|判定年|群|年足数|1年|月足数|3か月|6か月|月末下落|")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for name in ["AB","適格","1306","AB減益","ABその他"]:
        rows = []
        for y in range(2020,2025):
            ret, mos = [], []
            for c,s in data.items():
                f = signal(s,y)
                if name == "1306":
                    if c != "1306":
                        continue
                elif not f or (name != "適格" and not f["AB"]):
                    continue
                if name in ("AB減益","ABその他"):
                    if (s["e"][str(y)] < s["e"][str(y-1)]) != (name=="AB減益"):
                        continue
                ret.append(hold(s,y,1))
                x = monthly(s,months.get(c,{}),y)
                if x:
                    mos.append(x)
            if not ret:
                continue
            values = [mean(ret)] + ([mean(v) for v in zip(*mos)] if mos else [None]*3)
            rows.append(values)
            print(f"|{y}|{name}|{len(ret)}|{fmt(values[0])}|{len(mos)}|"+"|".join(map(fmt,values[1:]))+"|")
        av = [fmt(mean(v)) if None not in v else "—" for v in zip(*rows)]
        print(f"|平均|{name}|{len(rows)}年|{av[0]}| |"+"|".join(av[1:])+"|")
    print("\n## 選定の照合用（主条件）\n")
    for y in range(2018,2025):
        print("-",y," ".join(c for c,s in data.items() if (signal(s,y) or {}).get("AB")))


if __name__ == "__main__":
    with open(sys.argv[1]) as a, open(sys.argv[2]) as b:
        run(json.load(a),json.load(b))
