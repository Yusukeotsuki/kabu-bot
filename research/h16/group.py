"""事後診断の少数例。python -m research.h16.group INPUT.json"""
import sys
import json
from statistics import mean
from research.h16.check import signal, hold, COST

GROUPS = {"銀行例":"8306 8308 8316 8411", "半導体装置例":"6146 7735 8035 6857",
          "商社例":"8001 8002 8031 8053 8058", "輸送機器例":"7201 7203 7267 7269 7270"}


def run(data):
    print("\n## 業種の例（事後抽出、業種全体ではない）\n")
    print("2020〜24年末。主条件が出た年だけで年等加重、価格変化%。銘柄の重複あり。\n")
    print("|分類・候補|適格延べ数|該当延べ数|該当年数|保有|売却差|全体平均|1306|")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for label, codes in GROUPS.items():
        rows, n, k = [], 0, 0
        for y in range(2020,2025):
            valid = [c for c in codes.split() if signal(data[c],y)]
            a = [hold(data[c],y,1) for c in valid if signal(data[c],y)["AB"]]
            n += len(valid)
            k += len(a)
            if a:
                both = [hold(s,y,1) for c,s in data.items() if c!="1306"]
                rows.append([mean(a),-200*COST/(1+COST)-mean(a),
                             mean(x for x in both if x is not None), hold(data["1306"],y,1)])
        av = "|".join(f"{mean(v):+.2f}" for v in zip(*rows)) if rows else "—|—|—|—"
        print(f"|{label} {codes}|{n}|{k}|{len(rows)}|{av}|")


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        run(json.load(f))
