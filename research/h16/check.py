"""H16 年末シグナル。python research/h16/check.py INPUT.json > result.md"""
import json
import sys
from statistics import mean, median

COST = .002
BANKS = {"8306", "8316"}


def signal(stock, year):
    # Only March fiscal-year EPS and December closes through the decision date.
    eps, close = [], []
    for y in range(year - 5, year + 1):
        e = stock["e"].get(str(y))
        p = stock["p"].get(str(y))
        if not e or e <= 0 or not p or p[1] <= 0:
            return None
        eps.append(e)
        close.append(p[1])
    pe = [p / e for p, e in zip(close, eps)]
    ratio = pe[-1] / median(pe[:-1])
    hot = ratio >= 1.10**3
    return dict(all=True, AB=hot,
                D=hot and eps[-1]/eps[-2] < eps[-2]/eps[-3],
                E=hot and close[-1] < close[-2],
                required=ratio**(1/3)-1)


def hold(stock, y, h):
    a, b = [stock["p"].get(str(v)) for v in (y+1, y+1+h)]
    if a and b and min(a[0], b[0]) > 0:
        return 100*(b[0]/a[0]-1)


def fmt(x):
    return "—" if x is None else f"{x:+.2f}"


def avg(xs):
    return mean(xs) if xs else None


def report(data):
    assert len(data) == 145 and "1306" in data
    stocks = {c: s for c, s in data.items() if c != "1306"}
    print("# H16 価格ベースの追試（%）")
    print("\n年は判定年。保有は継続、売却差は同じ株の買い直しまで。売却差が正なら売却有利。")
    print("件数は売却対象のうち評価可能数 / 判定数。全体は価格のある全銘柄。平均は年を等加重。")
    print("A/Bが主条件。DとEはその部分集合。下落・上昇は保有の符号別件数。配当・税は含まない。")
    cash = 100*((1-COST)/(1+COST)-1)
    for h in (1, 3):
        for key in ("AB", "D", "E", "AB除く2行"):
            print(f"\n## {key} ・{h}年\n")
            print("|年|件数|保有|売却差|下落/上昇|適格数|適格平均|全体数|全体平均|1306|")
            print("|---|" + "---:|"*9)
            for years in (range(2018, 2020), range(2020, 2026-h)):
                rows = []
                for y in years:
                    flags = {c: signal(s, y) for c, s in stocks.items()
                             if not (key.endswith("2行") and c in BANKS)}
                    valid = [c for c, f in flags.items() if f]
                    selected = [c for c in valid if flags[c][key[:2]]]
                    returns = {c: hold(s,y,h) for c,s in stocks.items()}
                    def sample(codes):
                        return [returns[c] for c in codes if returns[c] is not None]
                    a, b, d = map(sample, (selected, valid, stocks))
                    idx = hold(data["1306"],y,h)
                    diff = cash-mean(a) if a else None
                    down, up = sum(v<0 for v in a), sum(v>0 for v in a)
                    print(f"|{y}|{len(a)}/{len(selected)}|{fmt(avg(a))}|{fmt(diff)}|{down}/{up}|"
                          f"{len(b)}/{len(valid)}|{fmt(avg(b))}|{len(d)}|{fmt(avg(d))}|{fmt(idx)}|")
                    if a:
                        rows.append([mean(a),diff,avg(b),avg(d),idx])
                if rows:
                    vals = [fmt(avg(col)) if None not in col else "—" for col in zip(*rows)]
                    print("|平均|%d年|%s|%s| | |%s| |%s|%s|" % (len(rows),*vals))


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf8") as f:
        report(json.load(f))

