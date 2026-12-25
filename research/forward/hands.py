"""ロボットの手に関わる5社の、紙の上の記録を採点する。決まりは hands.json（2026-12-28 の取引の前に固定）。注文はしない。

    tools/lab.sh research/forward/hands.py
"""
import json
from pathlib import Path

import pandas as pd
import yfinance as yf

HERE = Path(__file__).resolve().parent


def result(d, entry, look, cost):
    """1銘柄。d：Open、Close、Dividends（分割は調整ずみ、配当は未調整）。取れない値は None（埋めない）。"""
    entry, day = pd.Timestamp(entry), pd.Timestamp(look["date"])
    col = "Open" if look["at"] == "open" else "Close"
    if entry not in d.index or day not in d.index or pd.isna(d.at[entry, "Open"]) or pd.isna(d.at[day, col]):
        return None
    paid = d.loc[(d.index > entry) & (d.index <= day), "Dividends"].sum()            # 権利落ちの日が、買った日より後のぶん
    return (d.at[day, col] * (1 - cost) + paid) / (d.at[entry, "Open"] * (1 + cost)) - 1


def main():
    c = json.loads((HERE / "hands.json").read_text(encoding="utf-8"))
    uni = [str(x) + ".T" for x in pd.read_csv(HERE.parents[1] / "universe.csv", dtype=str)["code"]]
    mine = [k + ".T" for k in c["codes"]]
    d = yf.download(sorted({*uni, *mine, c["benchmark"], c["check"]}), start="2026-12-01", auto_adjust=False, actions=True, progress=False, group_by="ticker")
    one = {t: d[t].dropna(how="all") for t in d.columns.get_level_values(0).unique()}
    last = one[c["benchmark"]]["Close"].dropna().index[-1]
    pct = lambda x: "取れない" if x is None else f"{x:+.1%}"
    L = [f"# {c['title']}", "", f"決まりは `hands.json`（{c['decided']} に固定）。株価は Yahoo Finance、{last.date()} まで。往復0.40%を引き、配当を足した。", "", f"- {c['rule']}", f"- 予想（始める前）：ミネベアミツミ＝{c['forecast']['ミネベアミツミ']}。5社の平均＝{c['forecast']['5社の平均']}。", f"- 持ち主の予想（始める前）：「{c['forecast_owner']['言葉']}」。受け取り方：{c['forecast_owner']['Claude の受け取り方']}。", f"- {c['limits']}", ""]
    if last < pd.Timestamp(c["entry"]):
        L += [f"まだ始まっていない（買ったことにする日は {c['entry']} の始値）。参考：{last.date()} の終値", "", "| 銘柄 | 終値 |", "|---|---|"]
        L += [f"| {n}（{k}） | {one[k + '.T']['Close'].dropna().iloc[-1]:,.1f}円 |" for k, n in c["codes"].items()]
    else:
        looks = [x for x in c["looks"] if pd.Timestamp(x["date"]) <= last]
        if last > pd.Timestamp(c["entry"]) or not looks:
            looks = looks + [dict(name="いまのところ", date=str(last.date()), at="close")]
        f = lambda t, x: result(one[t], c["entry"], x, c["cost_one_way"]) if t in one else None
        L += ["| 銘柄 | 買った値段（始値） | " + " | ".join(f"{x['name']}（{x['date'][5:]}）" for x in looks) + " |", "|---" * (2 + len(looks)) + "|"]
        E = pd.Timestamp(c["entry"])
        buy = lambda t: f"{one[t].at[E, 'Open']:,.1f}円" if t in one and E in one[t].index else "取れない"
        L += [f"| {n}（{k}） | {buy(k + '.T')} | " + " | ".join(pct(f(k + ".T", x)) for x in looks) + " |" for k, n in c["codes"].items()]

        def mean(ts):
            out = []
            for x in looks:
                v = [r for r in (f(t, x) for t in ts) if r is not None]
                out.append((sum(v) / len(v), len(v)) if v else (None, 0))
            return out
        L.append("| **5社の平均** | | " + " | ".join(f"{pct(a)}（{n}社）" for a, n in mean(mine)) + " |")
        L.append(f"| 1305（TOPIX連動） | {buy(c['benchmark'])} | " + " | ".join(pct(f(c["benchmark"], x)) for x in looks) + " |")
        L.append(f"| 1308（1305の点検用） | {buy(c['check'])} | " + " | ".join(pct(f(c["check"], x)) for x in looks) + " |")
        L.append("| いまの対象の全銘柄の平均 | | " + " | ".join(f"{pct(a)}（{n}社）" for a, n in mean(uni)) + " |")
    (HERE / "hands.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
