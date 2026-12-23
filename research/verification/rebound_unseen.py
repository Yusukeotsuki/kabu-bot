"""急落の戻りを、まだ見ていないデータ（米国の業種1926年〜、米国の大型株、利益の答え合わせ）で確かめる（提案012）

    tools/lab.sh research/verification/rebound_unseen.py -- check    データが取れるかだけを確かめる（成績は出さない）
    tools/lab.sh research/verification/rebound_unseen.py -- run      本番。1回だけ
データそのものは保存しない。残すのは、まとめた数字だけ。
"""
import importlib.util
import io
import sys
import time
import zipfile

import numpy as np
import pandas as pd
import requests

from kabu import lab

spec = importlib.util.spec_from_file_location("rebound", "research/verification/rebound.py")
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)
UA = {"User-Agent": "kabu-bot-research/1.0 (+https://github.com/Yusukeotsuki/kabu-bot)"}
FRENCH = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
LIST = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
DEPTH, RULE, COST = -0.15, "full60", 0.002


def french(name):
    """最初の表（時価総額の加重平均、日次、%）。-99.99 は「なし」。"""
    r = requests.get(FRENCH + name, headers=UA, timeout=120)
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    lines = z.read(z.namelist()[0]).decode("latin-1").splitlines()
    head = next(i for i, x in enumerate(lines) if x.startswith(",") and "," in x[1:])
    rows = []
    for x in lines[head + 1:]:
        c = [y.strip() for y in x.split(",")]
        if not (c[0].isdigit() and len(c[0]) == 8):
            break
        rows.append(c)
    d = pd.DataFrame(rows).set_index(0).astype(float)
    d.index, d.columns = pd.to_datetime(d.index), [x.strip() for x in lines[head].split(",")[1:]]
    return d.where(d > -99) / 100


def industries():
    r = french("49_Industry_Portfolios_daily_CSV.zip")
    f = french("F-F_Research_Data_Factors_daily_CSV.zip")
    m = (f["Mkt-RF"] + f["RF"]).reindex(r.index)
    C = (1 + r.fillna(0)).cumprod().where(r.notna())
    return C, C, (1 + m.fillna(0)).cumprod()                        # 始値がないので、終値で売買する


def stocks():
    import yfinance as yf
    names = pd.read_csv(io.StringIO(requests.get(LIST, headers=UA, timeout=60).text))
    col = "CIK" if "CIK" in names else None
    tick = [s.replace(".", "-") for s in names["Symbol"]]
    parts = {"Open": [], "Close": []}
    for i in range(0, len(tick), 50):
        d = yf.download(tick[i:i + 50] + ["^GSPC"], start="1994-01-01", auto_adjust=True, progress=False, group_by="column", threads=True)
        for k in parts:
            parts[k].append(d[k])
    out = {k: pd.concat(v, axis=1) for k, v in parts.items()}
    out = {k: v.loc[:, ~v.columns.duplicated()] for k, v in out.items()}
    C, O = out["Close"], out["Open"]
    m = C["^GSPC"]
    keep = [t for t in tick if t in C and C[t].notna().sum() > 300]
    C, O = C.loc[m.notna(), keep], O.loc[m.notna(), keep]
    C.index = O.index = pd.to_datetime(C.index).tz_localize(None)
    return C.where(C > 0), O.where((O > 0) & C.gt(0).to_numpy()), pd.Series(m[m.notna()].to_numpy(), index=C.index), dict(zip(tick, names[col])) if col else {}


def profits(cik):
    """年度の純利益 [(年度の終わり, 金額)]。最初に届け出た値。取れなければ None。"""
    for tag in ("NetIncomeLoss", "ProfitLoss"):
        r = requests.get(f"https://data.sec.gov/api/xbrl/companyconcept/CIK{int(cik):010d}/us-gaap/{tag}.json", headers=UA, timeout=30)
        time.sleep(0.15)
        if r.status_code == 404:
            continue
        if r.status_code != 200:
            return r.status_code
        d = pd.DataFrame(r.json()["units"].get("USD", []))
        if d.empty or "start" not in d:
            continue
        d["start"], d["end"] = pd.to_datetime(d["start"]), pd.to_datetime(d["end"])
        d = d[(d["end"] - d["start"]).dt.days.between(340, 380) & d["form"].isin(["10-K", "10-K/A"])].sort_values("filed").drop_duplicates("end")
        if len(d) >= 3:
            return d.sort_values("end")[["end", "val"]].reset_index(drop=True)
    return None


def affected(p, day):
    """急落の前と後の年度の純利益。1割以上減ったら True、減らなければ False、その間と判定できないものは None。"""
    if not isinstance(p, pd.DataFrame):
        return None
    a, b = p[p["end"] < day], p[p["end"] >= day + pd.Timedelta(days=180)]
    if a.empty or b.empty or (day - a["end"].iloc[-1]).days > 400 or (b["end"].iloc[0] - day).days > 560 or a["val"].iloc[-1] <= 0:
        return None
    k = b["val"].iloc[0] / a["val"].iloc[-1]
    return True if k <= 0.9 else False if k >= 1 else None


def play(C, O, M, start, end):
    """1つのデータと期間で、外と自社の原因の売買を作る。usual は、同じ時代に同じ日数だけ全体を持った平均。"""
    days, c, o = C.index, C.to_numpy(float), O.to_numpy(float)
    ev = [e for e in rb.events(c, o, M.to_numpy(float), DEPTH) if pd.Timestamp(start) <= days[e[0]] <= pd.Timestamp(end)]
    lo, hi = days.searchsorted(pd.Timestamp(start)), days.searchsorted(pd.Timestamp(end), "right")
    cache, rows = {}, []
    for e in ev:
        t = rb.trades(c, o, days, [e], "A", RULE, COST)
        if t.empty:
            continue
        n = int(t["held"].iloc[0])
        if n not in cache:
            x = o[lo + 1 + n:hi] / o[lo + 1:hi - n] - 1
            cache[n] = float(np.nanmean(np.where(np.isfinite(x), x, np.nan)))
        t["usual"], t["name"], t["tilt"] = cache[n], C.columns[e[1]], rb.tilt(c, M.to_numpy(float), e[0], e[1])
        a, b = M.iloc[e[0] + 1], M.iloc[min(e[0] + 1 + n, len(M) - 1)]
        t["adj"] = t["ex"] - t["tilt"] * (b / a - 1)
        rows.append(t)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["day", "cause", "ret", "ex", "usual", "name", "adj", "held"])


def q(t, x):
    return lab.stats(pd.Series(np.asarray(x, float)).groupby(pd.PeriodIndex(t["day"], freq="Q")).mean()) if len(t) else lab.stats([])


def welch(t, u):
    a, b = [x["ex"].groupby(pd.PeriodIndex(x["day"], freq="Q")).mean() for x in (t, u)]
    if len(a) < 3 or len(b) < 3:
        return None, None
    d = a.mean() - b.mean()
    return float(d), float(d / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))


def cell(s):
    return f"{lab.pct(s['mean'])}（{lab.num(s['t'])}）"


def ok(mean, t):
    return "合格" if mean is not None and t is not None and mean > 0 and t >= 2 else "不合格"


def main():
    mode = (sys.argv[1:] or ["check"])[0]
    ind = industries()
    C, O, M, cik = stocks()
    print(f"D1：{ind[0].shape[1]}業種、{ind[0].index[0].date()}〜{ind[0].index[-1].date()}、{len(ind[0])}日。抜けの割合 {ind[0].isna().mean().mean():.1%}")
    print(f"D2：{C.shape[1]}社、{C.index[0].date()}〜{C.index[-1].date()}。1995年末に株価のある会社 {int(C.loc[:'1995-12-31'].iloc[-1].notna().sum())}社。始値なし {(O.isna() & C.notna()).to_numpy().mean():.2%}")
    if mode == "check":
        got = [profits(cik[t]) for t in ("AAPL", "XOM", "JPM") if t in cik]
        print("D3：", [f"{len(p)}年度（{p['end'].iloc[0].date()}〜）" if isinstance(p, pd.DataFrame) else p for p in got])
        return
    sets = {"D1 米国の業種 1926〜2000年": play(*ind, "1927-07-01", "2000-12-31"), "D1 米国の業種 2001年〜": play(*ind, "2001-01-01", "2026-12-31"),
            "D2 米国の大型株 1995〜2000年": play(C, O, M, "1995-07-01", "2000-12-31"), "D2 米国の大型株 2001年〜": play(C, O, M, "2001-01-01", "2026-12-31")}
    all2 = pd.concat([sets["D2 米国の大型株 1995〜2000年"], sets["D2 米国の大型株 2001年〜"]], ignore_index=True)
    sets["D2 米国の大型株 全部"] = all2
    L = ["# 急落の戻りを、まだ見ていないデータで確かめる（提案012）", "", f"Claude、{lab._today()}。決まりは research/proposals/012-rebound-unseen.md（結果を見る前に固定）。**過去の動きであり、将来を保証しない。売買はしていない。**", "",
         "データ：Kenneth R. French Data Library（49業種、日次）、Yahoo Finance、U.S. SEC EDGAR。", "", "## 外の原因の急落（四半期ごとの平均。かっこ内はt値）", "",
         "| データ | 回数 | 四半期 | 損益そのもの | 同じ日数だけふだん持った平均 | A：その差 | B：同じ日に買った全体との差 | 反応の強さも引いた差 | 勝ち | 最悪 |", "|---|---|---|---|---|---|---|---|---|---|"]
    A = {}
    for k, t in sets.items():
        e = t[t["cause"] == "ext"]
        a, b = q(e, e["ret"] - e["usual"]), q(e, e["ex"])
        A[k] = (a, b)
        L.append(f"| {k} | {len(e)} | {b['n']} | {lab.pct(q(e, e['ret'])['mean'])} | {lab.pct(q(e, e['usual'])['mean'])} | {cell(a)} | {cell(b)} | {cell(q(e, e['adj']))} | {(e['ret'] > 0).mean() * 100:.0f}% | {lab.pct(e['ret'].min(), 0)} |" if len(e) else f"| {k} | 0 |" + " – |" * 8)
    L += ["", "## C：外の原因と、自社の原因（同じ日に買った全体との差）", "", "| データ | 外の回数 | 外 | 自社の回数 | 自社 | 外 − 自社 |", "|---|---|---|---|---|---|"]
    cc = {}
    for k, t in sets.items():
        e, w = t[t["cause"] == "ext"], t[t["cause"] == "own"]
        cc[k] = welch(e, w)
        L.append(f"| {k} | {len(e)} | {cell(q(e, e['ex']))} | {len(w)} | {cell(q(w, w['ex']))} | {lab.pct(cc[k][0])}（{lab.num(cc[k][1])}） |")
    e1 = sets["D1 米国の業種 1926〜2000年"]
    e1 = e1[e1["cause"] == "ext"]
    L += ["", "D1（1926〜2000年）の、10年ごとの1回あたりの損益（回数）：" + "、".join(f"{y}年代 {lab.pct(g['ret'].mean(), 1)}（{len(g)}、ふだん {lab.pct(g['usual'].mean(), 1)}）" for y, g in e1.groupby(e1["day"].dt.year // 10 * 10)), ""]

    e = all2[(all2["cause"] == "ext") & (all2["day"] >= "2009-06-01")].copy()
    book, fails = {}, 0
    for t in sorted(set(e["name"])):
        p = profits(cik[t]) if t in cik else None
        fails += isinstance(p, int)
        book[t] = p
    e["hurt"] = [affected(book[n], d) for n, d in zip(e["name"], e["day"])]
    kept, hurt = e[e["hurt"] == False], e[e["hurt"] == True]                       # noqa: E712
    per = pd.PeriodIndex(e["day"], freq="Q")
    diff, table = [], []
    for z, g in e.groupby(per):
        a, b = g[g["hurt"] == False]["ex"], g[g["hurt"] == True]["ex"]             # noqa: E712
        if len(a) >= 3 and len(b) >= 3:
            diff.append(a.mean() - b.mean())
            table.append(f"{z} {lab.pct(diff[-1], 1)}（{len(a)}対{len(b)}）")
    d = lab.stats(diff)
    L += ["## D：会社の利益に影響がなければ戻るか（あとからの答えで分ける。売買には使えない）", "",
          f"利益の年度の数字が取れた会社 {sum(isinstance(p, pd.DataFrame) for p in book.values())} / {len(book)}（取得を断られた会社 {fails}）。判定できた急落 {len(kept) + len(hurt)} / {len(e)}。", "",
          "| | 回数 | 損益そのもの | 全体との差 | 勝ち | 最悪 | 持った日数 |", "|---|---|---|---|---|---|---|"]
    for name, x in (("影響なし（利益が減らなかった）", kept), ("影響あり（1割以上減った）", hurt)):
        L.append(f"| {name} | {len(x)} | {lab.pct(x['ret'].mean())} | {lab.pct(x['ex'].mean())} | {(x['ret'] > 0).mean() * 100:.0f}% | {lab.pct(x['ret'].min(), 0)} | {x['held'].mean():.0f}日 |" if len(x) else f"| {name} | 0 |" + " – |" * 5)
    L += ["", f"同じ四半期の中での差（影響なし − 影響あり）：平均 {lab.pct(d['mean'])}、t値 {lab.num(d['t'])}、{d['n']}四半期。" + "、".join(table), ""]
    k1, k2 = "D1 米国の業種 1926〜2000年", "D2 米国の大型株 全部"
    L += ["## 判定（線は、結果を見る前に決めた）", "", "| 問い | 主に見るデータ | 結果 | 判定 |", "|---|---|---|---|",
          f"| A 戻るか | {k1} | {cell(A[k1][0])} | **{ok(A[k1][0]['mean'], A[k1][0]['t'])}** |", f"| B どれを買うか | {k1} | {cell(A[k1][1])} | **{ok(A[k1][1]['mean'], A[k1][1]['t'])}** |",
          f"| C 外か自社か | {k2} | {lab.pct(cc[k2][0])}（{lab.num(cc[k2][1])}） | **{ok(*cc[k2])}** |", f"| D 影響がなければ戻るか | D3 | {lab.pct(d['mean'])}（{lab.num(d['t'])}） | **{ok(d['mean'], d['t'])}** |", "",
          "## 限界", "", "- D2 は、いまの S&P500 の会社だけ。急落のあとに消えた会社、小さくなった会社が入っていないので、戻りは良く出る。", "- D1 は業種の平均で、個別株ではない。昔は売買できなかった。費用は仮の値。",
          "- D は、あとからの利益で分けている。人やAIが、その時点で見抜けることを示すものではない。", "- 1日で40%以上動いた値を含む急落は除いている（破綻に近い会社が抜けるので、良く出る向き）。", "- 急落は固まって来るので、四半期どうしも完全には独立でない。"]
    path = f"research/verification/{lab._today()}-rebound-unseen.md"
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
