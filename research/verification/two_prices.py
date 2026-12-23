"""同じものに値段が2つある場所（提案015）。決まりは research/proposals/015-two-prices.md（結果を見る前に固定）。

    tools/lab.sh research/verification/two_prices.py -- dev        2019年まで。12通りを全部出す
    tools/lab.sh research/verification/two_prices.py -- confirm    合格した条件（PASSED）だけを、2020年以降で1回だけ

株価のほかに、ドル円（JPY=X）の始値を Yahoo Finance から取る。
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

GROUPS = {"TOPIX": ["1306", "1305", "1308", "1348", "1473", "1475", "2557"],
          "日経平均": ["1321", "1320", "1330", "1329", "1346", "1369", "1397", "1578", "2525"]}
ABROAD = {"1557": "^GSPC", "1547": "^GSPC", "1655": "^GSPC", "2558": "^GSPC", "1545": "^NDX", "1546": "^DJI"}
METALS = [("1540", "1326"), ("1541", "1674"), ("1542", "1673"), ("1543", "1675")]
ROUND, MIN_TURNOVER, HOLDOUT, RECENT = 0.004, 1e7, pd.Timestamp("2020-01-01"), pd.Timestamp("2012-01-01")
PASSED = ()          # dev で合格した条件の名前。2020年以降を見る前に書く


def gap(value: pd.Series, days: int) -> pd.Series:
    """ずれ。その前 days 日の中央値から、どれだけ離れているか（きょうは物差しに入れない）。"""
    return value - value.rolling(days, min_periods=days * 3 // 4).median().shift(1)


def pick(flag: pd.Series, hold: int) -> np.ndarray:
    """合図の日。前の取引が終わるまで、次を始めない。"""
    out, free = [], -1
    for i in np.where(flag.to_numpy(dtype=bool))[0]:
        if i >= free:
            out.append(i)
            free = i + max(hold, 1)
    return np.array(out, dtype=int)


def liquid(C, V):
    v = V.reindex_like(C).fillna(0)
    return (v > 0) & ((C * v).rolling(20, min_periods=15).median() >= MIN_TURNOVER)


def rows(name, code, idx, days, mine, other, seen=None):
    d = pd.DataFrame({"rule": name, "code": code, "day": days[idx], "raw": mine[idx], "ex": mine[idx] - other[idx] - ROUND})
    d["seen"] = np.nan if seen is None else seen[idx]
    return d.dropna(subset=["raw", "ex"])


def same_index(O, C, V):
    out, ok = [], liquid(C, V)
    for members in GROUPS.values():
        m = [c for c in members if c in C]
        if len(m) < 3 or m[0] != members[0]:
            continue
        L = np.log(C[m])
        # 値段の単位が違うので、それぞれ自分の20日の中央値で割ってから比べる
        own = L - L.rolling(20, min_periods=15).median().shift(1)
        dev = own.sub(own.where(ok[m]).median(axis=1), axis=0).where(ok[m].sum(axis=1) >= 3)
        lead = m[0]
        for c in m[1:]:
            for hold in (1, 5):
                f = lambda X, k: X.shift(-k)
                mine = (f(O[c], 1 + hold) / f(O[c], 1) - 1).to_numpy()
                ref = (f(O[lead], 1 + hold) / f(O[lead], 1) - 1).to_numpy()
                seen = ((f(O[c], 1 + hold) / C[c]) - (f(O[lead], 1 + hold) / C[lead])).to_numpy() - ROUND
                for th in (0.005, 0.01):
                    out.append(rows(f"4 同じ指数 {th:.1%} {hold}日", c, pick((dev[c] <= -th) & ok[c], hold), C.index, mine, ref, seen))
    return out


def fair_open(days, us: pd.Series, fx_open: pd.Series) -> pd.Series:
    """その朝の物差し。前の暦日までに終わった米国の終値 × その日のドル円の始値（ロンドン0時＝日本の朝）。"""
    us, fx = us.dropna(), fx_open.dropna()
    k = us.index.searchsorted(days, side="left") - 1
    last = pd.Series(np.where(k >= 0, us.to_numpy()[np.maximum(k, 0)], np.nan), index=days)
    age = (days - us.index[np.maximum(k, 0)]).days
    return (last * fx.reindex(days)).where(age <= 5)


def abroad(O, C, V, US, FX):
    out, ok = [], liquid(C, V).shift(1, fill_value=False)       # 朝に分かっているのは、前の日までの売買代金
    for c, ix in ABROAD.items():
        if c not in C:
            continue
        days = C.index[C[c].notna() & O[c].notna()]
        o, cl, fair = O[c].reindex(days), C[c].reindex(days), fair_open(days, US[ix], FX)
        dev = gap(np.log(o / fair), 20)
        day = cl / o - 1
        for th in (0.005, 0.01):
            flag = (dev <= -th) & ok[c].reindex(days)
            usual = day.rolling(250, min_periods=60).mean().shift(1)
            out.append(rows(f"5 海外株の朝 {th:.1%} 終値まで", c, pick(flag, 1), days, day.to_numpy(), usual.to_numpy()))
            nxt, ref = o.shift(-1) / o - 1, fair.shift(-1) / fair - 1
            out.append(rows(f"5 海外株の朝 {th:.1%} 翌朝まで", c, pick(flag, 1), days, nxt.to_numpy(), ref.to_numpy()))
    return out


def metals(O, C, V):
    out, ok = [], liquid(C, V)
    for a, b in METALS:
        if a not in C or b not in C:
            continue
        dev = gap(np.log(C[a] / C[b]), 120)
        good = ok[a] & ok[b]
        for th in (0.01, 0.02):
            for hold in (5, 20):
                r = {x: (O[x].shift(-1 - hold) / O[x].shift(-1) - 1) for x in (a, b)}
                s = {x: O[x].shift(-1 - hold) / C[x] - 1 for x in (a, b)}
                cheap_a = dev <= -th
                mine, other = r[a].where(cheap_a, r[b]), r[b].where(cheap_a, r[a])
                seen = s[a].where(cheap_a, s[b]) - s[b].where(cheap_a, s[a]) - ROUND
                out.append(rows(f"6 金属 {th:.0%} {hold}日", f"{a}/{b}", pick((dev.abs() >= th) & good, hold), C.index,
                                mine.to_numpy(), other.to_numpy(), seen.to_numpy()))
    return out


def monthly(d, col="ex"):
    m = d.groupby(d.day.dt.to_period("M"))[col].mean().dropna()
    t = m.mean() / m.std(ddof=1) * len(m) ** 0.5 if len(m) >= 3 and m.std(ddof=1) > 0 else np.nan
    return len(m), m.mean() if len(m) else np.nan, t


def judge(d) -> bool:
    n, mean, t = monthly(d)
    late = monthly(d[d.day >= RECENT])[1]
    return bool(n >= 20 and mean > 0 and t >= 3 and late > 0)


def load():
    import yfinance as yf

    from kabu import data, research
    codes = [c for m in GROUPS.values() for c in m] + list(ABROAD) + [c for p in METALS for c in p] + ["2516"]
    with tempfile.TemporaryDirectory() as tmp:
        meta = research.fetch(codes + sorted(set(ABROAD.values())), "2004-01-01", tmp)
        frames, _ = research.load(tmp)
    px = {f: frames[f].where(frames[f] > 0) for f in ("Open", "Close")}
    # 異常値の決まりは、ほかの研究と同じ（元に戻らない切れ目より前は使わない）
    clean, issues = research.assets({**frames, **px}, None)
    cal = pd.DatetimeIndex(sorted(set().union(*[clean[c].index for c in codes if c in clean])))
    O = pd.DataFrame({c: clean[c].o for c in codes if c in clean}).reindex(cal)
    C = pd.DataFrame({c: clean[c].c for c in codes if c in clean}).reindex(cal)
    V = frames["Volume"].reindex(index=cal, columns=C.columns)
    US = {ix: px["Close"][ix] for ix in set(ABROAD.values())}
    fx = yf.download("JPY=X", start="2004-01-01", progress=False, auto_adjust=True)
    fx = data._clean(fx["Open"].copy() if isinstance(fx["Open"], pd.DataFrame) else fx[["Open"]].copy()).iloc[:, 0]
    return O, C, V, US, fx, meta, issues


def table(d, names):
    p = lambda x: "–" if x != x else f"{x * 100:+.2f}%"
    q = lambda x: "–" if x != x else f"{x:.2f}"
    L = ["| 条件 | 回数 | 月の数 | 損益そのもの | 費用込みの差 | t値 | 2012年〜（t値） | 参考：合図の値段で買えた場合 | 判定 |", "|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        g = d[d.rule == n]
        k, m, t = monthly(g)
        _, m2, t2 = monthly(g[g.day >= RECENT])
        L.append(f"| {n} | {len(g)} | {k} | {p(monthly(g, 'raw')[1])} | {p(m)} | {q(t)} | {p(m2)}（{q(t2)}） | {p(monthly(g, 'seen')[1])} | {'合格' if judge(g) else '不合格'} |")
    return L


def main(mode):
    O, C, V, US, fx, meta, issues = load()
    lo, hi = (None, HOLDOUT) if mode == "dev" else (HOLDOUT, None)
    d = pd.concat(same_index(O, C, V) + abroad(O, C, V, US, fx) + metals(O, C, V), ignore_index=True)
    names = [n for n in dict.fromkeys(d.rule)] if mode == "dev" else list(PASSED)
    if not names:
        sys.exit("合格した条件がないので、2020年以降は見ません")
    # 売る日が2019年に収まるものだけ（20営業日＝約30日）
    d = d[d.day < hi - pd.Timedelta(days=35)] if hi is not None else d[d.day >= lo]
    L = [f"# 同じものに値段が2つある場所（提案015、{'2019年まで' if mode == 'dev' else '2020年以降'}）", "",
         f"Claude、{pd.Timestamp.now(tz='Asia/Tokyo').date()}。株価は Yahoo Finance（{meta['fetched_on']} 取得）。過去の動きであり、将来を保証しない。売買はしていない。",
         "平均と t値は、月ごとの平均から。費用は往復0.40%。決まりは `research/proposals/015-two-prices.md`。", ""] + table(d, names)
    L += ["", "## 銘柄ごと（費用込みの差、回数）", "", "| 条件 | 内訳 |", "|---|---|"]
    for n in names:
        g = d[d.rule == n].groupby("code").ex.agg(["mean", "count"])
        L.append(f"| {n} | " + "、".join(f"{c} {r['mean'] * 100:+.2f}%（{int(r['count'])}）" for c, r in g.iterrows()) + " |")
    ok = liquid(C, V)
    L += ["", "## 使えた期間（売買代金の条件を満たした日。2019年まで）", "", "| 銘柄 | 最初の日 | 日数 |", "|---|---|---|"]
    for c in C:
        s = ok[c][ok.index < HOLDOUT]
        if c != "2516":
            L.append(f"| {c} | {s[s].index[0].date() if s.any() else 'なし'} | {int(s.sum())} |")
    L += ["", f"取得できなかった銘柄：{'、'.join(meta['missing']) or 'なし'}。切れ目より前を使わなかった銘柄：{issues['trimmed'] or 'なし'}"]
    if mode == "dev" and "2516" in C:
        m = C["2516"].dropna()
        m = m.groupby(m.index.to_period("M")).last()
        r = (m / m.shift(1) - 1)["2024-02":"2026-11"]
        L += ["", "## 2516（グロース250のETF）の月ごとの騰落", "", "F-043 の続きに使う（もう見た期間。判定には使わない）。", "",
              "、".join(f"{k} {v * 100:+.3f}%" for k, v in r.items())]
    out = Path("research/verification") / f"{pd.Timestamp.now(tz='Asia/Tokyo').date()}-two-prices-{mode}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("dev", "confirm") else sys.exit("dev か confirm"))
