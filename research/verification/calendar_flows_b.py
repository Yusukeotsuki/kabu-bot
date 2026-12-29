"""日付が決まっている売買・その2（提案017：月初、月末の調整、長い休み、米国の休み）。
決まりは research/proposals/017-calendar-flows-b.md（株価を見る前に固定）。

    tools/lab.sh research/verification/calendar_flows_b.py -- calendar            営業日と休みの確認だけ（値動きは出さない）
    tools/lab.sh research/verification/calendar_flows_b.py -- dev                 2019年まで。13通りを全部出す
    tools/lab.sh research/verification/calendar_flows_b.py -- attack 18-1 21-3    合格・保留の条件だけの点検

2020年以降を見る機能は入れていない。株価は読み込む時に2019年末で切る。

時刻の数え方：i 番目の営業日の始値を 2i、終値を 2i+1 という「点」で表す。取引は点 a で入り、点 b で出る。
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

END, RECENT = pd.Timestamp("2019-12-31"), pd.Timestamp("2012-01-01")
COST, FUTURES_COST = 0.004, 0.001          # 往復
LONG, SPAN, MIN_BASE, MIN_NAMES = 4, 250, 60, 30
MONTH_MOVE, QUARTER_MOVE = 0.03, 0.05
NAMES = {"18-1": "月の変わり目（L2終値→F3終値）", "18-2": "月の初日（L1終値→F1終値）", "18-3": "月の初めの7日（L1終値→F7終値）",
         "19-1": "下げた月の月末・買い", "19-2": "上げた月の月末・売り", "19-3": "四半期末・動きと逆",
         "21-1": "長い休みの前3日・売り", "21-2": "休みをまたぐ1日・買い", "21-3": "休み明け5日目まで・買い",
         "22-1": "米国休み明けD：始値→終値", "22-2": "D：前日終値→終値", "22-3": "Dの終値→翌日の終値", "22-4": "Dに下げたあと3日・買い"}


# ---- 値動きを「点」に並べる ----

class Grid:
    """営業日ごとの「夜の間」と「日中」の値動きをつなげたもの。欠けている所をまたぐ取引は NaN にする。"""

    def __init__(self, night, day):
        step = np.empty(2 * len(night))
        step[0::2], step[1::2] = np.asarray(night, float), np.asarray(day, float)
        self.miss = np.cumsum(~np.isfinite(step))
        self.level = np.cumsum(np.log1p(np.where(np.isfinite(step), step, 0.0)))
        self.n = len(step)

    def ret(self, a, b):
        a, b = np.asarray(a), np.asarray(b)
        out = np.exp(self.level[b] - self.level[a]) - 1
        return np.where(self.miss[b] == self.miss[a], out, np.nan)


def average(df, trim=0.0):
    """銘柄の平均。trim を渡すと、その日の上下をその割合だけ除く。"""
    ok = df.notna().sum(axis=1) >= MIN_NAMES
    if trim:
        lo, hi = df.quantile(trim, axis=1), df.quantile(1 - trim, axis=1)
        df = df.where(df.ge(lo, axis=0) & df.le(hi, axis=0))
    return df.mean(axis=1).where(ok)


def stock_grid(O, C, trim=0.0):
    return Grid(average(O / C.shift(1) - 1, trim), average(C / O - 1, trim))


def index_grid(o, c, dividend):
    """日経平均。配当は、もとからの銘柄の平均の利回りを、権利落ちの日の朝に足す（近似）。"""
    return Grid(o / c.shift(1) - 1 + dividend, c / o - 1)


# ---- 暦 ----

# 東京の取引所が平日に休んだ日（月日）。Yahoo の行の有無は当てにならなかったので（提案017の追記1）、暦を別に持つ。
# exchange_calendars（XTKS）と jpholiday（祝日＋12/31〜1/3）の2つで作り、完全に一致することを確かめた（2026-12-24）。
CLOSED = {
    2000: "0103 0110 0211 0320 0503 0504 0505 0720 0915 1009 1103 1123",
    2001: "0101 0102 0103 0108 0212 0320 0430 0503 0504 0720 0924 1008 1123 1224 1231",
    2002: "0101 0102 0103 0114 0211 0321 0429 0503 0506 0916 0923 1014 1104 1223 1231",
    2003: "0101 0102 0103 0113 0211 0321 0429 0505 0721 0915 0923 1013 1103 1124 1223 1231",
    2004: "0101 0102 0112 0211 0429 0503 0504 0505 0719 0920 0923 1011 1103 1123 1223 1231",
    2005: "0103 0110 0211 0321 0429 0503 0504 0505 0718 0919 0923 1010 1103 1123 1223",
    2006: "0102 0103 0109 0321 0503 0504 0505 0717 0918 1009 1103 1123",
    2007: "0101 0102 0103 0108 0212 0321 0430 0503 0504 0716 0917 0924 1008 1123 1224 1231",
    2008: "0101 0102 0103 0114 0211 0320 0429 0505 0506 0721 0915 0923 1013 1103 1124 1223 1231",
    2009: "0101 0102 0112 0211 0320 0429 0504 0505 0506 0720 0921 0922 0923 1012 1103 1123 1223 1231",
    2010: "0101 0111 0211 0322 0429 0503 0504 0505 0719 0920 0923 1011 1103 1123 1223 1231",
    2011: "0103 0110 0211 0321 0429 0503 0504 0505 0718 0919 0923 1010 1103 1123 1223",
    2012: "0102 0103 0109 0320 0430 0503 0504 0716 0917 1008 1123 1224 1231",
    2013: "0101 0102 0103 0114 0211 0320 0429 0503 0506 0715 0916 0923 1014 1104 1223 1231",
    2014: "0101 0102 0103 0113 0211 0321 0429 0505 0506 0721 0915 0923 1013 1103 1124 1223 1231",
    2015: "0101 0102 0112 0211 0429 0504 0505 0506 0720 0921 0922 0923 1012 1103 1123 1223 1231",
    2016: "0101 0111 0211 0321 0429 0503 0504 0505 0718 0811 0919 0922 1010 1103 1123 1223",
    2017: "0102 0103 0109 0320 0503 0504 0505 0717 0811 0918 1009 1103 1123",
    2018: "0101 0102 0103 0108 0212 0321 0430 0503 0504 0716 0917 0924 1008 1123 1224 1231",
    2019: "0101 0102 0103 0114 0211 0321 0429 0430 0501 0502 0503 0506 0715 0812 0916 0923 1014 1022 1104 1231",
}


def tokyo_sessions(first="2000-01-04", last=END) -> pd.DatetimeIndex:
    off = pd.DatetimeIndex([pd.Timestamp(f"{y}{md}") for y, s in CLOSED.items() for md in s.split()])
    return pd.bdate_range(first, last).difference(off)


def us_holidays(years) -> pd.DatetimeIndex:
    """ニューヨークの取引所の、前もって分かる休み（曜日と日付の決まりから計算）。"""
    out = []
    nth = lambda y, m, wd, k: pd.Timestamp(y, m, 1) + pd.Timedelta(days=(wd - pd.Timestamp(y, m, 1).weekday()) % 7 + 7 * (k - 1))
    for y in years:
        new_year = pd.Timestamp(y, 1, 1)
        if new_year.weekday() != 5:                                   # 土曜の元日は、前の金曜を休みにしない
            out.append(new_year + pd.Timedelta(days=int(new_year.weekday() == 6)))
        for d in (pd.Timestamp(y, 7, 4), pd.Timestamp(y, 12, 25)):
            out.append(d + pd.Timedelta(days={5: -1, 6: 1}.get(d.weekday(), 0)))
        memorial = pd.Timestamp(y, 5, 31)
        out += [nth(y, 1, 0, 3), nth(y, 2, 0, 3), memorial - pd.Timedelta(days=memorial.weekday()), nth(y, 9, 0, 1), nth(y, 11, 3, 4)]
        a, b, c = y % 19, y // 100, y % 100                           # 復活祭の2日前（聖金曜日）
        h = (19 * a + b - b // 4 - (b - (b + 8) // 25 + 1) // 3 + 15) % 30
        l = (32 + 2 * (b % 4) + 2 * (c // 4) - h - c % 4) % 7
        m = (a + 11 * h + 22 * l) // 451
        k = h + l - 7 * m + 114
        out.append(pd.Timestamp(y, k // 31, k % 31 + 1) - pd.Timedelta(days=2))
    return pd.DatetimeIndex(sorted(out))


def rule_sessions(first, last) -> pd.DatetimeIndex:
    days = pd.bdate_range(first, last)
    return days.difference(us_holidays(range(days[0].year, days[-1].year + 1)))


def quiet(days, us) -> np.ndarray:
    """D の印。前の東京の営業日の朝から、その日の朝までに、米国の取引が1回も終わっていない日。
    米国の X 日の取引が終わるのは日本の X+1 日の早朝なので、D の朝に知っているのは「D より前の日付」の米国の終値まで。"""
    known = pd.DatetimeIndex(us).searchsorted(days, side="left")
    return np.r_[False, (known[1:] == known[:-1]) & (known[1:] > 0)]


def months(days, freq="M"):
    """月（または四半期）ごとの、最初と最後の営業日の位置。次の月の営業日が見えていない最後の月は使わない。"""
    p = days.to_period(freq)
    first = np.flatnonzero(np.r_[True, p[1:] != p[:-1]])
    return [(first[k], first[k + 1] - 1) for k in range(1, len(first) - 1)]      # 最初の月は途中からかもしれないので使わない


def closures(days) -> np.ndarray:
    """長い休みの前の最後の営業日の位置。"""
    gap = (days[1:] - days[:-1]).days - 1
    return np.flatnonzero(gap >= LONG)


# ---- 取引を作る ----

def trades(days, us_rule, us_real, grid, shift=0) -> pd.DataFrame:
    """13通りの取引を全部並べる。shift は点検用で、合図も売買も、まとめて何営業日か後ろ（マイナスなら前）にずらす。"""
    n, rows = len(days), []
    o, c = (lambda i: 2 * i), (lambda i: 2 * i + 1)

    def move(i, j):                                                    # 合図：i の終値から j の終値まで
        i, j = i + shift, j + shift
        return grid.ret(c(i), c(j)) if 0 <= i and j < n else np.nan

    def add(name, a, b, sign=1, known=None):
        a, b = a + 2 * shift, b + 2 * shift
        if a >= 0 and b < 2 * n:
            rows.append((name, days[a // 2], days[b // 2], a, b, sign, -1 if known is None else known + 2 * shift))

    for first, last in months(days):
        add("18-1", c(first - 2), c(first + 2))
        add("18-2", c(first - 1), c(first))
        add("18-3", c(first - 1), c(first + 6))
        r = move(first - 1, last - 4)
        if r <= -MONTH_MOVE:
            add("19-1", o(last - 3), c(last), 1, c(last - 4))
        if r >= MONTH_MOVE:
            add("19-2", o(last - 3), c(last), -1, c(last - 4))
    for first, last in months(days, "Q"):
        r = move(first - 1, last - 4)
        if abs(r) >= QUARTER_MOVE:
            add("19-3", o(last - 3), c(last), -int(np.sign(r)), c(last - 4))
    for i in closures(days):
        add("21-1", c(i - 3), c(i), -1)
        add("21-2", c(i), c(i + 1))
        add("21-3", c(i), c(i + 5))
    for i in np.flatnonzero(quiet(days, us_rule) & quiet(days, us_real)):
        add("22-1", o(i), c(i))
        add("22-2", c(i - 1), c(i))
        add("22-3", c(i), c(i + 1))
        j = i + shift
        if 0 <= j < n and grid.ret(o(j), c(j)) < 0:
            add("22-4", o(i + 1), c(i + 3), 1, c(i))
    return pd.DataFrame(rows, columns=["rule", "day", "out", "a", "b", "sign", "known"])


def score(t, grid, cost=COST, span=SPAN) -> pd.DataFrame:
    """物差し（同じ条件に当てはまらない日に、同じ長さ・同じ時間帯で持った平均）を引き、費用を引く。"""
    parts = []
    for _, g in t.groupby("rule", sort=False):
        g = g.copy()
        busy = np.zeros(grid.n + 1, int)
        for a, b in zip(g.a, g.b):
            busy[a + 1:b + 1] = 1
        busy = np.cumsum(busy)
        base = []
        for a, b in zip(g.a, g.b):
            reach = grid.n if span is None else 2 * span
            s = np.arange(max(a % 2, a - 2 * (reach // 2)), min(grid.n - (b - a), a + reach + 1), 2)
            s = s[busy[s + b - a] == busy[s]]
            r = grid.ret(s, s + b - a)
            r = r[np.isfinite(r)]
            base.append(r.mean() if len(r) >= MIN_BASE else np.nan)
        g["base"] = base
        g["raw"] = g.sign * grid.ret(g.a.to_numpy(), g.b.to_numpy()) - cost
        g["ex"] = g.raw - g.sign * g.base
        parts.append(g)
    return pd.concat(parts, ignore_index=True).dropna(subset=["raw", "ex"])


# ---- まとめ ----

def monthly(d, col="ex"):
    m = d.groupby(d.day.dt.to_period("M"))[col].mean().dropna()
    t = m.mean() / m.std(ddof=1) * len(m) ** 0.5 if len(m) >= 3 and m.std(ddof=1) > 0 else np.nan
    return len(m), m.mean() if len(m) else np.nan, t


def judge(d) -> str:
    n, mean, t = monthly(d)
    late = monthly(d[d.day >= RECENT])[1]
    if n >= 20 and mean > 0 and t >= 3 and late > 0:
        return "合格"
    return "保留" if mean > 0 and t >= 2 else "不合格"


pc = lambda x: "–" if x != x else f"{x * 100:+.2f}%"
nm = lambda x: "–" if x != x else f"{x:.2f}"


def line(name, d, cheap=None, index=None):
    k, m, t = monthly(d)
    _, m2, t2 = monthly(d[d.day >= RECENT])
    cells = [name, len(d), k, pc(monthly(d, "raw")[1]), pc(m), nm(t), f"{pc(m2)}（{nm(t2)}）"]
    for x in (cheap, index):
        if x is not None:
            _, a, b = monthly(x)
            cells.append(f"{pc(a)}（{nm(b)}）")
    return cells


def md(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


# ---- 株価 ----

def load():
    from kabu import lab, research
    from kabu.runner import load_config
    panel = lab.load(load_config(), cutoff=END)                        # 読み込む時に2019年末で切る
    codes = panel.codes("original")
    O, C, V = panel.opens[codes], panel.closes[codes], panel.volumes[codes]
    traded = (V > 0) & C.notna()
    days = tokyo_sessions()                                            # 記録のない営業日は欠けのまま残す（0%とみなさない）
    C2, O2 = C.where(traded).reindex(days), O.where(traded).reindex(days)
    dividend = (panel.dividends[codes].reindex(days) / panel.raw_closes[codes].reindex(days).shift(1)).mean(axis=1).fillna(0.0)
    nk = pd.DataFrame({"o": panel.index_opens["^N225"], "c": panel.index_closes["^N225"]})
    with tempfile.TemporaryDirectory() as tmp:
        meta = research.fetch(["^GSPC"], "1999-12-01", tmp)
        us = research.load(tmp)[0]["Close"]["^GSPC"].dropna()
    us = us.index[us.index <= END]
    return {"O": O2, "C": C2, "days": days, "traded": traded.sum(axis=1), "nk": nk, "dividend": dividend,
            "us": us, "meta": panel.meta, "us_meta": meta, "issues": panel.issues}


def head(title, p):
    return [f"# {title}", "", f"Claude、{pd.Timestamp.now(tz='Asia/Tokyo').date()}。株価は Yahoo Finance（{p['meta']['fetched_on']} 取得）。"
            f"使った期間は {p['days'][0].date()}〜{p['days'][-1].date()}（2020年以降は読み込んでいない）。過去の動きであり、将来を保証しない。売買はしていない。",
            "決まりは `research/proposals/017-calendar-flows-b.md`。", ""]


def calendar_report(p):
    days, us, nk = p["days"], p["us"], p["nk"].c.dropna().index
    L = head("暦の確認（提案017。値動きは出していない）", p)
    fmt = lambda x: "、".join(str(d.date()) for d in x) or "なし"
    n = p["traded"]
    empty = days[n.reindex(days).fillna(0).to_numpy() < MIN_NAMES]
    extra = n.index[n >= MIN_NAMES].difference(days)
    L += ["## 日本の営業日", "", f"- 営業日（取引所の暦）：{len(days)}。",
          f"- 営業日なのに、売買の記録がある銘柄が{MIN_NAMES}に満たない日（欠けとして扱う。{len(empty)}日）：{fmt(empty)}",
          f"- 休みの日なのに、売買の記録がある日（使わない。{len(extra)}日）：{fmt(extra)}",
          f"- 営業日なのに、日経平均の行がない日（{len(days.difference(nk))}日）：{fmt(days.difference(nk))}",
          f"- 休みの日なのに、日経平均の行がある日（使わない。{len(nk.difference(days))}日）：{fmt(nk.difference(days))}", ""]
    L += [f"## 長い休み（取引のない日が{LONG}日以上）", ""] + md(["休み前の最後の日", "休み明けの日", "取引のない日数"],
          [[days[i].date(), days[i + 1].date(), (days[i + 1] - days[i]).days - 1] for i in closures(days)])
    rule = rule_sessions(us[0], us[-1])
    a, b = quiet(days, rule), quiet(days, us)
    L += ["", "## 米国の休み", "", f"- 決まりでは営業日なのに、^GSPC の行がない日：{fmt(rule.difference(us))}",
          f"- 決まりでは休みなのに、^GSPC の行がある日：{fmt(us.difference(rule))}", f"- D の日（両方の暦で一致）：{int((a & b).sum())}",
          f"- 食い違いで除いた日：{fmt(days[a ^ b])}", f"- 2015年〜2016年の D：{fmt(days[a & b & (days.year >= 2015) & (days.year <= 2016)])}", ""]
    O, C = p["O"], p["C"]
    rows = []
    for y in sorted(set(days.year)):
        k = days.year == y
        o, c = O[k], C[k]
        n = nk[nk.year == y]
        same = (p["nk"].o == p["nk"].c.shift(1)).reindex(n).mean()
        rows.append([y, int(k.sum()), int(c.notna().sum(axis=1).median()), f"{(o.isna() & c.notna()).sum().sum() / max(c.notna().sum().sum(), 1):.1%}",
                     f"{(o == c).sum().sum() / max(c.notna().sum().sum(), 1):.1%}", f"{same:.1%}"])
    L += ["## 年ごとの記録の質", ""] + md(["年", "営業日", "銘柄の数（中央値）", "始値の欠け", "始値＝終値の割合", "日経平均の始値＝前日の終値の割合"], rows)
    L += ["", f"切れ目より前を使わなかった銘柄：{p['issues'].get('trimmed') or 'なし'}"]
    return L


def dev_report(p):
    days = p["days"]
    rule = rule_sessions(p["us"][0], p["us"][-1])
    g = stock_grid(p["O"], p["C"])
    nk = p["nk"].reindex(days)
    gi = index_grid(nk.o, nk.c, p["dividend"])
    t = trades(days, rule, p["us"], g)
    main, cheap, index = score(t, g), score(t, g, FUTURES_COST), score(t, gi, FUTURES_COST)
    pick = lambda d, r: d[d.rule == r]
    L = head("日付が決まっている売買・その2（提案017、2019年まで）", p)
    L += ["対象は、もとからの銘柄を同じ金額ずつ持った場合（配当込み）。「差」は、同じ条件に当てはまらない日に同じ長さ持った平均との差から、費用（往復0.40%）を引いたもの。",
          "平均と t値は、買った月ごとの平均から。「売り」の条件は、下げれば利益。参考の列は往復0.10%で、判定には使わない。", ""]
    L += md(["条件", "回数", "月の数", "損益そのもの（費用込み）", "費用込みの差", "t値", "2012年〜（t値）", "参考：費用0.10%（t値）", "参考：日経平均、費用0.10%（t値）", "判定"],
            [line(f"{r} {NAMES[r]}", pick(main, r), pick(cheap, r), pick(index, r)) + [judge(pick(main, r))] for r in NAMES])
    n = {v: sum(judge(pick(main, r)) == v for r in NAMES) for v in ("合格", "保留", "不合格")}
    L += ["", f"13通りのうち、合格 {n['合格']}、保留 {n['保留']}、不合格 {n['不合格']}。", "",
          "18は、昔からの「月の変わり目」を見ただけ。**2024年からの新NISAの買いは、このデータでは確かめられず、未検証のまま。**"]
    return L


def falling_elsewhere(days, grid):
    """結果を見たあとに足した確認（19-1用）。月末ではない時期に、同じように下げた場合も戻るのか。
    直前17営業日（19-1の合図の長さの目安）で3%以上下げた日の、次の始値から4営業日目の終値まで。月末の窓（L4〜L1）に重なるものと、
    前の取引が終わっていないものは除く。"""
    n, busy = len(days), np.zeros(len(days), bool)
    for _, last in months(days):
        busy[last - 3:last + 1] = True
    rows, free = [], 0
    for i in range(17, n - 4):
        if i < free or busy[i + 1:i + 5].any() or not grid.ret(2 * (i - 17) + 1, 2 * i + 1) <= -MONTH_MOVE:
            continue
        rows.append(("x", days[i + 1], days[i + 4], 2 * (i + 1), 2 * (i + 4) + 1, 1, 2 * i + 1))
        free = i + 4
    return pd.DataFrame(rows, columns=["rule", "day", "out", "a", "b", "sign", "known"])


def extra_19(base, days, grid, d):
    """結果を見たあとに足した確認。"""
    def month_mean(x, col="raw"):
        return x.groupby(x.day.dt.to_period("M"))[col].mean()
    late = base[base.rule == "19-1"].copy()
    late["a"] += 2
    other = score(falling_elsewhere(days, grid), grid)
    rows = [line("もとの条件", d), line("1日遅れで買う（L3の始値。売りは同じ）", score(late, grid)), line("費用を2倍（往復0.80%）", score(base[base.rule == "19-1"], grid, 2 * COST)),
            line("2000年〜2011年だけ", d[d.day < RECENT]), line("月末でない時期に、17営業日で3%以上下げたあとの4営業日", other)]
    out = ["### 結果を見たあとに足した確認", ""] + md(["", "回数", "月の数", "損益そのもの（費用込み）", "費用込みの差", "t値", "2012年〜（t値）"], rows) + [""]
    for name, since in (("全期間", None), ("2012年〜", RECENT)):
        x, y = (month_mean(v if since is None else v[v.day >= since]) for v in (d, other))
        gap = x.mean() - y.mean()
        t = gap / np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
        out.append(f"- 月末の戻り − 月末でない時期の戻り（{name}）：{pc(gap)}（t値 {nm(t)}）。月末だけの理由があるなら、ここが大きく正になるはず。")
    m = d.ex
    out += [f"- 1回ごとの費用込みの差：中央値 {pc(m.median())}、プラスの割合 {(m > 0).mean():.0%}、最悪 {pc(m.min())}、最良 {pc(m.max())}。",
            "- 差の大きい順に5回：" + "、".join(f"{r.day.date()} {pc(r.ex)}" for r in d.reindex(m.abs().nlargest(5).index).itertuples()), ""]
    return out


def attack_report(p, names):
    days = p["days"]
    rule = rule_sessions(p["us"][0], p["us"][-1])
    g, trimmed = stock_grid(p["O"], p["C"]), stock_grid(p["O"], p["C"], 0.1)
    base = trades(days, rule, p["us"], g)
    L = head("日付が決まっている売買・その2の点検（提案017、2019年まで。結果を見たあとに動かした）", p)
    hd = ["", "回数", "月の数", "損益そのもの（費用込み）", "費用込みの差", "t値", "2012年〜（t値）"]
    for r in names:
        d = score(base[base.rule == r], g)
        rows = [line("もとの条件", d)]
        for s in (-20, -15, -10, -5, -1, 1, 5, 10, 15, 20):
            t = trades(days, rule, p["us"], g, shift=s)
            rows.append(line(f"{abs(s)}営業日{'後' if s > 0 else '前'}にずらす", score(t[t.rule == r], g)))
        year = d.groupby(d.day.dt.year).ex.sum()
        rows.append(line(f"いちばん良い年（{year.idxmax()}）を除く", d[d.day.dt.year != year.idxmax()]))
        rows.append(line("差の大きい2回を除く", d.drop(d.ex.abs().nlargest(2).index)))
        rows.append(line("銘柄の上下10%を除いた平均", score(base[base.rule == r], trimmed)))
        rows.append(line("物差しを全期間の平均に", score(base[base.rule == r], g, span=None)))
        if r.startswith("21"):
            ny = d.day.dt.month.isin([12, 1])
            rows += [line("年末年始だけ", d[ny]), line("年末年始以外", d[~ny])]
        L += [f"## {r} {NAMES[r]}", ""] + md(hd, rows) + ["", "年ごと（費用込みの差の平均）：" + "、".join(
            f"{y} {v * 100:+.2f}%" for y, v in d.groupby(d.day.dt.year).ex.mean().items()), ""]
        if r == "19-1":
            L += extra_19(base, days, g, d)
    return L


def main(argv):
    mode = argv[0] if argv else ""
    if mode not in ("calendar", "dev", "attack") or (mode == "attack" and (not argv[1:] or set(argv[1:]) - set(NAMES))):
        sys.exit("calendar、dev、attack 条件の番号、のどれか")
    p = load()
    L = calendar_report(p) if mode == "calendar" else dev_report(p) if mode == "dev" else attack_report(p, argv[1:])
    out = Path("research/verification") / f"{pd.Timestamp.now(tz='Asia/Tokyo').date()}-calendar-flows-b-{mode}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:])
