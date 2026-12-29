"""日付が決まっている売買・その1（提案016。エッジの一覧 15・16・17）。
決まりは research/proposals/016-calendar-flows-a.md（結果を見る前に固定）。

    tools/lab.sh research/verification/calendar_flows_a.py -- check   日付と株価の記録の確認だけ。値動きの結果は出さない
    tools/lab.sh research/verification/calendar_flows_a.py -- dev     2019年まで。12通りを全部出す

2020年以降は、読み込むときに切る。見る入り口は作っていない。
"""
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

LAST = pd.Timestamp("2019-12-31")          # これより後は読まない
RECENT, T2_FROM = 2012, pd.Timestamp("2019-07-16")
ROUND, FUTURES = 0.004, 0.001              # 往復の費用（判定用と、先物の目安）
MIN_NAMES, MIN_OTHERS, WEEK = 30, 10, 5
OLD_EX = pd.Timestamp("2009-11-16")          # これより前の月は、権利落ちがさらに1営業日早い（F-031）
NOT_OPEN = pd.DatetimeIndex(["2005-11-03", "2006-07-17", "2018-07-16"])   # 祝日なのに、株価の記録に行がある日（check で見つけた）
OFFICIAL = dict(zip(range(2000, 2020), (248, 246, 246, 245, 246, 245, 248, 245, 245, 243, 245, 245, 248, 245, 244, 244, 245, 247, 245, 241)))   # 祝日の一覧から数えた営業日
ETFS = {"1305": 10, "1306": 10, "1308": 8, "1320": 10, "1321": 8, "1330": 8}   # 決算日（7月）の想定。check で記録と比べる


@dataclass
class Prices:
    """行＝営業日。O・C は配当込み、P は配当なしの終値（分割だけ調整）。N・NO は日経平均の終値と始値。"""
    O: pd.DataFrame
    C: pd.DataFrame
    P: pd.DataFrame
    N: pd.Series
    NO: pd.Series

    @property
    def days(self):
        return self.C.index


# ---- 日付 ----

def trading_days(C, V, N) -> pd.DatetimeIndex:
    """日経平均の記録があるか、半数以上の銘柄に出来高があった日。祝日の行は除く。"""
    listed = C.notna().sum(axis=1).rolling(20, min_periods=1).max()
    busy = (V.reindex_like(C) > 0).sum(axis=1) >= 0.5 * listed
    return C.index[busy | N.reindex(C.index).notna()].difference(NOT_OPEN)


def on_or_before(days, date):
    """その日か、休みなら前の営業日の位置。記録の範囲の外なら None。"""
    if date > days[-1] or date < days[0]:
        return None
    return int(days.searchsorted(date, side="right")) - 1


def sq_days(days) -> list:
    out = []
    for m in pd.period_range(days[0], days[-1], freq="M"):
        first = m.start_time.normalize()
        i = on_or_before(days, first + pd.Timedelta(days=(4 - first.weekday()) % 7 + 7))
        if i is not None:
            out.append(i)
    return out


def last_cum_days(days) -> list:
    """3月末・9月末の「権利が付く最後の日」の位置。次の営業日が権利落ち。"""
    out = []
    for m in pd.period_range(days[0], days[-1], freq="M"):
        end = m.end_time.normalize()
        if m.month in (3, 9) and days[-1] >= end and days[0] < m.start_time:
            i = on_or_before(days, end)
            out.append(i - (2 if days[i] >= T2_FROM else 3 if days[i] >= OLD_EX else 4))
    return out


def etf_days(days) -> list:
    """ETFの決算日（7月8日と10日）の位置。2002年から。"""
    out = []
    for y in range(max(2002, days[0].year), days[-1].year + 1):
        a, b = (on_or_before(days, pd.Timestamp(y, 7, d)) for d in (8, 10))
        if a is not None and b is not None:
            out.append((a, b))
    return out


# ---- 値動き ----

def basket(entry, exit_):
    r = exit_ / entry - 1
    return r.mean(axis=1).where(r.notna().sum(axis=1) >= MIN_NAMES)


def moves(px: Prices, side: str, h: int, which: str = "basket") -> pd.Series:
    """行 t に、t の始値（o）か終値（c）で入り、h 営業日後の終値で出たときの値動き（費用の前）。"""
    if which == "basket":
        return basket(px.O if side == "o" else px.C, px.C.shift(-h))
    r = px.N.shift(-h) / (px.NO if side == "o" else px.N) - 1
    if h == 0:
        return r
    # 日経平均には配当が入っていないので、対象の平均の配当ぶんを足す（近似）
    both = px.C.notna() & px.P.notna()
    C, P = px.C.where(both), px.P.where(both)
    return r + basket(C, C.shift(-h)) - basket(P, P.shift(-h))


def fell(px: Prices) -> pd.Series:
    """前の日の終値までの5営業日で、対象の平均が下げていたか。きょうの値段は使わない。"""
    return basket(px.C.shift(WEEK), px.C).shift(1) < 0


def rules(days) -> list:
    """(名前, 向き, 入る値段, [(入る位置, 日数)], 物差しから除く位置, 下げのときだけか)"""
    etf, cum, sq = etf_days(days), last_cum_days(days), sq_days(days)
    big = [i for i in sq if days[i].month % 3 == 0]
    one = lambda xs, h: [(i, h) for i in xs]
    both = sorted({i for ab in etf for i in ab})
    last = [b for _, b in etf]
    return [("15-1 決算日までの弱さ（売り）", -1, "c", [(a - WEEK, b - a + WEEK) for a, b in etf], None, False),
            ("15-2 決算日の日中（売り）", -1, "o", one(both, 0), None, False),
            ("15-3 そのあとの戻り・5日", 1, "c", one(last, 5), None, False),
            ("15-4 そのあとの戻り・20日", 1, "c", one(last, 20), None, False),
            ("16-1 権利が付く最後の日の日中", 1, "o", one(cum, 0), None, False),
            ("16-2 権利が付く最後の日まで・5日", 1, "c", one([i - WEEK for i in cum], WEEK), None, False),
            ("16-3 権利落ちの日", 1, "c", one(cum, 1), None, False),
            ("16-4 そのあとの反動・5日（売り）", -1, "c", one([i + 1 for i in cum], 5), None, False),
            ("17-1 SQの日中", 1, "o", one(sq, 0), sq, False),
            ("17-2 大きいSQの日中", 1, "o", one(big, 0), sq, False),
            ("17-3 下げてきたSQの日中", 1, "o", one(sq, 0), sq, True),
            ("17-4 下げてきたSQ・5日", 1, "o", one(sq, 5), sq, True)]


def trades(px: Prices, which: str = "basket", rule_list=None) -> pd.DataFrame:
    """1回ごとの結果。net は費用0.40%込みの差、fut は0.10%込みの差、own は物差しを引かない損益（0.40%込み）。"""
    days, down, out, memo = px.days, fell(px), [], {}
    year = days.year.to_numpy()
    for name, sign, side, events, avoid, need_down in rule_list or rules(days):
        starts = np.array(avoid if avoid is not None else [i for i, _ in events])
        for i, h in events:
            if i < 0 or i >= len(days) or (need_down and not down.iloc[i]):
                continue
            if (side, h) not in memo:
                memo[side, h] = moves(px, side, h, which).to_numpy()
            r = memo[side, h]
            j = np.flatnonzero((year == year[i]) & ~np.isnan(r) & (down.to_numpy() if need_down else True))
            j = j[np.abs(j[:, None] - starts[None, :]).min(axis=1) > h]
            if np.isnan(r[i]) or len(j) < MIN_OTHERS:
                continue
            gain = sign * (r[i] - r[j].mean())
            out.append((name, days[i], days[i + h], sign * r[i] - ROUND, gain - ROUND, gain - FUTURES))
    return pd.DataFrame(out, columns=["rule", "day", "end", "own", "net", "fut"])


# ---- まとめと判定 ----

def by_unit(d, col="net") -> pd.Series:
    """出来事の月ごとの平均。15は年に1回なので、月ごとが年ごとと同じになる。"""
    return d.groupby(d.end.dt.to_period("M"))[col].mean()


def summary(x) -> tuple:
    x = np.asarray(x, dtype=float)
    s = x.std(ddof=1) if len(x) >= 3 else 0
    return len(x), x.mean() if len(x) else np.nan, x.mean() / s * len(x) ** 0.5 if s > 0 else np.nan


def judge(d) -> str:
    u = by_unit(d)
    n, mean, t = summary(u)
    late = summary(u[u.index.year >= RECENT])[1]
    if not (mean > 0 and t >= 2):
        return "不合格"
    return "合格" if t >= 3 and n >= 20 and late > 0 else "保留"


def reversal(px: Prices, which: str) -> list:
    """朝の離れ方のうち、終値までに戻った割合（回帰の傾きの符号を逆にしたもの）。SQの日と、ほかの日。成績ではない。"""
    if which == "basket":
        gap, day = basket(px.C.shift(1), px.O), basket(px.O, px.C)
    else:
        gap, day = px.NO / px.N.shift(1) - 1, px.N / px.NO - 1
    d = pd.DataFrame({"g": gap, "d": day}).dropna()
    sq = set(px.days[sq_days(px.days)])
    is_sq, out = np.array([x in sq for x in d.index]), []
    big = is_sq & (d.index.month % 3 == 0)
    for name, m in (("SQの日", is_sq), ("うち大きいSQ", big), ("ほかの日", ~is_sq)):
        x, y = d.g[m] - d.g[m].mean(), d.d[m] - d.d[m].mean()
        b = (x * y).sum() / (x * x).sum()
        # 日によって値動きの大きさが違うので、それに強い標準誤差を使う
        se = (((y - b * x) * x) ** 2).sum() ** 0.5 / (x * x).sum()
        out.append((name, int(m.sum()), -b, se))
    return out


# ---- 読み込み ----

def load():
    from kabu import lab
    from kabu.runner import load_config
    panel = lab.load(load_config(), cutoff=LAST).dev()
    codes = panel.codes("original")
    C, V = panel.closes[codes], panel.volumes[codes]
    days = trading_days(C, V, panel.index_closes["^N225"])
    n = lambda df: df["^N225"].reindex(days)
    px = Prices(panel.opens[codes].reindex(days), C.reindex(days), panel.raw_closes[codes].reindex(days),
                n(panel.index_closes), n(panel.index_opens))
    assert px.days[-1] <= LAST
    return px, panel


p = lambda x, d=2: "–" if x != x else f"{x * 100:+.{d}f}%"
q = lambda x: "–" if x != x else f"{x:.2f}"


def head(title, panel):
    return [f"# {title}", "",
            f"Claude、{pd.Timestamp.now(tz='Asia/Tokyo').date()}。株価は Yahoo Finance（{panel.meta.get('fetched_on')} 取得）。"
            "**2019年まで。2020年以降は読み込んでいない。** 過去の動きであり、将来を保証しない。売買はしていない。",
            "決まりは `research/proposals/016-calendar-flows-a.md`（結果を見る前に固定）。", ""]


def save(L, mode):
    out = Path("research/verification") / f"{pd.Timestamp.now(tz='Asia/Tokyo').date()}-calendar-flows-a-{mode}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def check():
    from kabu import factors
    px, panel = load()
    days, raw = px.days, panel.closes.index
    ymd = lambda xs: "、".join(str(x.date()) for x in xs) or "なし"
    nk = panel.index_closes["^N225"].dropna().index
    few = days[(px.C.notna().sum(axis=1) < MIN_NAMES) & (days.year >= 2001)]
    L = head("日付と株価の記録の確認（提案016）", panel) + [
        "## 営業日", "",
        f"- 使う営業日：{len(days)} 日（{days[0].date()}〜{days[-1].date()}）。株価の表の行：{len(raw)} 日。",
        f"- 祝日の一覧から数えた営業日の数と違う年：{'、'.join(f'{y}年（{n}日、正しくは{OFFICIAL[y]}日）' for y, n in days.year.value_counts().sort_index().items() if n != OFFICIAL[y]) or 'なし'}",
        f"- 日経平均の記録がない営業日：{ymd(days.difference(nk))}",
        f"- 対象の平均の終値が計算できない営業日（株価のある銘柄が{MIN_NAMES}未満。2001年から）：{ymd(few)}", ""]
    print("行のない平日：", ymd(pd.bdate_range(days[0], days[-1]).difference(days)))
    sq = sq_days(days)
    odd = [days[i] for i in sq if days[i].weekday() != 4]
    L += ["## SQの日", "", f"- {len(sq)} 回。金曜日でない日（休みで繰り上げ）：{ymd(odd)}", ""]
    div = panel.dividends[panel.codes("original")]
    rows = []
    for i in last_cum_days(days):
        e = days[i + 1]
        m = (div[(div.index.year == e.year) & (div.index.month == e.month)] > 0).sum(axis=1)
        rows.append((e, int(m.get(e, 0)), m.idxmax(), int(m.max())))
    bad = [r for r in rows if r[0] != r[2]]
    L += ["## 権利落ちの日", "", f"- 計算した日と、配当の記録で最も多くの銘柄が権利落ちした日が一致：{len(rows) - len(bad)} / {len(rows)} 回。"
          f"計算した日に権利落ちした銘柄数：{min(r[1] for r in rows)}〜{max(r[1] for r in rows)}。",
          "- 合わない回：" + ("、".join(f"{a.date()}（{n}銘柄）と {b.date()}（{k}銘柄）" for a, n, b, k in bad) or "なし"), ""]
    with tempfile.TemporaryDirectory() as tmp:
        factors.fetch_dividends(list(ETFS), "2001-07-01", tmp)
        _, ediv, _ = factors.load_dividends(tmp)
    ediv = ediv[ediv.index <= LAST]
    L += ["## ETFの決算日（7月）", "", "Yahoo Finance の記録では、権利落ちの欄に決算日そのもの（休みなら前の営業日）が入っている。想定した決算日と比べる。", "",
          "| ETF | 想定 | 7月の記録 | 想定と一致 | 合わない年 | ほかの月の記録 |", "|---|---|---|---|---|---|"]
    for c, d in ETFS.items():
        if c not in ediv:
            L.append(f"| {c} | 7月{d}日 | 取得できず | – | – | – |")
            continue
        ex = ediv.index[ediv[c].fillna(0) > 0]
        july, miss = ex[ex.month == 7], []
        for e in july:
            want = days[on_or_before(days, pd.Timestamp(e.year, 7, d))]
            if want != e:
                miss.append(f"{e.date()}（想定 {want.date()}）")
        L.append(f"| {c} | 7月{d}日 | {len(july)}回（{july[0].year if len(july) else '–'}年〜） | {len(july) - len(miss)} | {'、'.join(miss) or 'なし'} | {len(ex) - len(july)}回 |")
    both = [(days[a], days[b]) for a, b in etf_days(days)]
    L += ["", f"- 使う D1 と D2：{'、'.join(f'{a.date()}/{b.day}' for a, b in both)}",
          f"- SQと同じ日になる年：{ymd([d for ab in both for d in set(ab) if d in set(days[sq])])}", ""]
    gap_n, gap_b = px.NO / px.N.shift(1) - 1, basket(px.C.shift(1), px.O)
    L += ["## 日経平均の「始値」は、朝の本当の値段か", "",
          "「追いつき方」は、対象の平均が朝に1%動いたとき、日経平均の始値が何%動いて記録されているか。1に近いほど、寄り付いたあとの値段に近い。", "",
          "| 期間 | 日 | 日数 | 前の日の終値と同じ | 追いつき方 | 相関 | 朝の動きの平均の大きさ：日経平均 | 同：対象の平均 |", "|---|---|---|---|---|---|---|---|"]
    is_sq = pd.Series(False, index=days)
    is_sq.iloc[sq] = True
    for a, b in ((2001, 2005), (2006, 2011), (2012, 2019)):
        for name, m in (("SQ", is_sq), ("ほか", ~is_sq)):
            g = pd.DataFrame({"n": gap_n, "b": gap_b})[m & (days.year >= a) & (days.year <= b)].dropna()
            L.append(f"| {a}〜{b} | {name} | {len(g)} | {(g.n.abs() < 1e-6).mean() * 100:.1f}% | {q(g.n.cov(g.b) / g.b.var())} | {q(g.n.corr(g.b))} | {g.n.abs().mean() * 100:.2f}% | {g.b.abs().mean() * 100:.2f}% |")
    same = ((px.O / px.C.shift(1) - 1).abs() < 1e-6).where(px.O.notna())
    flat = (px.O == px.C).where(px.O.notna())
    L += ["", f"- 銘柄ごとの始値が、前の日の終値と同じ割合：SQの日 {same[is_sq].stack().mean() * 100:.1f}%、ほかの日 {same[~is_sq].stack().mean() * 100:.1f}%。",
          f"- 銘柄ごとの始値と終値が同じ割合：SQの日 {flat[is_sq].stack().mean() * 100:.1f}%、ほかの日 {flat[~is_sq].stack().mean() * 100:.1f}%。",
          f"- 対象の平均に使える銘柄数：2001年初め {int(px.C.loc['2001'].iloc[0].notna().sum())}、2012年初め {int(px.C.loc['2012'].iloc[0].notna().sum())}、2019年末 {int(px.C.iloc[-1].notna().sum())}。"]
    save(L, "check")


def dev():
    px, panel = load()
    names = [r[0] for r in rules(px.days)]
    d, k = trades(px), trades(px, "n225")
    L = head("日付が決まっている売買・その1（提案016、2019年まで）", panel)
    L += ["## 判定（対象の平均。往復0.40%込み）", "",
          "「差」は、同じ年のほかの日に同じ形で持った場合との差から、費用を引いたもの。売りの条件は、下がるほど正になる。", "",
          "| 条件 | 回数 | 単位の数 | 損益そのもの | 差 | t値 | 2012年〜の差（t値、単位） | 判定 | 参考：往復0.10%の差（t値） | 同2012年〜 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        g = d[d.rule == n]
        u, f = by_unit(g), by_unit(g, "fut")
        c, m, t = summary(u)
        c2, m2, t2 = summary(u[u.index.year >= RECENT])
        _, m3, t3 = summary(f)
        _, m4, t4 = summary(f[f.index.year >= RECENT])
        L.append(f"| {n} | {len(g)} | {c} | {p(summary(by_unit(g, 'own'))[1])} | {p(m)} | {q(t)} | {p(m2)}（{q(t2)}、{c2}） | **{judge(g)}** | {p(m3)}（{q(t3)}） | {p(m4)}（{q(t4)}） |")
    L += ["", "## 並べて見る値段：日経平均（判定には使わない）", "",
          "16-3 など日をまたぐ条件には、対象の平均の配当ぶんを足してある（近似）。始値を使う条件（15-2、16-1、17）は、始値の記録の確認（check のレポート）とあわせて読む。", "",
          "| 条件 | 単位の数 | 差（往復0.40%） | t値 | 2012年〜 | 差（往復0.10%） | t値 |", "|---|---|---|---|---|---|---|"]
    for n in names:
        g = k[k.rule == n]
        u = by_unit(g)
        c, m, t = summary(u)
        _, m3, t3 = summary(by_unit(g, "fut"))
        L.append(f"| {n} | {c} | {p(m)} | {q(t)} | {p(summary(u[u.index.year >= RECENT])[1])} | {p(m3)} | {q(t3)} |")
    L += ["", "## 測るだけ：朝の離れ方のうち、終値までに戻った割合（判定しない）", "",
          "0%なら戻らない。正なら戻る。負なら、さらに同じ向きに進む。**始値を見てからその始値では買えないので、成績ではない。**", "",
          "| 値段 | 日 | 日数 | 戻った割合 | 標準誤差 | ほかの日との差の t値 |", "|---|---|---|---|---|---|"]
    for w, label in (("basket", "対象の平均"), ("n225", "日経平均")):
        rs = reversal(px, w)
        base = rs[-1]
        for r in rs:
            t = (r[2] - base[2]) / (r[3] ** 2 + base[3] ** 2) ** 0.5 if r is not base else np.nan
            L.append(f"| {label} | {r[0]} | {r[1]} | {r[2] * 100:+.0f}% | {r[3] * 100:.0f}% | {q(t)} |")
    L += ["", "## 年ごと（対象の平均、往復0.40%込みの差）", "", "| 年 | " + " | ".join(n.split()[0] for n in names) + " |", "|---|" + "---|" * len(names)]
    y = d.assign(y=d.end.dt.year).groupby(["y", "rule"]).net.mean().unstack()
    L += [f"| {a} | " + " | ".join(p(r.get(n, np.nan)) for n in names) + " |" for a, r in y.iterrows()]
    L += ["", "## 限界", "", "- 対象は現在の大型株が中心（生き残りの偏り）。同じ年のほかの日との差なので、影響は小さくなるが消えない。",
          "- 15は年に1回だけで、最大18回。良くても「保留」まで。", "- 売りの費用には、貸株料や逆日歩を入れていない。",
          "- 同じ年のあとの日も物差しに使っている（比べるための平均。合図には使っていない）。"]
    save(L, "dev")


if __name__ == "__main__":
    {"check": check, "dev": dev}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit("check か dev"))()
