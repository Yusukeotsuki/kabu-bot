"""独立の点検：19-1（下げた月の月末）と 50-2（大きく安く始まった株）は本物か。あわせて F-039 を点検する

書いた人：Claude（監査役、2026-12-24）。提案017と018の文章だけを読んで、最初から作り直した。
元のスクリプト（calendar_flows_b.py、time_of_day.py、time_of_day_audit.py）は、自分の数字が出るまで開いていない。
2019年までの株価だけを読み込む。2020年以降は読み込まない。売買はしない。

    tools/lab.sh research/verification/edges_audit.py -- quality   始値の記録の質だけ（値動きの成績は出さない）
    tools/lab.sh research/verification/edges_audit.py -- run       点検の本番

結果を見る前に決めたこと：
- 営業日は取引所の暦（下の CLOSED）。出来高が0か空の日の値段は使わない。30銘柄に満たない日は「欠け」とし、その日に売買する取引は数えない。
- A の物差し：買う日の前後250営業日のうち、その条件の買う日ではない日に、同じ長さ・同じ時間帯で持った平均。
- A の厳しい物差し：月末と重ならない日で、同じ日数に同じくらい下げたあと（下げ幅の差が1ポイント以内か、下げ幅の4分の1以内）。前後250営業日に5日以上なければ、比べられないとして外す。
- A の偶然の試験：13通りの全部で、暦を株価に対してずらす。(1) 全体を同じ日数だけずらす、(2) 月や休みごとに、別々に前か後ろへ5〜15営業日ずらす。
  良い向きの t値の、13通りの中の最大を記録し、実際の 19-1 以上になる割合を出す。費用込みと、費用の前の両方。
- 壊れた月：始値が前日の終値とぴったり同じ銘柄の割合が、その月に 20% 以上（ふだんは値段の刻みのために数%）。quality の表で、線の位置だけを確かめる。
- 結果を見たあとに足した確認は、そう書く。
"""
import importlib.util
import math
import sys

import numpy as np
import pandas as pd

from kabu import lab
from kabu.runner import load_config

END = pd.Timestamp("2019-12-31")
COST, BROKEN, MIN_NAMES, SPAN = 0.004, 0.20, 30, 250
CLAIM_A, CLAIM_B = (0.0126, 2.60, 54), (0.0039, 3.23, 216)

# 東京の取引所が休んだ平日（月日）。exchange_calendars と jpholiday（＋12/31〜1/3）で別々に作り、2000〜2019年で一致した。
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
    2019: "0101 0102 0103 0114 0211 0321 0429 0430 0501 0502 0503 0506 0715 0812 0916 0923 1014 1022 1104 1231"}
# 米国の取引所が休んだ平日のうち、前もって暦で分かるもの。臨時の休みは US_ADHOC。
US_CLOSED = {
    1999: "1224", 2000: "0117 0221 0421 0529 0704 0904 1123 1225", 2001: "0101 0115 0219 0413 0528 0704 0903 1122 1225",
    2002: "0101 0121 0218 0329 0527 0704 0902 1128 1225", 2003: "0101 0120 0217 0418 0526 0704 0901 1127 1225",
    2004: "0101 0119 0216 0409 0531 0705 0906 1125 1224", 2005: "0117 0221 0325 0530 0704 0905 1124 1226",
    2006: "0102 0116 0220 0414 0529 0704 0904 1123 1225", 2007: "0101 0115 0219 0406 0528 0704 0903 1122 1225",
    2008: "0101 0121 0218 0321 0526 0704 0901 1127 1225", 2009: "0101 0119 0216 0410 0525 0703 0907 1126 1225",
    2010: "0101 0118 0215 0402 0531 0705 0906 1125 1224", 2011: "0117 0221 0422 0530 0704 0905 1124 1226",
    2012: "0102 0116 0220 0406 0528 0704 0903 1122 1225", 2013: "0101 0121 0218 0329 0527 0704 0902 1128 1225",
    2014: "0101 0120 0217 0418 0526 0704 0901 1127 1225", 2015: "0101 0119 0216 0403 0525 0703 0907 1126 1225",
    2016: "0101 0118 0215 0325 0530 0704 0905 1124 1226", 2017: "0102 0116 0220 0414 0529 0704 0904 1123 1225",
    2018: "0101 0115 0219 0330 0528 0704 0903 1122 1225", 2019: "0101 0121 0218 0419 0527 0704 0902 1128 1225"}
US_ADHOC = "2001-09-11 2001-09-12 2001-09-13 2001-09-14 2004-06-11 2007-01-02 2012-10-29 2012-10-30 2018-12-05".split()


def weekdays(closed, first, last):
    off = pd.DatetimeIndex([pd.Timestamp(f"{y}-{d[:2]}-{d[2:]}") for y, s in closed.items() for d in s.split()])
    return pd.bdate_range(first, last).difference(off)


def sessions():
    return weekdays(CLOSED, "2000-01-01", END)


# ---- 小さな道具 ----

def tstat(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return dict(n=0, mean=np.nan, t=np.nan, med=np.nan, win=np.nan)
    s = x.std(ddof=1) if n > 2 else np.nan
    return dict(n=n, mean=x.mean(), t=x.mean() / s * n ** 0.5 if s > 0 else np.nan, med=float(np.median(x)), win=(x > 0).mean())


def pc(x, d=2):
    return "–" if x is None or not np.isfinite(x) else f"{x * 100:+.{d}f}%"


def nm(x):
    return "–" if not np.isfinite(x) else f"{x:.2f}"


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def line(name, s, extra=()):
    return [name, s["n"], pc(s["mean"]), nm(s["t"]), pc(s["med"]), "–" if not s["n"] else f"{s['win'] * 100:.0f}%", *extra]


LINE = ["", "回数", "平均", "t値", "真ん中の値", "プラスの割合"]


# ---- 株価 ----

class Data:
    """取引所の暦にそろえた始値と終値。行＝営業日、列＝もとからの銘柄。"""

    def __init__(self, O, C, V, H, n225, days):
        ok = (V.reindex(days) > 0).to_numpy()
        self.days = days
        self.O, self.C, self.H = [np.where(ok, X.reindex(days).to_numpy(float), np.nan) for X in (O, C, H)]
        self.codes = list(C.columns)
        self.n225 = n225.reindex(days).to_numpy(float) if n225 is not None else None
        self.month = np.asarray(days.year * 100 + days.month)
        self.count = np.isfinite(self.C).sum(1)
        self.prev = np.vstack([np.full((1, self.C.shape[1]), np.nan), self.C[:-1]])
        self.gap = self.O / self.prev - 1
        self.same = np.isfinite(self.gap) & (np.abs(np.nan_to_num(self.gap, nan=1)) < 1e-6)
        s = pd.DataFrame({"m": self.month, "a": self.same.sum(1), "b": np.isfinite(self.gap).sum(1)}).groupby("m").sum()
        self.stale = s["a"] / s["b"]
        self.broken = set(int(m) for m in self.stale.index[self.stale >= BROKEN])
        self.bad_day = np.isin(self.month, list(self.broken))


def load():
    p = lab.load(load_config(), cutoff=END)
    c = p.codes("original")
    assert p.closes.index[-1] <= END
    return p, Data(p.opens[c], p.closes[c], p.volumes[c], p.highs[c], p.index_closes.get("^N225"), sessions())


def basket(d, i, j, kind):
    """i の始値（O）か終値（C）で全銘柄を同額買い、j の終値で売った値動き（費用の前）。両方の値がある銘柄が30未満なら空。"""
    i, j = np.asarray(i), np.asarray(j)
    n = len(d.days)
    ok = (i >= 0) & (j >= 0) & (i < n) & (j < n)
    out = np.full(len(i), np.nan)
    if ok.any():
        r = d.C[j[ok]] / (d.O if kind == "O" else d.C)[i[ok]] - 1
        k = np.isfinite(r)
        m = k.sum(1)
        out[ok] = np.where(m >= MIN_NAMES, np.where(k, r, 0).sum(1) / np.maximum(m, 1), np.nan)
    return out


class Windows:
    """「どの日に買っても h 営業日後の終値で売る」場合の一覧。何度も使うので取っておく。"""

    def __init__(self, d):
        self.d, self.cache = d, {}

    def get(self, kind, h):
        if (kind, h) not in self.cache:
            i = np.arange(len(self.d.days))
            self.cache[kind, h] = basket(self.d, i, i + h, kind)
        return self.cache[kind, h]

    def yard(self, kind, h, buys, drop=None, lo=SPAN, hi=SPAN):
        """物差し。buys の日と drop の日を除いた、前 lo・後 hi 営業日の平均。"""
        w = self.get(kind, h).copy()
        n = len(w)
        w[buys[(buys >= 0) & (buys < n)]] = np.nan
        if drop is not None:
            w[drop] = np.nan
        f = np.isfinite(w)
        s, c = np.r_[0, np.cumsum(np.where(f, w, 0))], np.r_[0, np.cumsum(f)]
        a, b = np.clip(buys - lo, 0, n), np.clip(buys + hi + 1, 0, n)
        k = c[b] - c[a]
        return np.where(k > 0, (s[b] - s[a]) / np.maximum(k, 1), np.nan)


# ---- 主張A ----

def anchors(days):
    """月末 L1 の位置、四半期末の位置、長い休みの前の最後の日、米国の休みのあとの日 D。"""
    m = np.asarray(days.year * 12 + days.month)
    last = np.flatnonzero(np.r_[m[1:] != m[:-1], True])
    q = np.array([i for i in last if days[i].month % 3 == 0])
    span = np.diff(days.to_numpy()).astype("timedelta64[D]").astype(int) - 1
    hol = np.flatnonzero(span >= 4)
    us = weekdays(US_CLOSED, "1999-12-20", END + pd.Timedelta(days=5))
    real = us.difference(pd.DatetimeIndex(US_ADHOC))

    def quiet(s, i):                                            # 前の東京の営業日の朝から、この日の朝までに終わった米国の取引がない
        return s.searchsorted(days[i]) == s.searchsorted(days[i - 1])
    D = np.array([i for i in range(1, len(days)) if quiet(us, i) and quiet(real, i)])
    return dict(L=last[:-1], Q=q[:-1], H=hol, D=D)                # 2019年12月の月末は入れない


def move(d, L):
    """前の月末の終値から、後ろから5番目の営業日の終値まで（全銘柄の平均）。L の2つ目から。"""
    a, b = L[:-1], L[1:] - 4
    r = basket(d, a, b, "C")
    return np.where(b > a, r, np.nan)                             # ずらした試験で、期間がつながらないものを除く


def thirteen(d, w, a, s=None):
    """13通りの取引。戻り値は 名前 → (買う日, 時間帯, 日数, 向き, 値動き)。s は、位置をずらす関数（試験用）。"""
    n = len(d.days)
    s = s or (lambda x, which: x)
    L, Q, H, D = (s(a[k], k) for k in "LQHD")
    out = {}

    def add(name, i, kind, h, side, keep=None):
        i = np.asarray(i)
        ok = (i >= 0) & (i + h < n)
        if keep is not None:
            ok &= keep
        i = i[ok]
        out[name] = (i, kind, h, side, w.get(kind, h)[i])

    add("18-1", L - 1, "C", 4, 1), add("18-2", L, "C", 1, 1), add("18-3", L, "C", 7, 1)
    mv = np.r_[np.nan, move(d, L)]
    add("19-1", L - 3, "O", 3, 1, mv <= -0.03), add("19-2", L - 3, "O", 3, -1, mv >= 0.03)
    qv = np.r_[np.nan, move(d, Q)]
    side = np.where(qv <= -0.05, 1, -1)
    ok = np.isfinite(qv) & (np.abs(qv) >= 0.05) & (Q - 3 >= 0) & (Q < n)
    out["19-3"] = (Q[ok] - 3, "O", 3, side[ok], w.get("O", 3)[Q[ok] - 3])
    add("21-1", H - 3, "C", 3, -1), add("21-2", H, "C", 1, 1), add("21-3", H, "C", 5, 1)
    add("22-1", D, "O", 0, 1), add("22-2", D - 1, "C", 1, 1), add("22-3", D, "C", 1, 1)
    day = np.where((D >= 0) & (D < n), w.get("O", 0)[np.clip(D, 0, n - 1)], np.nan)
    add("22-4", D + 1, "O", 2, 1, day < 0)
    return out


def excess(d, w, trade, cost=COST, by_month=True, **kw):
    i, kind, h, side, r = trade
    x = side * (r - w.yard(kind, h, i, **kw)) - cost
    if not by_month:
        return x
    k = np.isfinite(x)
    return pd.Series(x[k]).groupby(d.month[i[k]]).mean().to_numpy()


def matched(d, w, i, K, x, monthends, near=True):
    """厳しい物差し：月末と重ならない日で、同じ日数 K に同じくらい下げたあと、同じ買い方をした平均。"""
    t = np.arange(len(d.days))
    far = np.min(np.abs(t[:, None] - (monthends - 4)[None, :]), axis=1) > 3     # 買ってから売るまでが、どの月末の取引とも重ならない
    fwd = np.r_[w.get("O", 3)[1:], np.nan]                                       # t の翌日の始値で買う
    out, num, cache = [], [], {}
    for b, k, m in zip(i, K, x):
        if k not in cache:
            cache[k] = basket(d, t - k, t, "C")
        f = cache[k]
        ok = far & (np.abs(t - (b - 1)) <= SPAN) & (np.nan_to_num(f, nan=1) <= -0.03) & np.isfinite(fwd)
        if near:
            ok &= np.abs(np.nan_to_num(f, nan=9) - m) <= max(0.01, abs(m) / 4)
        num.append(int(ok.sum()))
        out.append(fwd[ok].mean() if ok.sum() >= 5 else np.nan)
    return np.array(out), np.array(num)


def simulate(d, w, a, mode, n_sim, rng, seen):
    """暦をずらして13通りを作り直し、良い向きの t値の最大を記録する。"""
    n = len(d.days)
    rec = []
    for _ in range(n_sim):
        if mode == "all":
            k = int(rng.integers(20, n - 20))
            f = lambda x, which, k=k: (x + k) % n
        else:
            jit = {z: a[z] + rng.integers(5, 16, len(a[z])) * rng.choice([-1, 1], len(a[z])) for z in "LHD"}
            at = dict(zip(a["L"], jit["L"]))
            f = lambda x, which, at=at, jit=jit: np.array([at[v] for v in x]) if which == "Q" else jit[which]
        tr = {c: v for c, v in thirteen(d, w, a, f).items() if len(v[0])}
        net = {c: tstat(excess(d, w, v)) for c, v in tr.items()}
        gro = {c: tstat(excess(d, w, v, cost=0)) for c, v in tr.items()}
        good = lambda z, col: max((v[col] for v in z.values() if v["n"] >= 10 and np.isfinite(v[col])), default=np.nan)
        rec.append((good(net, "t"), good(gro, "t"), good(net, "mean"), net["19-1"]["t"], net["19-1"]["mean"], gro["19-1"]["t"]))
    r = pd.DataFrame(rec, columns=["max_net", "max_gross", "max_mean", "t19", "m19", "g19"])
    p = lambda col, v: f"{(r[col] >= v).mean() * 100:.1f}%"
    net, gro = seen["net"], seen["gross"]
    return r, [["19-1 だけ：費用込みの t値", nm(net["t"]), nm(r["t19"].mean()), p("t19", net["t"])],
               ["19-1 だけ：費用込みの平均", pc(net["mean"]), pc(r["m19"].mean()), p("m19", net["mean"])],
               ["19-1 だけ：費用の前の t値", nm(gro["t"]), nm(r["g19"].mean()), p("g19", gro["t"])],
               ["**13通りの最大：費用込みの t値**", nm(net["t"]), nm(r["max_net"].mean()), p("max_net", net["t"])],
               ["**13通りの最大：費用の前の t値**", nm(gro["t"]), nm(r["max_gross"].mean()), p("max_gross", gro["t"])],
               ["13通りの最大：費用込みの平均", pc(net["mean"]), pc(r["max_mean"].mean()), p("max_mean", net["mean"])]]


def part_a(d, n_sim):
    w, a = Windows(d), anchors(d.days)
    tr = thirteen(d, w, a)
    L = ["## 主張A（19-1 下げた月の月末）", "", "### A-1 作り直した13通り（費用込みの差。月ごと）", ""]
    rows = []
    for c, v in tr.items():
        s12 = tstat(excess(d, w, v, by_month=False)[np.asarray(d.days.year[v[0]] >= 2012)])
        rows.append(line(c, tstat(excess(d, w, v)), [pc(tstat(excess(d, w, v, cost=0))["mean"]), f"{pc(s12['mean'])}（{nm(s12['t'])}、{s12['n']}）"]))
    L += table(LINE + ["費用の前", "2012年〜（t値、回数）"], rows)
    ev = tr["19-1"]
    i, r = ev[0], ev[4]
    x = excess(d, w, ev, by_month=False)
    k = np.isfinite(x)
    dead = [str(d.days[j].date()) for j in i[~k]]
    i, r, x = i[k], r[k], x[k]
    yard = r - x - COST
    lag = dict(zip(a["L"][1:], a["L"][:-1]))
    prev = np.array([lag[j + 3] for j in i])
    K, sig = (i - 1) - prev, basket(d, prev, i - 1, "C")
    base = tstat(x)
    seen = dict(net=base, gross=tstat(x + COST))
    L += [f"主張は {pc(CLAIM_A[0])}、t値 {CLAIM_A[1]}、{CLAIM_A[2]}回。こちらは **{pc(base['mean'])}、t値 {nm(base['t'])}、{base['n']}回**。",
          f"株価の記録が欠けて数えられなかった回の買う日：{'、'.join(dead) or 'なし'}。", ""]

    L += ["### A-2 物差しを変える", ""]
    over = np.unique(np.concatenate([a["L"] - 3 + z for z in range(-3, 4)]))
    over = over[(over >= 0) & (over < len(d.days))]
    rows = [line("提案どおり", base),
            line("買う前の250日だけを物差しにする（先の日を使わない）", tstat(excess(d, w, ev, hi=0))),
            line("月末の取引と重なる日を、物差しから全部外す", tstat(excess(d, w, ev, drop=over))),
            line("物差しなし（値動きそのもの − 費用）", tstat(r - COST))]
    for name, near in (("月末でない時期に、同じ日数で3%以上下げたあと", False), ("同じ、下げ幅も近いものだけ", True)):
        y, num = matched(d, w, i, K, sig, a["L"], near)
        rows.append(line(f"**物差し：{name}**（費用の前）", tstat(r - y)))
        rows.append(line("　その月末でない側は、ふつうの物差しより良いか（費用の前）", tstat(y - yard)))
        L += [f"- {name}：比べる日の数は、1回あたり中央値 {np.median(num):.0f}日。5日に満たず比べられなかった回 {int((num < 5).sum())}。"]
    L += ["- 上の2つの厳しい物差しは、どちらの側にも同じ費用がかかるので、費用を引いていない（月末であることの上乗せだけを見る）。", ""]
    L += table(LINE, rows)

    L += ["### A-3 月末から日をずらす（同じ決まりを、月末でない日に当てる）", "", "0のところだけが高いなら、月末に意味がある。ずらすと合図の日数はそのまま、月が変わるだけ。", ""]
    rows, prof = [], {}
    for s in range(-15, 11):
        prof[s] = tstat(excess(d, w, thirteen(d, w, a, lambda z, which, s=s: z + s)["19-1"]))
        rows.append(line(f"{s:+d}日" if s else "**0（月末）**", prof[s]))
    L += table(LINE, rows)
    rank = sorted(prof, key=lambda s: -prof[s]["mean"])
    L += [f"平均の大きい順：{'、'.join('%+d日 %s' % (s, pc(prof[s]['mean'])) for s in rank[:5])}。", ""]

    L += ["### A-4 少数の暴落に集まっていないか", ""]
    o = np.argsort(-x)
    ym = pd.PeriodIndex(d.days[i], freq="M")
    yr = np.asarray(d.days.year[i])
    by = pd.Series(x).groupby(yr).mean()
    rows = [line("そのまま", base)] + [line(f"良い{z}回を除く", tstat(x[o[z:]])) for z in (1, 2, 3, 5, 10)]
    rows += [line("悪い3回と良い3回を除く", tstat(np.sort(x)[3:-3])), line(f"良い年（{by.idxmax()}年）を除く", tstat(x[yr != by.idxmax()])),
             line("2008年を除く", tstat(x[yr != 2008])), line("年ごとにまとめてから（1年を1つの値）", tstat(by))]
    gap = np.r_[True, np.diff(np.asarray(ym.year * 12 + ym.month)) > 2]
    rows += [line("続いた下げをまとめて（2か月以内に続く月は1つの出来事）", tstat(pd.Series(x).groupby(np.cumsum(gap)).mean()))]
    rows += [line("2000〜2005年", tstat(x[yr <= 2005])), line("2006〜2011年", tstat(x[(yr >= 2006) & (yr <= 2011)])), line("2012年〜", tstat(x[yr >= 2012])), line("費用2倍", tstat(x - COST))]
    L += table(LINE, rows)
    daily = pd.Series(np.r_[np.nan, w.get("C", 1)[:-1]])          # その日に終わる1日の値動き
    z = tstat(x / (daily.rolling(60, min_periods=40).std().to_numpy()[i - 1] * 2))
    L += [f"その前の60日の荒さで割ってから平均すると（荒い時期の1回が、数字を支配しないようにする）：t値 {nm(z['t'])}。",
          f"良い5回で、差の合計の {x[o[:5]].sum() / x.sum() * 100:.0f}%。良い10回で {x[o[:10]].sum() / x.sum() * 100:.0f}%。", "", "全部の回（差の大きい順）：", ""]
    L += table(["月", "月末前までの下げ", "値動き（4日間、費用の前）", "物差し", "費用込みの差", "買う日の始値が壊れた月か"],
               [[str(ym[j]), pc(sig[j], 1), pc(r[j]), pc(yard[j]), pc(x[j]), "はい" if d.bad_day[i[j]] else ""] for j in o])

    L += ["### A-5 壊れた始値と、買う値段", ""]
    fine = ~d.bad_day[ev[0]]
    clean = (ev[0][fine], *ev[1:4], ev[4][fine])
    rows = [line("そのまま", base), line("壊れた月に買った回だけ", tstat(x[d.bad_day[i]])),
            line("壊れた月を、取引からも物差しからも除く", tstat(excess(d, w, clean, drop=np.flatnonzero(d.bad_day))))]
    for name, b, h in (("始値を使わない：後ろから5番目の日の終値で買う", i - 1, 4), ("始値を使わない：後ろから4番目の日の終値で買う", i, 3)):
        rows.append(line(name, tstat(excess(d, w, (b, "C", h, 1, w.get("C", h)[b])))))
    if d.n225 is not None:
        for name, b, h in (("日経平均：後ろから5番目の日の終値で買う", i - 1, 4), ("日経平均：後ろから4番目の日の終値で買う", i, 3)):
            w2 = Windows(d)
            w2.cache["N", h] = np.r_[d.n225[h:] / d.n225[:-h] - 1, np.full(h, np.nan)]
            rows.append(line(name, tstat(excess(d, w2, (b, "N", h, 1, w2.cache["N", h][b])))))
    L += table(LINE, rows)

    L += ["### A-6 下げの大きさを変える（大きく下げた月ほど、よく戻るか）", "", "この表だけ、物差しから全部の月の買う日を外している。", ""]
    mv, b = np.r_[np.nan, move(d, a["L"])], a["L"] - 3
    e = w.get("O", 3)[b] - w.yard("O", 3, b) - COST
    rows = [line(n_, tstat(e[(mv > lo) & (mv <= hi)])) for n_, lo, hi in
            (("-10% 以下", -1, -0.10), ("-10〜-5%", -0.10, -0.05), ("-5〜-3%", -0.05, -0.03), ("-3〜-1.5%", -0.03, -0.015), ("-1.5〜0%", -0.015, 0), ("0〜+3%", 0, 0.03), ("+3% より上", 0.03, 9))]
    L += table(LINE, rows)

    L += ["### A-7 効果がないときに、偶然これだけの数字が出る割合", ""]
    for mode, name in (("all", "暦の全体を、同じ日数だけずらす（1回ごとに違う日数）"), ("each", "月や休みごとに、別々に前か後ろへ5〜15営業日ずらす（同じ荒れた時期の中で、日だけを変える）")):
        _, rows = simulate(d, w, a, mode, n_sim, np.random.default_rng(20261224), seen)
        L += [f"**{name}**、{n_sim}回：", ""] + table(["", "実際の 19-1", "ずらした場合の平均", "実際の 19-1 以上になった割合"], rows)
    return L


# ---- 主張B ----

def around(x):
    """印の付いた日と、その前後1日。"""
    z = np.zeros((1, x.shape[1]), bool)
    return x | np.vstack([x[1:], z]) | np.vstack([z, x[:-1]])


def play(d, limit=-0.05, cost=COST, days=None, use=None, yard_use=None, mid=False):
    """その株だけの離れ方が limit 以下の始値で買い、その日の終値で売る。use：売買してよい（日×銘柄）。yard_use：物差しと朝の中央値に入れてよい。"""
    r = d.C / d.O - 1
    ok = np.isfinite(d.gap) & np.isfinite(r)
    yk = ok if yard_use is None else ok & yard_use
    rows = []
    for t in range(1, len(d.days)):
        if (days is not None and not days[t]) or yk[t].sum() < MIN_NAMES:
            continue
        g = d.gap[t] - np.median(d.gap[t][yk[t]])
        pick = ok[t] & (np.nan_to_num(g, nan=1) <= limit)
        if use is not None:
            pick &= use[t]
        if pick.any():
            base = np.median(r[t][yk[t]]) if mid else r[t][yk[t]].mean()
            rows += [(t, j, r[t, j], r[t, j] - base - cost) for j in np.flatnonzero(pick)]
    return pd.DataFrame(rows, columns=["t", "j", "raw", "ex"])


def months_of(d, q):
    day = q.groupby("t")["ex"].mean()
    return day.groupby(d.month[day.index.to_numpy(int)]).mean()


def part_b(d, p):
    good, late, year = ~d.bad_day, np.asarray(d.days.year >= 2012), np.asarray(d.days.year)
    stale_name = np.zeros_like(d.same)                           # 銘柄ごとに、その月の半分以上の日で始値＝前日の終値
    for m in np.unique(d.month):
        k = d.month == m
        stale_name[k] = (d.same[k].sum(0) / np.maximum(np.isfinite(d.gap[k]).sum(0), 1) >= 0.5)[None, :]
    ac = np.zeros_like(d.same)                                    # 権利落ちと分割の日と、その前後1日
    for df in (p.dividends, p.splits):
        if df is not None:
            ac |= around(df[d.codes].reindex(d.days).fillna(0).to_numpy() != 0)
    q = play(d)
    s = tstat(months_of(d, q))
    allq = {"そのまま": q, "壊れた月だけ": play(d, days=~good), "**壊れた月を除く**": play(d, days=good),
            "壊れた月と、銘柄×月で壊れているものを除く（取引と物差しから）": play(d, days=good, use=~stale_name, yard_use=~stale_name),
            "始値＝前日の終値の値を、物差しから除く（全期間）": play(d, yard_use=~d.same),
            "**2012年〜**": play(d, days=late), "2000〜2011年、壊れた月を除く": play(d, days=~late & good),
            "壊れた月を除く、費用2倍": play(d, days=good, cost=2 * COST), "壊れた月を除く、物差しを真ん中の値に": play(d, days=good, mid=True),
            "壊れた月と、権利落ち・分割の前後1日を除く": play(d, days=good, use=~ac), "2012年〜、権利落ち・分割の前後1日を除く": play(d, days=late, use=~ac)}
    L = ["## 主張B（50-2 大きく安く始まった株）", "",
         f"主張は {pc(CLAIM_B[0])}、t値 {CLAIM_B[1]}、{CLAIM_B[2]}か月。こちらは **{pc(s['mean'])}、t値 {nm(s['t'])}、{s['n']}か月**（{len(q)}回、{q['t'].nunique()}日）。", "",
         "### B-1 条件を変えた場合（費用込み、月ごと）", ""]
    L += table(LINE + ["取引の回数", "1回ごとの平均", "1回ごとの真ん中の値"], [line(k, tstat(months_of(d, v)), [len(v), pc(v["ex"].mean()), pc(v["ex"].median())]) for k, v in allq.items()])

    c = allq["**壊れた月を除く**"]
    mon = months_of(d, c)
    yy = mon.groupby(np.asarray(mon.index) // 100)
    o = mon.sort_values(ascending=False)
    L += ["### B-2 年ごと（壊れた月を除く。1か月を1つの値）", ""] + table(["年", "月の数", "平均"], [[y, len(g), pc(g.mean())] for y, g in yy])
    L += table(LINE, [line("壊れた月を除く", tstat(mon)), line("さらに、良い3か月を除く", tstat(o[3:])), line("さらに、良い10か月を除く", tstat(o[10:])), line("年ごとにまとめてから", tstat(yy.mean()))])

    t_, j_ = c["t"].to_numpy(int), c["j"].to_numpy(int)
    full = np.abs((1 + c["raw"].to_numpy()) * (1 + d.gap[t_, j_]) - 1) < 0.01        # 終値が、前日の終値の±1%に戻った
    high = d.O > d.H * (1 + 1e-6)
    cut, e, yr = max(1, int(len(c) * 0.05)), c["ex"].sort_values(), year[t_]
    L += ["### B-3 記録の誤りの疑い", "",
          f"- 始値が、その日の高値より高い（ありえない）記録：全体で {int(high.sum())}件。うち50-2の取引 {int(high[q['t'].to_numpy(int), q['j'].to_numpy(int)].sum())}件。",
          f"- 安く始まって、終値がほぼ前日の終値（±1%）に戻った取引は {full.mean() * 100:.0f}%。その取引の平均 {pc(c['ex'][full].mean())}、それ以外の平均 {pc(c['ex'][~full].mean())}。始値の誤りなら、この形になる（本当に戻った場合も同じ形なので、決め手ではない）。",
          f"- 差の大きい上位5%（{cut}回）を除いた1回ごとの平均：{pc(e[:-cut].mean())}。上下5%ずつを除くと {pc(e[cut:-cut].mean())}。", ""]
    rows = []
    for a, b in ((2000, 2003), (2004, 2007), (2008, 2011), (2012, 2015), (2016, 2019)):
        k = (yr >= a) & (yr <= b)
        rows.append([f"{a}〜{b}年", int(k.sum()), f"{full[k].mean() * 100:.0f}%" if k.any() else "–", pc(c["ex"][k].mean()), pc(c["ex"][k].median())])
    L += table(["期間（壊れた月を除く）", "取引", "ほぼ前日の終値に戻った割合", "1回ごとの平均", "1回ごとの真ん中の値"], rows)
    chance = lambda t: f"{min(12 * 0.5 * math.erfc(t / 2 ** 0.5), 1) * 100:.1f}%"
    L += [f"12通り試したことの割り引き（良い向きに偶然これ以上になる割合 × 12。正規分布で近似）：そのまま {chance(s['t'])}、壊れた月を除く {chance(tstat(mon)['t'])}、2012年〜 {chance(tstat(months_of(d, allq['**2012年〜**']))['t'])}。", ""]
    return L


# ---- F-039 ----

def part_c(p, d):
    spec = importlib.util.spec_from_file_location("rebound", "research/verification/rebound.py")
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)
    codes = p.codes("original")
    C, O = p.closes[codes].to_numpy(float), p.opens[codes].to_numpy(float)
    days = p.closes.index
    M, MO = (x["^N225"].reindex(days).to_numpy(float) for x in (p.index_closes, p.index_opens))
    ym = np.asarray(days.year * 100 + days.month)
    bad = np.isin(ym, list(d.broken))
    ev = {k: [e for e in rb.events(C, O, M, k) if days[e[0]] >= pd.Timestamp("2001-01-01")] for k in rb.DEPTHS}
    depth, how, rule = rb.CHOSEN

    def keep(es, h, test):
        """買う日（判定の次の営業日）が test に合うものだけ。"""
        out = []
        for e in es:
            k = rb.entry_day(C, e[0], e[1], h)
            if k is not None and k + 1 < len(days) and test(k + 1):
                out.append(e)
        return out
    clean = lambda t: not bad[t]
    without = keep(ev[depth], how, clean)
    main_ = {"そのまま（F-039 の再現）": (ev[depth], O), "**壊れた月に買ったものを除く**": (without, O),
             "壊れた月に買ったものだけ": (keep(ev[depth], how, lambda t: bad[t]), O),
             "壊れた月に売ったものも除く": (without, np.where(bad[:, None], np.nan, O)),
             "2007年11月〜2009年5月に買ったものを全部除く": (keep(ev[depth], how, lambda t: not 200711 <= ym[t] <= 200905), O),
             "始値を使わず、同じ日の終値で売買する（全部の月）": (ev[depth], C),
             "2012年〜2019年に買ったもの": (keep(ev[depth], how, lambda t: ym[t] >= 201201), O)}
    L = ["## F-039（外の原因の急落）の点検", "", "15%以上の急落を翌朝の始値で買い、急落前の値段に戻ったら売る（60営業日まで）。元の計算（rebound.py）をそのまま使い、買う日だけを絞った。", ""]
    head = ["", "回数", "四半期", "全銘柄との差（費用込み）", "t値", "損益そのもの（四半期の平均）", "勝ち", "最悪"]
    for cause, title in (("ext", "外の原因"), ("own", "自社の原因（比べるため）")):
        rows = []
        for name, (es, px) in main_.items():
            t = rb.trades(C, px, days, [e for e in es if e[2] == cause], how, rule, p.cost)
            s = rb.summary(t)
            if not s["n"]:
                rows.append([name, 0] + ["–"] * 6)
                continue
            rq = t.groupby(pd.PeriodIndex(t["day"], freq="Q"))["ret"].mean()
            rows.append([name, s["n"], s["q"]["n"], lab.pct(s["q"]["mean"]), lab.num(s["q"]["t"]), lab.pct(rq.mean()), f"{s['win'] * 100:.0f}%", lab.pct(s["worst"], 0)])
        L += [f"### {title}", ""] + table(head, rows)
    L += ["### 翌朝に買って1日だけ持った場合（外の原因、費用の前。F-039 の「目についたこと」の +2.11%）", ""]
    rows = []
    for name, (es, px) in main_.items():
        s = rb.summary(rb.trades(C, px, days, [e for e in es if e[2] == "ext"], "A", "d1", 0.0))
        rows.append([name, s["n"], s["q"]["n"], lab.pct(s["q"]["mean"]), lab.num(s["q"]["t"])])
    L += table(["", "回数", "四半期", "全銘柄との差", "t値"], rows)
    if any(e[2] == "ext" for e in without):
        rows, note = rb.doubts(C, O, M, MO, days, without, how, rule, p.cost)
        L += ["### 疑いの確認（外の原因、壊れた月に買ったものを除く）", ""] + table(rb.HEAD, rows) + [note, ""]
    L += ["### 24通りの選び方は変わるか（外の原因、壊れた月に買ったものを除く）", "", "選んだ決まりが、壊れた始値のおかげで選ばれたのでないかを見る。**新しい決まりを選ぶためではない。**", ""]
    grid = []
    for k in [(a, b, c) for a in rb.DEPTHS for b in rb.ENTRIES for c in rb.EXITS]:
        raw, cln = (rb.summary(rb.trades(C, O, days, [e for e in es if e[2] == "ext"], k[1], k[2], p.cost)) for es in (ev[k[0]], keep(ev[k[0]], k[1], clean)))
        grid.append((k, raw, cln))
    rank = lambda z: {g[0]: r + 1 for r, g in enumerate(sorted(grid, key=lambda g: -(g[z]["q"]["t"] or -9)))}
    r1, r2 = rank(1), rank(2)
    L += table(["決まり", "そのままの差（t値）", "順位", "壊れた月を除いた差（t値）", "順位"],
               [[("**選んだもの** " if k == rb.CHOSEN else "") + f"{k[0] * 100:.0f}%、{rb.ENTRIES[k[1]]}、{rb.EXITS[k[2]]}", f"{lab.pct(x['q']['mean'])}（{lab.num(x['q']['t'])}）", r1[k], f"{lab.pct(y['q']['mean'])}（{lab.num(y['q']['t'])}）", r2[k]] for k, x, y in grid])
    late = sorted(m for m in d.broken if m >= 200906)
    first = next((e for e in sorted(ev[depth]) if ym[min(e[0] + 1, len(days) - 1)] >= 201201), None)
    L += ["### 模擬口座のもと（2012年以降の成績）に、壊れた月は届くか", "",
          f"- 壊れた月のうち、2009年6月より後のもの：{'、'.join(map(str, late)) or 'なし'}。2012年1月より後：{'、'.join(str(m) for m in late if m >= 201201) or 'なし'}（2019年12月まで）。",
          f"- 2012年1月〜2019年12月で、始値＝前日の終値の割合がいちばん高い月：{d.stale[d.stale.index >= 201201].max() * 100:.1f}%。"]
    if first:
        L += [f"- 2012年以降の最初の急落（{days[first[0]].date()}）の原因の計算に使う終値は、{days[max(first[0] - rb.PRE - rb.LOOK, 0)].date()} から。使うのは終値だけで、始値は使わない。"]
    L += ["- 2020年以降の始値の質は、取り分けた年なので読み込んでいない。", ""]
    return L


# ---- 始値の質 ----

def quality(d):
    f = np.isfinite(d.gap)
    near = lambda x: np.abs(np.nan_to_num(x, nan=9)) < 1e-6
    g = pd.DataFrame({"m": d.month, "a": near(d.C / d.prev - 1).sum(1), "b": f.sum(1), "h": (d.O > d.H * (1 + 1e-6)).sum(1), "oc": near(d.O / d.C - 1).sum(1)}).groupby("m").sum()
    L = ["## 始値の記録の質（月ごと）", "", "「始値＝前日の終値」は、ふだんでも値段の刻みのために数%ある。10% を超える月だけを並べる。", ""]
    L += table(["月", "始値＝前日の終値", "終値＝前日の終値", "始値＝同じ日の終値", "始値が高値より高い件数"],
               [[m, f"{v * 100:.0f}%", f"{g['a'][m] / g['b'][m] * 100:.0f}%", f"{g['oc'][m] / g['b'][m] * 100:.0f}%", int(g["h"][m])] for m, v in d.stale[d.stale > 0.10].items()])
    y = d.stale.groupby(np.asarray(d.stale.index) // 100)
    L += table(["年", "始値＝前日の終値の割合（月の真ん中の値）", "いちばん高い月"], [[k, f"{v.median() * 100:.1f}%", f"{v.max() * 100:.1f}%"] for k, v in y])
    gone = d.days[d.count < MIN_NAMES]
    L += [f"線（{BROKEN * 100:.0f}%）を超えた月：{len(d.broken)}。{'、'.join(map(str, sorted(d.broken)))}。",
          f"記録が{MIN_NAMES}銘柄に満たない営業日：{len(gone)}日（{'、'.join(str(x.date()) for x in gone)}）。", ""]
    return L


def main():
    args = sys.argv[1:] or ["quality"]
    p, d = load()
    n = int(args[1]) if len(args) > 1 else 3000
    L = [f"# 19-1 と 50-2 の独立の点検（{'始値の質だけ' if args[0] == 'quality' else '2019年まで'}）", "",
         f"Claude（監査役）、{lab._today()}。株価は Yahoo Finance（{p.meta.get('fetched_on')} 取得）、{d.days[0].date()}〜{d.days[-1].date()}、もとからの {len(d.codes)} 銘柄。2020年以降は読み込んでいない。**過去の動きであり、将来を保証しない。売買はしていない。**",
         "決まりは提案017・018の文章。計算は `research/verification/edges_audit.py`（元のスクリプトを見ずに作り直した）。t値は、平均が偶然のぶれの何倍かを示す（2で「偶然としては珍しい」、3で「かなり珍しい」）。", ""]
    L += quality(d)
    if args[0] == "run":
        L += part_a(d, n) + part_b(d, p) + part_c(p, d)
    path = f"research/verification/{lab._today()}-edges-audit-{args[0]}.md"
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
