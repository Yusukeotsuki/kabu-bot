"""「売らざるを得ない売り」が終わったあとを買う（提案013）

書いた人：Claude、2026-12-23。決まりは research/proposals/013-forced-selling.md（結果を見る前に固定）。

    tools/lab.sh research/verification/forced_selling.py -- dev        2019年までだけ。10通りを全部出す
    tools/lab.sh research/verification/forced_selling.py -- confirm    合格した候補（PASSED）だけを、2020年以降で1回だけ
"""
import sys

import numpy as np
import pandas as pd

from kabu import lab
from kabu.runner import load_config, settled_cutoff

DEPTHS, WAVE_HOLDS, SURGE, WAIT, BLACKOUT, TWINS = (-0.20, -0.30), (20, 60), 2.0, 40, 60, 5
DATES, DATE_HOLDS, YEAR, FIFTH = {12: "12月（個人の税金）", 3: "3月末（決算期末）", 9: "9月末（中間期末）"}, (20, 40), 250, 0.2
RECENT = pd.Timestamp("2012-01-01")
PASSED = ()          # dev で合格した候補。("wave", 深さ, 日数) か ("date", 月, 日数)。2020年以降を見る前に書く


# ---- 仮説1 ----

def holders(C, V):
    """(持ち主の損益, 5日の出来高, その前の60日の出来高)。どれも、その日までの値だけで決まる。"""
    c, v = pd.DataFrame(C), pd.DataFrame(V).where(pd.DataFrame(V) > 0)
    v = v.where(c.notna())
    paid = (c * v).rolling(250, min_periods=200).sum() / v.rolling(250, min_periods=200).sum()
    return (c / paid - 1).to_numpy(), v.rolling(5, min_periods=4).mean().to_numpy(), v.rolling(60, min_periods=40).mean().shift(5).to_numpy()


def waves(C, V, depth):
    """損切りの波。(銘柄, 始まりの日, 終わりの日か None)。"""
    loss, v5, base = holders(C, V)
    out = []
    for j in range(C.shape[1]):
        last = -10 ** 6
        for i in np.where((loss[:, j] <= depth) & (v5[:, j] >= SURGE * base[:, j]))[0]:
            if i - last < BLACKOUT:
                continue
            last, end = i, None
            for d in range(i + 5, min(i + WAIT, len(C) - 1) + 1):
                calm = v5[d, j] <= np.nanmax(v5[i:d + 1, j]) / 2
                if calm and np.nanmin(C[d - 4:d + 1, j]) >= np.nanmin(C[i:d - 4, j]):
                    end = d
                    break
            out.append((j, int(i), end))
    return out


def trade(O, past, k, j, hold, cost):
    """k の日に決め、翌日の始値で買い、hold 営業日後の始値で売る。past は、この1年の騰落（似た銘柄を選ぶのに使う）。"""
    if k is None or k + 1 + hold >= len(O):
        return None
    every = O[k + 1 + hold] / O[k + 1] - 1
    ok = np.isfinite(every)
    if not ok[j] or ok.sum() < 20:
        return None
    net = lambda c: (1 + every[j]) * (1 - c) / (1 + c) - 1
    gap = np.where(ok & np.isfinite(past[k]), np.abs(past[k] - past[k, j]), np.inf)
    gap[j] = np.inf
    twin = np.argsort(gap, kind="stable")[:TWINS]
    twin = every[twin].mean() if np.isfinite(gap[twin]).all() else np.nan
    return dict(ret=net(cost), ex=net(cost) - every[ok].mean(), ex2=net(2 * cost) - every[ok].mean(), twin=net(cost) - twin)


def frame(rows):
    return pd.DataFrame(rows, columns=["day", "ret", "ex", "ex2", "twin"])


def wave_trades(O, days, past, ws, hold, cost, start, at="end"):
    rows = []
    for j, s, e in ws:
        k = e if at == "end" else s
        t = trade(O, past, k, j, hold, cost)
        if t and days[k] >= start:
            rows.append(dict(day=days[k], **t))
    return frame(rows)


def by_quarter(d, col):
    return d.groupby(pd.PeriodIndex(d["day"], freq="Q"))[col].mean() if len(d) else pd.Series(dtype=float)


# ---- 仮説2 ----

def decision_days(days):
    """(日の番号, 月) の一覧。12月は、その年の損益に入る最後の売買の日。ほかの月は最後の営業日。月の途中で終わるデータの最後の月は使わない。"""
    out, key = [], days.year * 100 + days.month
    for ym in sorted(set(key)):
        last = int(np.where(key == ym)[0][-1])
        if last == len(days) - 1:
            continue
        y, m = divmod(int(ym), 100)
        out.append((last - (3 if y <= 2018 else 2) if m == 12 else last, m))
    return out


def losers(past, k, ok):
    """この1年の騰落が悪い方から5分の1。"""
    use = np.where(ok & np.isfinite(past[k]))[0]
    return use[np.argsort(past[k, use], kind="stable")[:int(len(use) * FIFTH)]] if len(use) >= 40 else use[:0]


def date_trades(C, O, days, past, hold, cost, start):
    rows = []
    for k, m in decision_days(days):
        if days[k] < start or k + 1 + hold >= len(O):
            continue
        every = O[k + 1 + hold] / O[k + 1] - 1
        ok = np.isfinite(every)
        who = losers(past, k, ok)
        if not len(who):
            continue
        g, a = every[who].mean(), every[ok].mean()
        net = lambda c: (1 + g) * (1 - c) / (1 + c) - 1
        before = C[k] / C[k - 15] - 1
        early = losers(past, k - 15, np.isfinite(before))
        rows.append(dict(day=days[k], month=m, ret=net(cost), ex=net(cost) - a, ex2=net(2 * cost) - a,
                         before=before[early].mean() - np.nanmean(before) if len(early) else np.nan))
    return pd.DataFrame(rows, columns=["day", "month", "ret", "ex", "ex2", "before"])


def gap(a, b):
    """平均の差と t値（ばらつきが違ってもよい形）。"""
    a, b = np.asarray(a.dropna(), float), np.asarray(b.dropna(), float)
    if len(a) < 3 or len(b) < 3:
        return dict(n=len(a), mean=None, t=None)
    return dict(n=len(a), mean=float(a.mean() - b.mean()), t=float((a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))))


# ---- まとめ ----

def judge(ex, ex2, recent, why):
    """合格の線。(合否, 落ちた理由)"""
    s, s2, r = lab.stats(ex), lab.stats(ex2), lab.stats(recent)
    bad = []
    if s["mean"] is None or s["mean"] < 0.005:
        bad.append("差が+0.5未満")
    if s["t"] is None or s["t"] < 2.8:
        bad.append("t値が2.8未満")
    if s2["mean"] is None or s2["mean"] <= 0:
        bad.append("費用2倍でマイナス")
    if r["mean"] is None or r["mean"] <= 0:
        bad.append("2012年以降でマイナス")
    if why["mean"] is None or why["mean"] <= 0 or why["t"] is None or why["t"] < 2.0:
        bad.append("仕組みの確認")
    return not bad, "、".join(bad)


cell = lambda s: f"{lab.pct(s['mean'])}（{lab.num(s['t'])}）"


def wave_row(name, d):
    q, q2, tw = by_quarter(d, "ex"), by_quarter(d, "ex2"), lab.stats(by_quarter(d, "twin"))
    rec = by_quarter(d[d["day"] >= RECENT], "ex")
    ok, bad = judge(q, q2, rec, tw)
    s = lab.stats(q)
    return ok, [name, len(d), s["n"], cell(s), lab.pct(lab.stats(q2)["mean"]), cell(lab.stats(rec)), cell(tw), lab.pct(d["ret"].mean() if len(d) else None),
                f"{(d['ret'] > 0).mean() * 100:.0f}%" if len(d) else "–", "合格" if ok else bad]


def date_row(name, d, month):
    mine, other = d[d["month"] == month], d[~d["month"].isin(DATES)]
    g = gap(mine["ex"], other["ex"])
    ok, bad = judge(mine["ex"], mine["ex2"], mine.loc[mine["day"] >= RECENT, "ex"], g)
    return ok, [name, len(mine), cell(lab.stats(mine["ex"])), lab.pct(lab.stats(mine["ex2"])["mean"]), cell(lab.stats(mine.loc[mine["day"] >= RECENT, "ex"])),
                cell(g), lab.pct(mine["ret"].mean() if len(mine) else None), cell(lab.stats(mine["before"])), "合格" if ok else bad]


W_HEAD = ["", "回数", "四半期", "全銘柄との差（t値）", "費用2倍", "2012年〜（t値）", "似た下げの銘柄との差（t値）", "損益そのもの", "勝ち", "判定"]
D_HEAD = ["", "回数", "全銘柄との差（t値）", "費用2倍", "2012年〜（t値）", "ほかの月との差（t値）", "損益そのもの", "直前15日の売られ方（t値）", "判定"]


def again(C, O, V, days, start, cost):
    """別の書き方での検算：深さ-20%・20日後の「差」の平均と回数、12月・20日後の年ごとの差を、1件ずつ素直に数え直す。"""
    got = []
    for j in range(C.shape[1]):
        last = None
        for i in range(199, len(C)):
            if last is not None and i - last < BLACKOUT:
                continue
            c, v = C[max(i - 249, 0):i + 1, j], V[max(i - 249, 0):i + 1, j]
            use = np.isfinite(c) & np.isfinite(v) & (v > 0)
            if use.sum() < 200 or not np.isfinite(C[i, j]) or not C[i, j] / (np.sum(c[use] * v[use]) / np.sum(v[use])) - 1 <= -0.20:
                continue
            mean = lambda a, b, need: (lambda x: x.mean() if len(x) >= need else np.nan)(np.array([V[t, j] for t in range(a, b + 1) if t >= 0 and np.isfinite(C[t, j]) and np.isfinite(V[t, j]) and V[t, j] > 0]))
            if not mean(i - 4, i, 4) >= 2 * mean(i - 64, i - 5, 40):
                continue
            last, top, low = i, max([x for x in (mean(t - 4, t, 4) for t in range(i, i + 5) if t < len(C)) if x == x], default=np.nan), None
            for d in range(i + 5, i + 41):
                if d >= len(C):
                    break
                now = mean(d - 4, d, 4)
                top = np.nanmax([top, now])
                old, new = C[i:d - 4, j], C[d - 4:d + 1, j]
                if now <= top / 2 and np.nanmin(new) >= np.nanmin(old):
                    if days[d] >= start and d + 21 < len(O) and np.isfinite(O[d + 1, j]) and np.isfinite(O[d + 21, j]):
                        r = [O[d + 21, x] / O[d + 1, x] - 1 for x in range(C.shape[1])]
                        got.append((days[d], O[d + 21, j] * (1 - cost) / (O[d + 1, j] * (1 + cost)) - 1 - np.nanmean(r)))
                    break
    dec = {}
    for y in sorted(set(days.year)):
        ks = [t for t, x in enumerate(days) if x.year == y and x.month == 12]
        if not ks or ks[-1] + 1 >= len(days):
            continue
        k = ks[-1] - (3 if y <= 2018 else 2)
        if k < 250 or days[k] < start or k + 21 >= len(O):
            continue
        r = {x: O[k + 21, x] / O[k + 1, x] - 1 for x in range(C.shape[1])}
        r = {x: a for x, a in r.items() if np.isfinite(a)}
        rank = sorted((C[k, x] / C[k - 250, x], x) for x in r if np.isfinite(C[k, x] / C[k - 250, x]))
        who = [x for _, x in rank[:int(len(rank) * 0.2)]]
        dec[y] = (1 + np.mean([r[x] for x in who])) * (1 - cost) / (1 + cost) - 1 - np.mean(list(r.values()))
    return pd.DataFrame(got, columns=["day", "ex"]), pd.Series(dec, dtype=float)


def report(panel, mode):
    codes = panel.codes("original")
    C, O, V = (x[codes].to_numpy(float) for x in (panel.closes, panel.opens, panel.volumes))
    days, cost = panel.closes.index, panel.cost
    start = pd.Timestamp("2001-01-01" if mode == "dev" else lab.HOLDOUT_FROM)
    past = np.full_like(C, np.nan)
    past[YEAR:] = C[YEAR:] / C[:-YEAR] - 1
    rep = lab.Report(f"forced-selling-{mode}", "「売らざるを得ない売り」が終わったあとを買う" + ("（2019年まで）" if mode == "dev" else "（2020年以降で1回だけ）"), panel,
                     question="損切りの波や、期末の損出しが終わったあとに買うと、全銘柄の平均より良いか。",
                     rules=["決まりは research/proposals/013-forced-selling.md。結果を見る前にコミットした。", "候補は10通り。合格は、差 +0.5ポイント以上、t値2.8以上、費用2倍でもプラス、2012年以降だけでもプラス、仕組みの確認（t値2.0以上）。",
                            "合格したものだけを、2020年以降で1回だけ見る。"])
    ws = {d: waves(C, V, d) for d in DEPTHS}
    won = []
    rep.h("仮説1：損切りの波のあと")
    if mode == "dev":
        rep.p("、".join(f"深さ {d * 100:.0f}%：波 {len(w)}回、うち終わりが見つかったもの {sum(e is not None for _, _, e in w)}回" for d, w in ws.items()) + "。")
    rows, side = [], []
    for d in DEPTHS:
        for h in WAVE_HOLDS:
            if mode == "confirm" and ("wave", d, h) not in PASSED:
                continue
            ok, r = wave_row(f"{d * 100:.0f}%、{h}日後に売る", wave_trades(O, days, past, ws[d], h, cost, start))
            rows.append(r)
            won += [("wave", d, h)] if ok else []
            side.append(wave_row(f"{d * 100:.0f}%、{h}日後に売る", wave_trades(O, days, past, ws[d], h, cost, start, at="start"))[1][:-1])
    rep.table(W_HEAD, rows)
    if side:
        rep.p("参考：波の始まりで、すぐ買った場合（候補ではない）")
        rep.table(W_HEAD[:-1], side)
    rep.h("仮説2：期末の損出しのあと")
    rows = []
    for h in DATE_HOLDS:
        d = date_trades(C, O, days, past, h, cost, start)
        for m, name in DATES.items():
            if mode == "confirm" and ("date", m, h) not in PASSED:
                continue
            ok, r = date_row(f"{name}、{h}日後に売る", d, m)
            rows.append(r)
            won += [("date", m, h)] if ok else []
        if mode == "dev":
            o = d[~d["month"].isin(DATES)]
            rows.append([f"（比べる相手）ほかの9か月、{h}日後に売る", len(o), cell(lab.stats(o["ex"])), lab.pct(o["ex2"].mean()), cell(lab.stats(o.loc[o["day"] >= RECENT, "ex"])), "–", lab.pct(o["ret"].mean()), cell(lab.stats(o["before"])), "–"])
    rep.table(D_HEAD, rows)
    rep.h("判定")
    rep.p(f"合格：{len(won)} / {len(rows) + len(side) - (2 if mode == 'dev' else 0)}。" + ("".join(f"`{w}` " for w in won) if won else "なし。" + ("決まりどおり、2020年以降は見ない。" if mode == "dev" else "")))
    if mode == "dev":
        rep.h("参考：急落リバウンド（F-039）の急落を、持ち主の損の大きさで半分に分ける（候補ではない）")
        from research.verification import rebound as rb
        M = panel.index_closes["^N225"].reindex(days).to_numpy(float)
        loss, out = holders(C, V)[0], []
        ev = [e for e in rb.events(C, O, M, -0.15) if e[2] == "ext" and days[e[0]] >= start and np.isfinite(loss[e[0], e[1]])]
        mid = np.median([loss[i, j] for i, j, _ in ev]) if ev else 0
        for name, part in ((f"損が大きい半分（{mid * 100:.0f}% 以下）", [e for e in ev if loss[e[0], e[1]] <= mid]), ("損が小さい半分", [e for e in ev if loss[e[0], e[1]] > mid])):
            s = rb.summary(rb.trades(C, O, days, part, "A", "full60", cost))
            out.append(rb.row(name, s))
        rep.table(rb.HEAD, out)
        rep.h("検算（別の書き方で1件ずつ数え直す）")
        a, dec = again(C, O, V, days, start, cost)
        b = wave_trades(O, days, past, ws[-0.20], 20, cost, start)
        x, y = np.sort(a["ex"].to_numpy()), np.sort(b["ex"].to_numpy())
        same = len(x) == len(y) and np.allclose(x, y)
        d = date_trades(C, O, days, past, 20, cost, start)
        d = d[d["month"] == 12].set_index(d.loc[d["month"] == 12, "day"].dt.year)["ex"]
        same2 = list(d.index) == list(dec.index) and np.allclose(d.to_numpy(), dec.to_numpy())
        rep.bullets([f"仮説1（-20%、20日後）：{len(x)}回と{len(y)}回、{'全部一致' if same else '**食い違いあり**'}。", f"仮説2（12月、20日後）：{len(dec)}年と{len(d)}年、{'全部一致' if same2 else '**食い違いあり**'}。",
                     "12月の年ごとの差：" + "、".join(f"{k}年 {lab.pct(v, 1)}" for k, v in d.items())])
    rep.limit("誰が売ったかは見ていない。出来高と値段からの近似。")
    rep.limit("下げたあと消えた会社が入っていないので、下げた株を買う検証は良く出る。")
    return rep


def main():
    mode = (sys.argv[1:] or ["dev"])[0]
    if mode == "confirm" and not PASSED:
        sys.exit("dev で合格した候補がないので、2020年以降は見ない。")
    panel = lab.load(load_config(), cutoff=pd.Timestamp("2019-12-31") if mode == "dev" else settled_cutoff())
    panel.touched.add("dev" if mode == "dev" else "holdout")
    print(report(panel, mode).save(out_dir="research/verification").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
