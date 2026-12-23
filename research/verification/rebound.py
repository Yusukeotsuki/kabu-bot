"""急落の原因が外にあるとき、株価は急落前の水準に戻るか（提案010）

書いた人：Claude、2026-12-23。決まりは research/proposals/010-rebound.md（結果を見る前に固定）。

    tools/lab.sh research/verification/rebound.py -- dev        2019年までだけ。24通りを全部出す
    tools/lab.sh research/verification/rebound.py -- confirm    CHOSEN の1つだけを、2020年以降で1回だけ
"""
import sys

import numpy as np
import pandas as pd

from kabu import lab
from kabu.runner import load_config, settled_cutoff

DEPTHS = (-0.10, -0.15)
ENTRIES = {"A": "翌朝すぐ", "B": "下げ止まりを待つ"}
EXITS = {"d5": "5日後", "d10": "10日後", "d20": "20日後", "half20": "半分戻ったら（20日まで）", "full20": "急落前に戻ったら（20日まで）", "full60": "急落前に戻ったら（60日まで）"}
CAUSES = {"ext": "外の原因", "mix": "混ざり", "own": "自社の原因"}
PRE, LOOK, PEERS, BLACKOUT, WAIT, ROOM = 5, 250, 5, 20, 5, 0.05
CURVE = (1, 2, 3, 5, 10, 20, 40, 60)
CHOSEN = (-0.15, "A", "full60")   # dev の結果（2026-12-23、t値がいちばん高い1つ）。2020年以降を見る前に書いた


def share(R, M, i, j):
    """5日間の下げのうち、日経平均と、似た動きの5銘柄で説明できる割合。i より後の値は使わない。"""
    lo, hi = i - PRE + 1 - LOOK, i - PRE + 1
    if lo < 1:
        return np.nan
    m, Y = M[lo:hi], R[lo:hi]
    ok = ~np.isnan(m) & ~np.isnan(Y[:, j])
    if ok.sum() < 200:
        return np.nan
    m, Y = m[ok], Y[ok]
    cols = np.where((~np.isnan(Y)).all(axis=0) & (~np.isnan(R[hi:i + 1])).all(axis=0))[0]
    if j not in cols or len(cols) < 20 or np.isnan(M[hi:i + 1]).any():
        return np.nan
    Y = Y[:, cols]
    mc = m - m.mean()
    beta = mc @ (Y - Y.mean(0)) / (mc @ mc)
    res = Y - Y.mean(0) - np.outer(mc, beta)
    k = int(np.where(cols == j)[0][0])
    sd = res.std(0)
    cor = np.where(sd > 0, res.T @ res[:, k] / (len(m) * np.where(sd > 0, sd, 1) * sd[k]), -1)
    cor[k] = -2
    top = np.argsort(-cor, kind="stable")[:PEERS]
    p = res[:, top].mean(1)
    gamma = p @ res[:, k] / (p @ p)
    now_m, now = M[hi:i + 1], R[hi:i + 1][:, cols]
    peer = (now[:, top] - np.outer(now_m, beta[top])).mean(1).sum()
    return float((beta[k] * now_m.sum() + gamma * peer) / now[:, k].sum())


def events(C, O, M, depth):
    """急落の一覧。(日, 銘柄, 原因)。判定に使うのは、その日の終値まで。"""
    R = np.full_like(C, np.nan)
    R[1:] = C[1:] / C[:-1] - 1
    mr = np.full(len(M), np.nan)
    mr[1:] = M[1:] / M[:-1] - 1
    out = []
    for j in range(C.shape[1]):
        last = -10 ** 6
        for i in range(PRE, len(C)):
            if i - last < BLACKOUT or not C[i, j] / C[i - PRE, j] - 1 <= depth:
                continue
            last = i
            if np.nanmax(np.abs(R[i - PRE + 1:i + 1, j])) >= 0.4:
                continue
            s = share(R, mr, i, j)
            if s == s:
                out.append((i, j, "ext" if s >= 2 / 3 else "own" if s <= 1 / 3 else "mix"))
    return out


def entry_day(C, i, j, how):
    """買うと決める日（次の営業日の始値で買う）。買わないなら None。"""
    p0, k = C[i - PRE, j], i
    if how == "B":
        k = next((d for d in range(i + 1, min(i + WAIT + 1, len(C))) if C[d, j] > C[d - 1, j]), None)
    return k if k is not None and C[k, j] <= p0 * (1 - ROOM) else None


def exit_day(C, i, k, j, rule):
    """売ると決める日（次の営業日の始値で売る）。まだ終わっていなければ None。"""
    cap = int("".join(filter(str.isdigit, rule)))
    end = k + cap
    if rule[0] != "d":
        p0 = C[i - PRE, j]
        level = p0 if rule.startswith("full") else (p0 + C[i, j]) / 2
        for d in range(k + 1, min(end, len(C) - 1) + 1):
            if C[d, j] >= level:
                return d
    return end if end < len(C) else None


def trades(C, O, days, ev, how, rule, cost):
    rows = []
    for i, j, cause in ev:
        k = entry_day(C, i, j, how)
        if k is None:
            continue
        x = exit_day(C, i, k, j, rule)
        if x is None or x + 1 >= len(O):
            continue
        a, b = O[k + 1], O[x + 1]
        every = b / a - 1
        if not np.isfinite(every[j]) or np.isfinite(every).sum() < 20:
            continue
        gross = every[j]
        rows.append(dict(day=days[k], cause=cause, ret=(1 + gross) * (1 - cost) / (1 + cost) - 1, ret2=(1 + gross) * (1 - 2 * cost) / (1 + 2 * cost) - 1,
                         base=float(np.nanmean(every[np.isfinite(every)])), held=x - k))
    d = pd.DataFrame(rows, columns=["day", "cause", "ret", "ret2", "base", "held"])
    d["ex"], d["ex2"] = d["ret"] - d["base"], d["ret2"] - d["base"]
    return d


def tilt(C, M, i, j):
    """日経平均への反応の強さ（β）が、全銘柄の平均よりどれだけ強いか。急落の5営業日前までの250営業日。"""
    lo, hi = max(i - PRE + 1 - LOOK, 1), i - PRE + 1
    R, m = C[lo:hi] / C[lo - 1:hi - 1] - 1, M[lo:hi] / M[lo - 1:hi - 1] - 1
    ok = ~np.isnan(m)
    R, m = R[ok], m[ok] - m[ok].mean()
    good = (~np.isnan(R)).sum(0) >= 200
    b = np.where(good, np.nansum((R - np.nanmean(np.where(good, R, 0), 0)) * m[:, None], 0) / (m @ m), np.nan)
    return float(b[j] - np.nanmean(b))


def doubts(C, O, M, MO, days, ev, how, rule, cost):
    """疑いの確認。提案010の5（2019年までの結果を見たあと、2020年以降を見る前に足した）。"""
    ev = [e for e in ev if e[2] == "ext"]
    plain = trades(C, O, days, ev, how, rule, cost)
    adj, late = [], []
    for i, j, c in ev:
        t = trades(C, O, days, [(i, j, c)], how, rule, cost)
        if t.empty:
            continue
        k = entry_day(C, i, j, how)
        x = exit_day(C, i, k, j, rule)
        a, b = MO[k + 1], MO[x + 1]
        g = tilt(C, M, i, j)
        if np.isfinite([a, b, g]).all():
            t["tilt"], t["ex"], t["ex2"] = g, t["ex"] - g * (b / a - 1), t["ex2"] - g * (b / a - 1)
            adj.append(t)
        if x > k + 1 and np.isfinite(O[k + 2, j]):
            every = O[x + 1] / O[k + 2] - 1
            u = t.copy()
            u["ret"] = (1 + every[j]) * (1 - cost) / (1 + cost) - 1
            u["ret2"] = (1 + every[j]) * (1 - 2 * cost) / (1 + 2 * cost) - 1
            u["ex"], u["ex2"] = u["ret"] - np.nanmean(every), u["ret2"] - np.nanmean(every)
            late.append(u)
    adj = pd.concat(adj) if adj else plain.iloc[:0]
    q = plain.groupby(pd.PeriodIndex(plain["day"], freq="Q"))["ex"]
    top = q.mean().sort_values(ascending=False).index[:2]
    rest = plain[~pd.PeriodIndex(plain["day"], freq="Q").isin(top)]
    big = q.size().sort_values(ascending=False)
    rows = [row("そのまま", summary(plain)), row("反応の強さのぶんを引く", summary(adj)), row("買うのが1日遅れた", summary(pd.concat(late) if late else plain.iloc[:0])), row("良い四半期を2つ除く", summary(rest))]
    note = f"反応の強さ（β）は、全銘柄の平均より平均 {adj['tilt'].mean():+.2f}。" if len(adj) else ""
    return rows, note + "回数の多い四半期：" + "、".join(f"{k} {v}回（差 {lab.pct(q.mean()[k], 1)}）" for k, v in big.head(4).items())


def summary(d):
    if d.empty:
        return dict(n=0, q=lab.stats([]), q2=lab.stats([]))
    q = d.groupby(pd.PeriodIndex(d["day"], freq="Q"))
    return dict(n=len(d), q=lab.stats(q["ex"].mean()), q2=lab.stats(q["ex2"].mean()), mean=float(d["ex"].mean()), ret=float(d["ret"].mean()),
                win=float((d["ret"] > 0).mean()), worst=float(d["ret"].min()), held=float(d["held"].mean()))


def passes(s):
    return s["n"] > 0 and s["q"]["t"] is not None and s["q"]["mean"] >= 0.005 and s["q"]["t"] >= 3.0 and s["q2"]["mean"] > 0


def row(name, s):
    if not s["n"]:
        return [name, 0] + ["–"] * 8
    return [name, s["n"], s["q"]["n"], lab.pct(s["q"]["mean"]), lab.num(s["q"]["t"]), lab.pct(s["q2"]["mean"]), lab.pct(s["ret"]), f"{s['win'] * 100:.0f}%", lab.pct(s["worst"], 0), f"{s['held']:.0f}日"]


HEAD = ["", "回数", "四半期", "全銘柄との差", "t値", "費用2倍", "損益そのもの", "勝ち", "最悪", "持った日数"]


def curve(C, O, days, ev, cost):
    """急落の翌朝に買った場合の、N日後までの全銘柄との差（費用なし）と、急落前の値段に戻った割合。"""
    rows, back = {}, {}
    for c in CAUSES:
        mine = [e for e in ev if e[2] == c]
        rows[c] = [summary(trades(C, O, days, mine, "A", f"d{n}", 0.0)) for n in CURVE]
        hit = {n: [bool(np.nanmax(C[i + 1:i + n + 1, j]) >= C[i - PRE, j]) for i, j, _ in mine if i + n < len(C) and np.isfinite(C[i + 1:i + n + 1, j]).any()] for n in (5, 20, 60)}
        back[c] = {n: (len(v), float(np.mean(v)) if v else None) for n, v in hit.items()}
    return rows, back


def report(panel, mode):
    codes = panel.codes("original")
    C, O = panel.closes[codes].to_numpy(float), panel.opens[codes].to_numpy(float)
    days, M = panel.closes.index, panel.index_closes["^N225"].reindex(panel.closes.index).to_numpy(float)
    start = pd.Timestamp("2001-01-01" if mode == "dev" else lab.HOLDOUT_FROM)
    ev = {d: [e for e in events(C, O, M, d) if days[e[0]] >= start] for d in DEPTHS}
    rep = lab.Report(f"rebound-{mode}", "急落の原因が外にあるとき、株価は急落前の水準に戻るか" + ("（2019年まで）" if mode == "dev" else "（2020年以降で1回だけ）"), panel,
                     question="急落の下げの多くが市場や似た会社の動きで説明できるとき、その後に急落前の値段まで戻り、買うと全銘柄の平均より良いか。",
                     rules=["決まりは research/proposals/010-rebound.md。結果を見る前にコミットした。", "選ぶ候補は、外の原因の24通り。2019年までで、t値がいちばん高い1つを選ぶ。",
                            "合格は、差 +0.5ポイント以上、t値3.0以上、費用2倍でもプラス。", "全銘柄との差は、費用込みの損益 − 同じ日に買って同じ日に売った全銘柄の平均（費用なし）。四半期ごとの平均を1つの値とする。"])
    combos = [(d, e, x) for d in DEPTHS for e in ENTRIES for x in EXITS] if mode == "dev" else [CHOSEN]
    label = lambda k: f"{k[0] * 100:.0f}%、{ENTRIES[k[1]]}、{EXITS[k[2]]}"
    depths = DEPTHS if mode == "dev" else (CHOSEN[0],)
    rep.h("急落の件数")
    rep.table(["深さ", *CAUSES.values()], [[f"{d * 100:.0f}% 以下", *[sum(e[2] == c for e in ev[d]) for c in CAUSES]] for d in depths])
    for d in depths:
        rows, back = curve(C, O, days, ev[d], panel.cost)
        rep.h(f"いつ戻るか（{d * 100:.0f}% 以下の急落の翌朝に買った場合。全銘柄との差、費用なし。かっこ内はt値）")
        rep.table(["", *[f"{n}日" for n in CURVE]], [[CAUSES[c], *[f"{lab.pct(s['q']['mean'])}（{lab.num(s['q']['t'], 1)}）" for s in rows[c]]] for c in CAUSES])
        rep.p("急落前の値段（終値）まで戻った割合：")
        rep.table(["", "5日以内", "20日以内", "60日以内"], [[CAUSES[c], *["–" if back[c][n][1] is None else f"{back[c][n][1] * 100:.0f}%" for n in (5, 20, 60)]] for c in CAUSES])
    res = {k: summary((t := trades(C, O, days, ev[k[0]], k[1], k[2], panel.cost))[t["cause"] == "ext"]) for k in combos}
    rep.h("外の原因の急落：" + ("24通りの全部" if mode == "dev" else "選んだ1つ"))
    rep.table(HEAD, [row(label(k), s) for k, s in res.items()])
    rep.h("比べるため：自社の原因の急落で、同じことをした場合（選ぶ候補ではない）")
    rep.table(HEAD, [row(label(k), summary((t := trades(C, O, days, ev[k[0]], k[1], k[2], panel.cost))[t["cause"] == "own"])) for k in combos])
    best = max(res, key=lambda k: -9 if res[k]["q"]["t"] is None else res[k]["q"]["t"])
    rep.h("判定")
    if mode == "dev":
        rep.p(f"t値がいちばん高いもの：**{label(best)}**（差 {lab.pct(res[best]['q']['mean'])}、t値 {lab.num(res[best]['q']['t'])}）。合格の線を{'満たした' if passes(res[best]) else '満たさなかった'}。合格の線を満たしたのは、24通りのうち {sum(passes(s) for s in res.values())}。")
    else:
        rep.p(f"2020年以降：{label(best)} の差は {lab.pct(res[best]['q']['mean'])}（t値 {lab.num(res[best]['q']['t'])}）。")
    t = trades(C, O, days, ev[best[0]], best[1], best[2], panel.cost)
    t = t[t["cause"] == "ext"]
    rep.p("年ごと（1回あたりの全銘柄との差。かっこ内は回数）：" + "、".join(f"{y}年 {lab.pct(g['ex'].mean(), 1)}（{len(g)}）" for y, g in t.groupby(t["day"].dt.year)))
    rep.h("疑いの確認（合否には使わない）")
    MO = panel.index_opens["^N225"].reindex(days).to_numpy(float)
    rows, note = doubts(C, O, M, MO, days, ev[best[0]], best[1], best[2], panel.cost)
    rep.table(HEAD, rows)
    rep.p(note)
    rep.limit("「外の原因」は値動きからの近似。ニュースや決算は見ていない。会社の価値が変わっていないことは、確かめていない。")
    rep.limit("急落のあとに消えた会社が入っていないので、戻りは良く出る。")
    return rep


def main():
    mode = (sys.argv[1:] or ["dev"])[0]
    if mode == "confirm" and CHOSEN is None:
        sys.exit("先に dev の結果から1つ選び、CHOSEN に書いてコミットしてください。")
    panel = lab.load(load_config(), cutoff=pd.Timestamp("2019-12-31") if mode == "dev" else settled_cutoff())
    panel.touched.add("dev" if mode == "dev" else "holdout")
    path = report(panel, mode).save(out_dir="research/verification")
    print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
