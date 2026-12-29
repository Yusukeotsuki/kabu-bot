"""板取引botの数理モデルを、日足の株に移す（提案014）

書いた人：Claude、2026-12-23。決まりは research/proposals/014-geometry.md（結果を見る前に固定）。

    tools/lab.sh research/verification/geometry.py -- dev        2019年までだけ
    tools/lab.sh research/verification/geometry.py -- confirm    合格した候補（PASSED）だけを、2020年以降で1回だけ
"""
import sys

import numpy as np
import pandas as pd

from kabu import lab
from kabu.runner import load_config, settled_cutoff
from research.verification import rebound as rb

FAST, SLOW, BASE, MEMORY, HOLD = 5, 60, 250, 20, 20
TREND, SHOCK = np.sqrt(2), 2 * np.sqrt(2)
WINDOW, LAG, PAST, TOP, REST = 20, 5, 1250, 0.95, 20
SR_MEAN, SR_SD, SR_LINE = -0.2, 1.5, 250.0
STATES = ["レンジ", "上げトレンド", "下げトレンド", "急騰", "急落", "急騰の戻り", "急落の戻り"]
CANDIDATES = (1, 3, 5, 4, 6)
RECENT = pd.Timestamp("2012-01-01")
PASSED = ()


# ---- 部品 ----

def noise(P):
    """ふだんの荒さ（5営業日前まで）。P は対数の値段（日×銘柄）。"""
    r = pd.DataFrame(P).diff()
    return np.sqrt((r ** 2).ewm(alpha=1 / BASE, min_periods=200).mean().shift(5)).to_numpy()


def shift_from_mean(P, tau, sd):
    """値段と移動平均の差。でたらめな値動きなら、平均0・ばらつき1になる。"""
    a = 1 / tau
    x = pd.DataFrame(P) - pd.DataFrame(P).ewm(alpha=a, adjust=False).mean()
    return (x / (sd * np.sqrt((1 - a) ** 2 / (1 - (1 - a) ** 2)))).to_numpy()


def states(P):
    """7つの状態（0〜6。分からない日は -1）。"""
    sd = noise(P)
    f, s = shift_from_mean(P, FAST, sd), shift_from_mean(P, SLOW, sd)
    recent = lambda hit: pd.DataFrame(hit.astype(float)).shift(1).rolling(MEMORY, min_periods=1).max().to_numpy() > 0
    up, down = f >= SHOCK, f <= -SHOCK
    out = np.select([up, down, recent(up) & (f < 0), recent(down) & (f > 0), s >= TREND, s <= -TREND], [3, 4, 5, 6, 1, 2], 0)
    return np.where(np.isfinite(f) & np.isfinite(s), out, -1)


def shrunk(X):
    """Ledoit–Wolf の補正をした共分散（等方の形に寄せる）。"""
    X = X - X.mean(0)
    n, d = X.shape
    S = X.T @ X / n
    mu = np.trace(S) / d
    far = ((S - mu * np.eye(d)) ** 2).sum()
    err = sum(((np.outer(x, x) - S) ** 2).sum() for x in X) / n ** 2
    e = 1.0 if far <= 0 else min(1.0, err / far)
    return (1 - e) * S + e * mu * np.eye(d)


def speed(X):
    """分布が変わる速さ（Fisher–Rao 速度）。X は日×2。"""
    out, S = np.full(len(X), np.nan), {}
    for t in range(WINDOW - 1, len(X)):
        w = X[t - WINDOW + 1:t + 1]
        if np.isfinite(w).all():
            S[t] = shrunk(w)
        if t in S and t - LAG in S:
            M = np.linalg.solve(S[t], (S[t] - S[t - LAG]) / LAG)
            out[t] = np.sqrt(max(np.trace(M @ M), 0) / 2)
    return out


def dense(fn, X):
    """欠けた日を飛ばして計算し、もとの日に戻す（提案014の7）。"""
    ok = np.isfinite(X).all(axis=1) if X.ndim == 2 else np.isfinite(X)
    y = fn(X[ok])
    out = np.zeros(len(X), bool) if y.dtype == bool else np.full(len(X), np.nan)
    out[ok] = y
    return out


def flow(C, V):
    """売買の偏り：（上がった銘柄の売買代金 − 下がった銘柄の売買代金）÷ 合計。"""
    r, money = np.vstack([np.full((1, C.shape[1]), np.nan), C[1:] / C[:-1] - 1]), C * V
    ok = np.isfinite(r) & np.isfinite(money)
    total = np.where(ok, money, 0).sum(1)
    return np.where(ok.sum(1) >= 30, np.where(ok, np.sign(r) * money, 0).sum(1) / np.where(total > 0, total, np.nan), np.nan)


def high(x):
    """過去1,250日（その日を含まない）の上位5%を超えたか。"""
    line = pd.Series(x).shift(1).rolling(PAST, min_periods=750).quantile(TOP).to_numpy()
    return np.isfinite(line) & (x > line)


def rest(alarm):
    """警報の日と、そのあと20営業日。"""
    return pd.Series(alarm.astype(float)).rolling(REST, min_periods=1).max().to_numpy() > 0


def change_point(z):
    """Shiryaev–Roberts の R。"""
    out, R = np.zeros(len(z)), 0.0
    for t, x in enumerate(z):
        if np.isfinite(x):
            R = min((1 + R) * np.exp(-0.5 * ((x - SR_MEAN) / SR_SD) ** 2 + 0.5 * x * x) / SR_SD, 1e12)
        out[t] = R
    return out


def alarms(M, C, V, skip=False):
    p = np.log(pd.Series(M).ffill().to_numpy())[:, None]
    sd = noise(p)
    vf = shift_from_mean(p, FAST, sd)[:, 0]
    r = np.r_[np.nan, np.diff(p[:, 0])]
    quiet = vf <= -TREND
    X = np.column_stack([vf, flow(C, V)])
    v = dense(speed, X) if skip else speed(X)
    rough = pd.Series(r).rolling(WINDOW).std().to_numpy()
    R = change_point(np.where(np.isfinite(sd[:, 0]) & (sd[:, 0] > 0), r / sd[:, 0], np.nan))
    b1 = (dense(high, v) if skip else high(v)) & quiet
    return dict(b1_day=b1, b1=rest(b1), b2=R >= SR_LINE, rough=rest(high(rough) & quiet), quiet=rest(quiet)), v


# ---- B：持つ・手放す ----

def hold(MO, out, cost):
    """始値から始値の日々の損益。t の終値で決め、t+1 の始値で動く。out が True なら現金。"""
    o = pd.Series(MO).ffill().to_numpy()
    r = np.full(len(o), np.nan)
    r[1:-1] = o[2:] / o[1:-1] - 1                         # r[t]：t の始値から t+1 の始値まで
    w = np.r_[1.0, (~out[:-1]).astype(float)]             # t の始値からの持ち高は、t-1 の終値で決める
    return w * r - cost * np.abs(np.diff(np.r_[w[0], w])), w


def measure(r):
    r = r[np.isfinite(r)]
    if len(r) < 50:
        return dict(year=np.nan, vol=np.nan, eff=np.nan, dd=np.nan)
    e = np.cumprod(1 + r)
    y, v = e[-1] ** (245 / len(r)) - 1, r.std() * np.sqrt(245)
    return dict(year=y, vol=v, eff=y / v if v > 0 else np.nan, dd=float((e / np.maximum.accumulate(np.r_[1.0, e])[1:] - 1).min()))


def fakes(MO, out, cost, use, n=1000, seed=0):
    """同じ合図の日付を、でたらめにずらしたときの効率。"""
    rng, idx = np.random.default_rng(seed), np.where(use)[0]
    a, b = idx[0], idx[-1] + 1
    got = []
    for k in rng.integers(60, b - a - 60, n):
        fake = out.copy()
        fake[a:b] = np.roll(out[a:b], k)
        got.append(measure(hold(MO, fake, cost)[0][use])["eff"])
    return np.array(got)


# ---- まとめ ----

def entries(S, code):
    now = S == code
    before = np.vstack([np.zeros((1, S.shape[1]), bool), now[:-1]])
    known = np.vstack([np.zeros((1, S.shape[1]), bool), S[:-1] >= 0])
    return now & ~before & known


def quarter(d):
    return d.groupby(pd.PeriodIndex(d.index, freq="Q")).mean()


def state_rows(S, O, days, cost, start):
    fw = {c: lab.forward(pd.DataFrame(O, index=days), HOLD, c) for c in (0.0, cost, 2 * cost)}
    every = fw[0.0].mean(axis=1).where(fw[0.0].notna().sum(axis=1) >= 20)
    rows, won = [], []
    for c in (*CANDIDATES, 0, 2):
        m = pd.DataFrame(entries(S, c), index=days)
        m[days < start] = False
        ex = (fw[cost].where(m).mean(axis=1) - every).dropna()
        ex2 = (fw[2 * cost].where(m).mean(axis=1) - every).dropna()
        q, q2, rec = lab.stats(quarter(ex)), lab.stats(quarter(ex2)), lab.stats(quarter(ex[ex.index >= RECENT]))
        ok = c in CANDIDATES and None not in (q["mean"], q["t"], q2["mean"], rec["mean"]) and q["mean"] >= 0.005 and q["t"] >= 2.8 and q2["mean"] > 0 and rec["mean"] > 0
        won += [("state", c)] if ok else []
        n = int((m & fw[cost].notna()).sum().sum())
        cell = lambda s: f"{lab.pct(s['mean'])}（{lab.num(s['t'])}）"
        rows.append([STATES[c], n, q["n"], cell(q), lab.pct(q2["mean"]), cell(rec), lab.pct(float(np.nanmean(fw[cost].where(m).to_numpy())) if n else None), "合格" if ok else "不合格" if c in CANDIDATES else "参考"])
    return rows, won


def guard_rows(MO, al, days, cost, start, end=None):
    use = np.asarray((days >= start) & (days <= (end or days[-1])))
    rec = use & np.asarray(days >= RECENT)
    names = {"always": "ずっと持つ", "quiet": "静寂フィルタだけ", "rough": "ただの荒さ", "b1": "B1 分布の速さ", "b2": "B2 変化点"}
    res = {k: (hold(MO, np.zeros(len(days), bool) if k == "always" else al[k], cost)) for k in names}
    m = {k: measure(r[use]) for k, (r, _) in res.items()}
    mr = {k: measure(r[rec]) for k, (r, _) in res.items()}
    rows, won = [], []
    for k, name in names.items():
        p, ok = None, False
        if k in ("b1", "b2"):
            p = float((fakes(MO, al[k], cost, use) >= m[k]["eff"]).mean())
            ok = m[k]["eff"] > max(m["always"]["eff"], m["rough"]["eff"]) and m[k]["dd"] >= 0.8 * m["always"]["dd"] and p <= 0.01 and mr[k]["eff"] >= mr["always"]["eff"]
            won += [("guard", k)] if ok else []
        w = res[k][1][use]
        rows.append([name, lab.pct(m[k]["year"], 1), lab.pct(m[k]["vol"], 1), lab.num(m[k]["eff"]), lab.pct(m[k]["dd"], 0), f"{(1 - w.mean()) * 100:.0f}%", int((np.abs(np.diff(w)) > 0).sum()), lab.num(mr[k]["eff"]),
                     "–" if p is None else f"{p * 100:.1f}%", "–" if p is None else "合格" if ok else "不合格"])
    return rows, won


def wait_trades(C, O, days, ev, alarm, cost, start):
    """急落リバウンド：すぐ買う場合と、警報が静まるまで待つ場合。"""
    rows = []
    for i, j, cause in ev:
        if cause != "ext" or days[i] < start or C[i, j] > C[i - rb.PRE, j] * (1 - rb.ROOM):
            continue
        def ret(k):
            x = rb.exit_day(C, i, k, j, "full60")
            if x is None or x + 1 >= len(O) or not np.isfinite(O[[k + 1, x + 1], j]).all():
                return None
            return O[x + 1, j] * (1 - cost) / (O[k + 1, j] * (1 + cost)) - 1
        k = next((d for d in range(i, min(i + 21, len(C) - 1)) if not alarm[d]), None)
        now = ret(i)
        late = 0.0 if k is None or C[k, j] > C[i - rb.PRE, j] * (1 - rb.ROOM) else ret(k)
        if now is not None and late is not None:
            rows.append((days[i], now, late, k != i))
    return pd.DataFrame(rows, columns=["day", "now", "late", "waited"])


def report(panel, mode):
    codes = panel.codes("original")
    C, O, V = (x[codes].to_numpy(float) for x in (panel.closes, panel.opens, panel.volumes))
    days, cost = panel.closes.index, panel.cost
    M, MO = (x["^N225"].reindex(days).to_numpy(float) for x in (panel.index_closes, panel.index_opens))
    start = pd.Timestamp("2001-01-01" if mode == "dev" else lab.HOLDOUT_FROM)
    rep = lab.Report(f"geometry-{mode}", "板取引botの数理モデルを、日足の株に移す" + ("（2019年まで）" if mode == "dev" else "（2020年以降で1回だけ）"), panel,
                     question="7つの状態、分布の速さ、変化点の検知は、日足の株で、買う場所や手放す時を教えるか。",
                     rules=["決まりは research/proposals/014-geometry.md。結果を見る前にコミットした。", "候補は8通り。t値の線は2.8。時間の長さは1組だけで、ほかは試していない。"])
    won = []
    S = states(np.log(pd.DataFrame(C).ffill(limit=5).to_numpy()))
    S = np.where(np.isfinite(C), S, -1)
    rows, w = state_rows(S, O, days, cost, start)
    won += w
    if mode == "dev" or any(p[0] == "state" for p in PASSED):
        rep.h("A：その状態に入った翌朝に買い、20営業日持つ")
        rep.table(["状態", "回数", "四半期", "全銘柄との差（t値）", "費用2倍", "2012年〜（t値）", "損益そのもの", "判定"], rows if mode == "dev" else [r for r in rows if ("state", STATES.index(r[0])) in PASSED])
        share = [(S[days >= start] == k).sum() for k in range(7)]
        rep.p("いる日の割合：" + "、".join(f"{n} {x / sum(share) * 100:.1f}%" for n, x in zip(STATES, share)))
    al, v = alarms(M, C, V)
    B_HEAD = ["", "年率", "荒さ", "効率", "最大の下落", "現金の割合", "持ち替え", "効率（2012年〜）", "でたらめな合図が勝つ割合", "判定"]
    if mode == "dev" or any(p[0] == "guard" for p in PASSED):
        first = days[np.where(np.isfinite(pd.Series(v).shift(1).rolling(PAST, min_periods=750).quantile(TOP)))[0][0]] if mode == "dev" else start
        rows, w = guard_rows(MO, al, days, cost, max(start, first))
        won += w
        rep.h(f"B：市場の警報で、日経平均を一時的に手放す（{max(start, first).date()}〜。警報の線を決める過去の日数がそろってから）")
        rep.table(B_HEAD, rows)
        rep.p("日経平均には配当が入っていない。現金の利息も入れていない。")
    if mode == "dev" or any(p[0] == "wait" for p in PASSED):
        t = wait_trades(C, O, days, rb.events(C, O, M, -0.15), al["b1_day"], cost, start)
        d = t.set_index("day")
        diff = lab.stats(quarter(d["late"] - d["now"]))
        only = d[d["waited"]]
        ok = diff["mean"] is not None and diff["mean"] > 0 and diff["t"] is not None and diff["t"] >= 2.8
        won += [("wait", 0)] if ok else []
        rep.h("C：急落リバウンドで、警報が静まるまで待つ")
        rep.table(["", "回数", "すぐ買う", "待つ", "差（四半期の平均）", "t値", "判定"], [["全部", len(d), lab.pct(d["now"].mean()), lab.pct(d["late"].mean()), lab.pct(diff["mean"]), lab.num(diff["t"]), "合格" if ok else "不合格"],
                                                                                 ["うち、待ったもの", len(only), lab.pct(only["now"].mean() if len(only) else None), lab.pct(only["late"].mean() if len(only) else None), "–", "–", "–"]])
    if mode == "dev":
        X = flow(C, V)
        rep.h("点検（最初の結果を見たあとに足した。合否には使わない。提案014の7）")
        rep.p(f"売買の偏りが出せない日：{int((~np.isfinite(X[days >= start])).sum())}日。")
        al2, v2 = alarms(M, C, V, skip=True)
        ok = np.isfinite(v2)
        line = pd.Series(v2[ok]).shift(1).rolling(PAST, min_periods=750).quantile(TOP).to_numpy()
        a = days[ok][np.where(np.isfinite(line))[0][0]]
        for name, s0 in ((f"{a.date()}〜（B1 の線がそろってから）", a), ("2001-01-01〜（B1 とただの荒さは、線がそろうまで警報を出せない）", start)):
            rep.p(name)
            rep.table(B_HEAD, guard_rows(MO, al2, days, cost, s0)[0])
        for y0, y1 in ((2001, 2003), (2004, 2006), (2007, 2009), (2010, 2012), (2013, 2015), (2016, 2019)):
            u = (days.year >= y0) & (days.year <= y1)
            rep.p(f"{y0}〜{y1}年の年率と最大の下落：" + "、".join(f"{n} {lab.pct(m['year'], 1)}・{lab.pct(m['dd'], 0)}" for n, m in ((n, measure(hold(MO, np.zeros(len(days), bool) if k is None else al2[k], cost)[0][u])) for n, k in (("持ち続け", None), ("B1", "b1"), ("B2", "b2"), ("静寂フィルタ", "quiet")))))
    rep.h("判定")
    rep.p(f"合格：{len(won)}。" + ("".join(f"`{x}` " for x in won) if won else "なし。" + ("決まりどおり、2020年以降は見ない。" if mode == "dev" else "")))
    rep.limit("もとの記事はミリ秒の板取引の理論で、日足に移したのはこちらの読みかえ。記事の主張を否定する検証ではない。")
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
