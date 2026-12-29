"""時刻の癖（提案018、エッジの一覧 49・50・7）。決まりは research/proposals/018-time-of-day.md（株価を見る前に固定）。

    tools/lab.sh research/verification/time_of_day.py -- dev        2019年まで。12通りを全部出す

2020年以降を見る入口は、わざと作っていない（見るかどうかは取りまとめ役が決める）。
株価のほかに、米国で売買される日本株（ADR）とドル円を Yahoo Finance から取る。発注はしない。
"""
import sys

import numpy as np
import pandas as pd

ADR = {"7203": ["TM"], "6758": ["SONY"], "7267": ["HMC"], "8306": ["MUFG"], "8316": ["SMFG"], "8411": ["MFG"],
       "8591": ["IX"], "8604": ["NMR"], "4502": ["TAK"], "7751": ["CAJ", "CAJPY"]}
ROUND, ROUND_INDEX = 0.004, 0.001                 # 往復の費用（判定用）と、先物の目安（参考）
END, RECENT = pd.Timestamp("2019-12-31"), pd.Timestamp("2012-01-01")
MIN_NAMES, LOOK, TOP = 30, 250, 0.2
RATIO_DAYS, ADR_MIN_USD, EX_DAYS, BROKEN = 20, 1e6, 5, 0.20
NAMES = {"49-1": "毎晩、全銘柄を持つ", "49-2": "日中に買われてきた株を1か月", "49-3": "夜に買われてきた株を1か月", "49-4": "夜に買われてきた株を毎晩",
         "50-1": "その株だけ -3% で始まった日", "50-2": "その株だけ -5% で始まった日", "50-3": "その株だけ +3% で始まった日（空売り）", "50-4": "全体が -2% で始まった日",
         "7-1": "始値が米国より1%安い、終値まで", "7-2": "始値が米国より1%安い、5日", "7-3": "米国の夜に2%安い、終値まで", "7-4": "米国の夜に2%高い、終値まで"}


def ratio(a, b):
    return (a / b - 1).replace([np.inf, -np.inf], np.nan)


def average(x):
    """その日の全銘柄の平均。銘柄が少なすぎる日は使わない。"""
    return x.mean(axis=1).where(x.notna().sum(axis=1) >= MIN_NAMES)


def pick(flag, hold):
    """合図の日。前の取引が終わるまで、次を始めない。"""
    out, free = [], -1
    for i in np.where(np.asarray(flag, dtype=bool))[0]:
        if i >= free:
            out.append(i)
            free = i + hold
    return np.array(out, dtype=int)


def trades(rule, flags, ret, base, hold=1, sign=1):
    """1行＝1回の取引。gross は費用前の差、ex は費用込みの差、raw は費用込みの損益そのもの。"""
    out = []
    for c in flags.columns:
        i = pick(flags[c].fillna(False), hold)
        r, b = ret[c].to_numpy()[i], base.to_numpy()[i]
        out.append(pd.DataFrame({"rule": rule, "code": c, "day": flags.index[i], "raw": sign * r - ROUND, "gross": sign * (r - b), "ex": sign * (r - b) - ROUND}))
    return pd.concat(out, ignore_index=True).dropna()


def daily(rule, raw, base, cost=ROUND):
    """1行＝1日（全銘柄や一覧をまとめて持つ形）。"""
    return pd.DataFrame({"rule": rule, "code": "まとめ", "day": raw.index, "raw": raw - cost, "gross": raw - base, "ex": raw - base - cost}).dropna().reset_index(drop=True)


# ---- 49：夜と日中 ----

def overnight(O, C):
    night, mid = ratio(O, C.shift(1)), ratio(C, O)
    tonight, hold = ratio(O.shift(-1), C), ratio(C.shift(-1), C)             # 行 d ＝ d の終値で買う
    both = tonight.notna() & hold.notna()
    out = [daily("49-1", average(tonight.where(both)), average(hold.where(both)))]
    score = (np.log1p(night) - np.log1p(mid)).rolling(LOOK, min_periods=200).mean()
    p = pd.Series(np.arange(len(C)), C.index)
    ends = p.groupby(C.index.to_period("M")).last().to_numpy()[:-1]            # 各月の最後の営業日（最後の月は、次の月がないので使わない）
    before, rows, nights = {"49-2": set(), "49-3": set()}, [], []
    for k, t in enumerate(ends):
        s = score.iloc[t].where(C.iloc[t].notna()).dropna()
        if len(s) < MIN_NAMES:
            continue
        n = int(len(s) * TOP)
        order = s.sort_values(kind="stable").index
        last = ends[k + 1] if k + 1 < len(ends) else None
        for rule, mine in (("49-2", order[:n]), ("49-3", order[-n:])):
            if last is not None and last + 1 < len(O):
                r = ratio(O.iloc[last + 1], O.iloc[t + 1])
                paid = ROUND * len(set(mine) - before[rule]) / n
                before[rule] = set(mine)
                a, b = r[mine].mean(), r[s.index].mean()
                rows.append({"rule": rule, "code": "まとめ", "day": O.index[t + 1], "raw": a - paid, "gross": a - b, "ex": a - b - paid, "turn": paid / ROUND})
        stop = last if last is not None else len(C) - 1
        x = tonight.iloc[t + 1:stop + 1]
        nights.append(pd.DataFrame({"a": x[order[-n:]].mean(axis=1), "b": x[s.index].mean(axis=1)}))
    if rows:
        out.append(pd.DataFrame(rows))
    if nights:
        z = pd.concat(nights)
        out.append(daily("49-4", z.a, z.b))
    return out


# ---- 50：大きく離れて始まった日 ----

def far_open(O, C, V):
    night, mid = ratio(O, C.shift(1)), ratio(C, O).where(V > 0)
    enough = night.notna().sum(axis=1) >= MIN_NAMES
    every = night.median(axis=1).where(enough)
    own, base = night.sub(every, axis=0), average(mid)
    out = [trades("50-1", own <= -0.03, mid, base), trades("50-2", own <= -0.05, mid, base), trades("50-3", own >= 0.03, mid, base, sign=-1)]
    big = every <= -0.02
    usual = base.where(~big).rolling(LOOK, min_periods=100).mean().shift(1)
    out.append(daily("50-4", base.where(big), usual))
    return out


# ---- 7：米国の夜の値段と、東京の始値 ----

def clean_fx(o, c):
    c = c.reindex(o.index)
    return o.where(np.log(o / c.shift(1)).abs() <= 0.03)


def implied(days, adr_close, adr_volume, fx_open):
    """その朝に、米国の終値とドル円から計算した値段（倍率を掛ける前）。東京の前の引けより後に付いた米国の終値だけ。"""
    a = adr_close.dropna()
    money = (a * adr_volume.reindex(a.index)).rolling(20, min_periods=15).median()
    k = a.index.searchsorted(days, side="left") - 1                            # 東京の日付より前の、最後の米国の日付
    j = np.maximum(k, 0)
    prev = pd.Series(days, days).shift(1)
    ok = (k >= 0) & (a.index[j] >= prev.fillna(pd.Timestamp("2200-01-01"))) & (money.to_numpy()[j] >= ADR_MIN_USD)
    return pd.Series(np.where(ok, a.to_numpy()[j], np.nan), days) * fx_open.reindex(days)


def adr_signals(O, C, V, dividends, adr, fx_open):
    """rich：始値が、計算した値段よりどれだけ高いか。move：計算した値段が、前日の終値よりどれだけ高いか。"""
    rich, move = {}, {}
    for c, (close, volume) in adr.items():
        if c not in C:
            continue
        us = np.log(implied(C.index, close, volume, fx_open))
        scale = (np.log(O[c]) - us).rolling(RATIO_DAYS, min_periods=15).median().shift(1)
        fair = us + scale
        ex = dividends[c].gt(0) if c in dividends else pd.Series(False, C.index)
        near = ex.astype(float).rolling(2 * EX_DAYS + 1, center=True, min_periods=1).max() > 0      # 権利落ちの日は前もって分かる
        r, m = np.log(O[c]) - fair, fair - np.log(C[c].shift(1))
        good = ~near & (r.abs() <= BROKEN) & (m.abs() <= BROKEN) & (V[c] > 0)
        rich[c], move[c] = r.where(good), m.where(good)
    return pd.DataFrame(rich, index=C.index), pd.DataFrame(move, index=C.index)


def adr_rules(O, C, V, dividends, adr, fx_open):
    rich, move = adr_signals(O, C, V, dividends, adr, fx_open)
    if rich.shape[1] == 0:
        return []
    mid, five = ratio(C, O), ratio(C.shift(-4), O)
    return [trades("7-1", rich <= -0.01, mid, average(mid)), trades("7-2", rich <= -0.01, five, average(five), hold=5),
            trades("7-3", move <= -0.02, mid, average(mid)), trades("7-4", move >= 0.02, mid, average(mid))]


# ---- まとめ ----

def monthly(d, col="ex"):
    """同じ日を平均し、次に月ごとに平均してから、月の数・平均・t値。"""
    x = d.groupby("day")[col].mean()
    m = x.groupby(x.index.to_period("M")).mean()
    sd = m.std(ddof=1) if len(m) >= 3 else np.nan
    return len(m), (m.mean() if len(m) else np.nan), (m.mean() / sd * len(m) ** 0.5 if sd > 0 else np.nan)


def judge(d):
    n, mean, t = monthly(d)
    late = monthly(d[d.day >= RECENT])[1]
    if mean > 0 and t >= 3 and n >= 20 and late > 0:
        return "合格"
    return "保留" if mean > 0 and t >= 2 else "不合格"


def everything(O, C, V, dividends, adr, fx_open):
    return pd.concat(overnight(O, C) + far_open(O, C, V) + adr_rules(O, C, V, dividends, adr, fx_open), ignore_index=True)


def load_abroad():
    """米国の日本株とドル円。2020年以降は取得しない。取れなかったものは、埋めずに名前を返す。"""
    import yfinance as yf

    from kabu import data

    def one(ticker):
        df = yf.download(ticker, start="2000-01-01", end="2020-01-01", auto_adjust=True, progress=False)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = data._clean(df[["Open", "Close", "Volume"]].copy())
        return df[(df.Close > 0) & (df.Open > 0) & (df.index <= END)]
    adr, used, missing = {}, {}, []
    for c, tickers in ADR.items():
        for t in tickers:
            df = one(t)
            if df is not None and len(df) > 250:
                adr[c], used[c] = (df.Close, df.Volume), t
                break
        else:
            missing.append(f"{c}（{'・'.join(tickers)}）")
    fx = one("JPY=X")
    if fx is None:
        sys.exit("ドル円が取れなかったので止まります（代わりの値は使いません）")
    return adr, used, missing, clean_fx(fx.Open, fx.Close)


def load():
    from kabu import lab
    from kabu.runner import load_config

    panel = lab.load(load_config(), cutoff=END).dev()
    codes = panel.codes("original")
    O, C, V = panel.opens[codes], panel.closes[codes], panel.volumes[codes].fillna(0)
    assert C.index[-1] <= END
    return panel, O, C, V, panel.dividends[codes]


def pct(x):
    return "–" if x is None or x != x else f"{x * 100:+.2f}%"


def num(x):
    return "–" if x is None or x != x else f"{x:.2f}"


def main():
    from kabu import lab

    panel, O, C, V, div = load()
    adr, used, missing, fx = load_abroad()
    d = everything(O, C, V, div, adr, fx)
    rep = lab.Report("time-of-day-dev", "時刻の癖（提案018、2019年まで）", panel,
                     "夜と日中の値上がりの差（49）、大きく離れて始まった日の戻り（50）、米国の夜の値段と東京の始値の差（7）は、費用を引いても取れるか。",
                     ["条件は12通り（1つのエッジに4通り）。全部 `research/proposals/018-time-of-day.md` に書いて、株価を見る前にコミットした。",
                      "費用は往復0.40%。同じ日を平均し、月ごとに平均してから t値を出す。",
                      "合格：費用込みの差が正、t値3以上、20か月以上、2012年〜2019年も正。保留：正で t値2以上。それ以外は不合格。",
                      "50 の4つと 7-1・7-2 は、始値を見てからその始値で買う形で、実際には買えない甘い見積もり。",
                      "2020年以降は読み込んでいない。"])
    rep.h("結果（12通り、全部）")
    rows = []
    for r, name in NAMES.items():
        g = d[d.rule == r]
        n, m, t = monthly(g)
        n2, m2, t2 = monthly(g[g.day >= RECENT])
        rows.append([f"{r} {name}", len(g), g.day.nunique(), n, pct(monthly(g, "raw")[1]), pct(m), num(t), f"{pct(m2)}（{num(t2)}、{n2}か月）", judge(g)])
    rep.table(["条件", "回数", "日の数", "月の数", "損益そのもの（費用込み）", "物差しとの差（費用込み）", "t値", "2012年〜2019年（t値）", "判定"], rows)
    rep.p("回数は、49-1・49-4・50-4 は日の数、49-2・49-3 は月の数、ほかは銘柄ごとの取引の数。1回（または1日、1か月）あたりの値。")
    g = d[d.rule == "50-4"]
    x = g.assign(z=g.gross - ROUND_INDEX)
    rep.p(f"参考：50-4 を先物の目安の費用（往復0.10%）で見ると {pct(monthly(x, 'z')[1])}（t値 {num(monthly(x, 'z')[2])}）、2012年〜は {pct(monthly(x[x.day >= RECENT], 'z')[1])}（{num(monthly(x[x.day >= RECENT], 'z')[2])}）。判定には使わない。")
    h = d[d.rule.isin(["49-2", "49-3"])].groupby("rule").turn.mean()
    rep.p("49-2・49-3 で、毎月入れ替えた割合の平均：" + "、".join(f"{k} {v:.0%}" for k, v in h.items()) + "。")

    rep.h("癖そのものの大きさ（費用の前。成績ではない）")
    rep.table(["条件", "物差しとの差", "t値", "2012年〜2019年", "t値"],
              [[f"{r} {n}", pct(monthly(d[d.rule == r], "gross")[1]), num(monthly(d[d.rule == r], "gross")[2]),
                pct(monthly(d[(d.rule == r) & (d.day >= RECENT)], "gross")[1]), num(monthly(d[(d.rule == r) & (d.day >= RECENT)], "gross")[2])] for r, n in NAMES.items()])
    night, mid = average(ratio(O, C.shift(1))), average(ratio(C, O))
    rep.p("全銘柄の平均の、1日あたりの値上がり（配当込み）。")
    parts = (("2000〜2005年", "2000", "2005"), ("2006〜2011年", "2006", "2011"), ("2012〜2019年", "2012", "2019"))
    rep.table(["期間", "夜", "日中", "日数"], [[k, f"{night[a:b].mean() * 100:+.3f}%", f"{mid[a:b].mean() * 100:+.3f}%", int(night[a:b].notna().sum())] for k, a, b in parts])

    rep.h("データの確認")
    close_to = lambda a, b: ((a / b - 1).abs() < 1e-6).astype(float).where(a.notna() & b.notna())       # 調整の丸めの分だけ幅を持たせる
    same, flat = close_to(O, C.shift(1)), close_to(O, C)
    f = lambda s, y: s[s.index.year == y].stack().mean()
    rep.table(["年", "銘柄の数（1日平均）", "始値が前日の終値とまったく同じ", "始値と終値がまったく同じ"],
              [[y, f"{C[C.index.year == y].notna().sum(axis=1).mean():.0f}", f"{f(same, y):.1%}", f"{f(flat, y):.1%}"] for y in sorted(set(C.index.year))])
    rich, move = adr_signals(O, C, V, div, adr, fx)
    own = ratio(O, C.shift(1))
    rep.table(["銘柄", "米国の記号", "使えた最初の日", "使えた日数", "計算した夜の動きと、実際の夜の動きの相関", "始値とのずれの標準偏差"],
              [[c, used[c], s.index[0].date() if len(s := rich[c].dropna()) else "なし", len(s), num(move[c].corr(own[c])), f"{rich[c].std() * 100:.2f}%"] for c in rich])
    rep.p(f"米国の値段が取れなかった銘柄：{'、'.join(missing) or 'なし'}。")
    rep.limit("始値は、その日の最初の約定の値段。9時ちょうどとは限らず、注文が偏った朝は、ずっと後のことがある。")
    rep.limit("7 の銘柄は、いまも米国の値段が取れる会社だけ。")
    print(rep.save(out_dir="research/verification").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main() if sys.argv[1:] == ["dev"] else sys.exit("使い方：… -- dev（2020年以降を見る入口はない）")
