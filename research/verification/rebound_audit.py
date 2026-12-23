"""提案010の測り方の点検（6節）。診断だけで、合否は変えない。

    tools/lab.sh research/verification/rebound_audit.py
"""
import importlib.util

import numpy as np
import pandas as pd

from kabu import lab
from kabu.runner import load_config, settled_cutoff

spec = importlib.util.spec_from_file_location("rebound", "research/verification/rebound.py")
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)
DEPTH, SPANS = -0.15, (20, 60, 120, 250, 500)
PERIODS = {"2019年まで": ("2001-01-01", "2019-12-31"), "2020年以降": ("2020-01-01", None)}
CRASHES = {"2008年9〜12月（リーマン）": ("2008-09-01", "2008-12-31"), "2011年3月（震災）": ("2011-03-01", "2011-03-31"), "2015年8〜9月（中国）": ("2015-08-01", "2015-09-30"),
           "2016年1〜2月（円高）": ("2016-01-01", "2016-02-29"), "2020年2〜4月（コロナ）": ("2020-02-01", "2020-04-30"), "2024年8月（円高の急変）": ("2024-08-01", "2024-08-31"),
           "2025年4月（関税）": ("2025-04-01", "2025-04-30")}


def again(closes, index):
    """別の書き方で作り直した、急落の一覧と原因。rebound.py の events・share は使わない。"""
    r, m = closes.pct_change(fill_method=None), index.pct_change(fill_method=None)
    hit = (closes / closes.shift(5) <= 1 + DEPTH)
    out = {}
    for code in closes:
        last = None
        for t in np.flatnonzero(hit[code].to_numpy()):
            if last is not None and t - last < 20:
                continue
            last = t
            five = r[code].iloc[t - 4:t + 1]
            if five.abs().max() >= .4 or t - 4 - 250 < 1:
                continue
            past = slice(t - 4 - 250, t - 4)
            y, x = r[code].iloc[past], m.iloc[past]
            ok = y.notna() & x.notna()
            if ok.sum() < 200:
                continue
            Y, X = r.iloc[past][ok], x[ok]
            Y = Y.loc[:, Y.notna().all() & r.iloc[t - 4:t + 1].notna().all()]
            if code not in Y or Y.shape[1] < 20 or m.iloc[t - 4:t + 1].isna().any():
                continue
            A = np.column_stack([np.ones(len(X)), X])
            res = Y - A @ np.linalg.lstsq(A, Y.to_numpy(), rcond=None)[0]
            top = res.corrwith(res[code]).drop(code).sort_values(ascending=False, kind="stable").index[:5]
            B = np.column_stack([np.ones(len(X)), X, Y[top].mean(axis=1)])            # 似た5銘柄の騰落をそのまま使う
            _, b1, b2 = np.linalg.lstsq(B, Y[code].to_numpy(), rcond=None)[0]
            s = (b1 * m.iloc[t - 4:t + 1].sum() + b2 * r[top].iloc[t - 4:t + 1].mean(axis=1).sum()) / five.sum()
            out[(t, closes.columns.get_loc(code))] = "ext" if s >= 2 / 3 else "own" if s <= 1 / 3 else "mix"
    return out


def reach(C, i, j, target, n):
    """n 営業日以内に、終値が target 以上になったか。先が足りなければ None。"""
    return None if i + n >= len(C) else bool(np.nanmax(C[i + 1:i + n + 1, j]) >= target)


def ordinary(C, j, gain, n, lo, hi, busy):
    """同じ銘柄が、ふつうの日から n 営業日以内に gain だけ上がった割合。"""
    c = pd.Series(C[:, j])
    top = c[::-1].rolling(n, min_periods=n).max()[::-1].shift(-1).to_numpy()
    use = np.zeros(len(C), bool)
    use[lo:hi] = True
    use &= ~busy[:, j] & np.isfinite(top) & np.isfinite(C[:, j])
    return float((top[use] >= C[use, j] * (1 + gain)).mean()) if use.sum() >= 100 else np.nan


def q(day, x):
    return lab.stats(pd.Series(np.asarray(x, float)).groupby(pd.PeriodIndex(day, freq="Q")).mean())


def main():
    panel = lab.load(load_config(), cutoff=settled_cutoff())
    codes = panel.codes("original")
    closes, days = panel.closes[codes], panel.closes.index
    C, O = closes.to_numpy(float), panel.opens[codes].to_numpy(float)
    index = panel.index_closes["^N225"].reindex(days)
    ev = [e for e in rb.events(C, O, index.to_numpy(float), DEPTH) if days[e[0]] >= pd.Timestamp("2001-01-01")]
    rep = lab.Report("rebound-audit", "急落の戻りの検証：測り方の点検（診断。合否は変えない）", panel,
                     question="「外の原因で下げた分は、いずれ戻る」が、合格の線に届かなかったのは、計算や測り方のせいか。",
                     rules=["点検する項目は、研究を動かす前に提案010の6節に書いた。", "対象は、5営業日で15%以上の急落だけ。"])

    b = {k: v for k, v in again(closes, index).items() if days[k[0]] >= pd.Timestamp("2001-01-01")}
    a = {(i, j): c for i, j, c in ev}
    both = set(a) & set(b)
    rep.h("1. 計算の誤りはないか（別の書き方で作り直し）")
    rep.p(f"急落の数：もとの計算 {len(a)}、作り直し {len(b)}、両方にあるもの {len(both)}。原因の分類が同じもの {sum(a[k] == b[k] for k in both)} / {len(both)}。")
    rows = []
    for name, (s, e) in PERIODS.items():
        for label, src in (("もとの計算", a), ("作り直し", b)):
            t = rb.trades(C, O, days, [(i, j, c) for (i, j), c in src.items() if c == "ext" and days[i] >= pd.Timestamp(s) and (e is None or days[i] <= pd.Timestamp(e))], "A", "full60", panel.cost)
            rows.append([name, label, len(t), lab.pct(rb.summary(t)["q"]["mean"]), lab.num(rb.summary(t)["q"]["t"])])
    rep.table(["期間", "", "回数", "全銘柄との差", "t値"], rows)
    rng = np.random.default_rng(0)
    pick = sorted(rng.choice([k for k, (i, j, c) in enumerate(ev) if c == "ext"], 6, replace=False))
    rows = []
    for k in pick:
        i, j, _ = ev[k]
        x = rb.exit_day(C, i, i, j, "full60")
        rows.append([panel.names[codes[j]], str(days[i].date()), f"{C[i - 5, j]:,.0f}", f"{C[i, j]:,.0f}", f"{O[i + 1, j]:,.0f}", "–" if x is None else str(days[x].date()), "–" if x is None else f"{O[x + 1, j]:,.0f}"])
    rep.p("無作為に選んだ6回の中身（調整後の株価）：")
    rep.table(["会社", "急落を数えた日", "急落前", "その日の終値", "翌朝の買値", "売ると決めた日", "翌朝の売値"], rows)

    rep.h("2. 物差し：損益そのものを、ふつうの時期と比べる（外の原因、翌朝買い、急落前に戻ったら売る・60営業日まで）")
    rows = []
    for name, (s, e) in PERIODS.items():
        mine = [x for x in ev if x[2] == "ext" and days[x[0]] >= pd.Timestamp(s) and (e is None or days[x[0]] <= pd.Timestamp(e))]
        t = rb.trades(C, O, days, mine, "A", "full60", panel.cost)
        lo, hi = days.searchsorted(pd.Timestamp(s)), len(days) if e is None else days.searchsorted(pd.Timestamp(e), "right")
        usual = {n: float(np.nanmean(O[lo + 1 + n:hi] / O[lo + 1:hi - n] - 1)) for n in sorted(set(t["held"]))}
        u = t["held"].map(usual)
        fell = [np.nanmean(C[i] / C[i - 5] - 1) for i, _, _ in mine]
        rows.append([name, len(t), lab.pct(q(t["day"], t["ret"])["mean"]), lab.pct(q(t["day"], u)["mean"]), lab.pct(q(t["day"], t["base"] - u)["mean"]), lab.pct(q(t["day"], t["ex"])["mean"]), lab.num(q(t["day"], t["ret"] - u)["t"]), lab.pct(np.mean(fell), 1)])
    rep.table(["期間", "回数", "損益そのもの（費用込み）", "＝ ふつうの時期に同じ日数持った分", "＋ 急落のあと、全銘柄が戻った分", "＋ その銘柄を選んだ分", "ふつうの時期との差のt値", "急落の5日間の、全銘柄の平均の下げ"], rows)

    busy = np.zeros(C.shape, bool)
    for i, j, _ in ev:
        busy[max(0, i - 25):i + 21, j] = True
    rep.h("3. 期間：急落前の値段まで戻った割合（かっこ内は、同じ銘柄が、ふつうの日から同じ幅だけ上がった割合）")
    rows = []
    for name, (s, e) in PERIODS.items():
        lo, hi = days.searchsorted(pd.Timestamp(s)), len(days) if e is None else days.searchsorted(pd.Timestamp(e), "right")
        for c in ("ext", "own"):
            mine = [x for x in ev if x[2] == c and lo <= x[0] < hi]
            cells = []
            for n in SPANS:
                v = [(reach(C, i, j, C[i - 5, j], n), ordinary(C, j, C[i - 5, j] / C[i, j] - 1, n, lo, hi, busy)) for i, j, _ in mine if i + n < len(C)]
                cells.append(f"{np.mean([x for x, _ in v]) * 100:.0f}%（{np.nanmean([y for _, y in v]) * 100:.0f}%）" if v else "–")
            rows.append([name, rb.CAUSES[c], len(mine), *cells])
    rep.table(["期間", "原因", "回数", *[f"{n}日以内" for n in SPANS]], rows)

    rep.h("4. 急落前の値段：高値の近くから急に下げたか、下げている途中だったか（外の原因）")
    rows = []
    for name, (s, e) in PERIODS.items():
        for near in (True, False):
            mine = [x for x in ev if x[2] == "ext" and days[x[0]] >= pd.Timestamp(s) and (e is None or days[x[0]] <= pd.Timestamp(e))
                    and (C[x[0] - 5, x[1]] >= .95 * np.nanmax(C[max(0, x[0] - 64):x[0] - 4, x[1]])) == near]
            t = rb.trades(C, O, days, mine, "A", "full60", panel.cost)
            back = [f"{np.mean(v) * 100:.0f}%" if (v := [reach(C, i, j, C[i - 5, j], n) for i, j, _ in mine if i + n < len(C)]) else "–" for n in (20, 60, 250)]
            z = rb.summary(t)
            rows.append([name, "高値の近くから" if near else "下げている途中", len(mine), *back, "–" if t.empty else lab.pct(q(t["day"], t["ret"])["mean"]), lab.pct(z["q"]["mean"]), lab.num(z["q"]["t"])])
    rep.table(["期間", "", "回数", "20日以内に戻った", "60日以内", "250日以内", "損益そのもの", "全銘柄との差", "差のt値"], rows)

    rep.h("5. 翌朝の値段：買う前に戻っていないか")
    for name, (s, e) in PERIODS.items():
        g = [O[i + 1, j] / C[i, j] - 1 for i, j, c in ev if c == "ext" and i + 1 < len(O) and days[i] >= pd.Timestamp(s) and (e is None or days[i] <= pd.Timestamp(e))]
        rep.p(f"{name}：急落を数えた日の終値から翌朝の始値まで、平均 {lab.pct(np.nanmean(g))}（中央値 {lab.pct(np.nanmedian(g))}）。")

    rep.h("6. 暴落ごと（外の原因）")
    rows = []
    for name, (s, e) in CRASHES.items():
        mine = [x for x in ev if x[2] == "ext" and pd.Timestamp(s) <= days[x[0]] <= pd.Timestamp(e)]
        if not mine:
            rows.append([name, 0] + ["–"] * 6)
            continue
        t = rb.trades(C, O, days, mine, "A", "full60", panel.cost)
        back = [f"{np.mean(v) * 100:.0f}%" if (v := [reach(C, i, j, C[i - 5, j], n) for i, j, _ in mine if i + n < len(C)]) else "–" for n in (20, 60, 250, 500)]
        rows.append([name, len(mine), *back, lab.pct(t["ret"].mean(), 1), lab.pct(t["base"].mean(), 1)])
    rep.table(["暴落", "回数", "20日以内に戻った", "60日以内", "250日以内", "500日以内", "損益そのもの", "同じ日に買った全銘柄"], rows)
    rep.limit("結果を見たあとの診断。ここで良く見えた分け方は、証拠にしない。")
    rep.limit("「戻った割合」は、急落のあとに消えた会社が入っていないので、高めに出る。")
    path = rep.save(out_dir="research/verification")
    print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
