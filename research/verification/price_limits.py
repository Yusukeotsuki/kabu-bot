"""ストップ高・ストップ安の翌日（提案020、エッジの一覧 41）。決まりは research/proposals/020-price-limits.md（結果を見る前に固定）。

    tools/lab.sh research/verification/price_limits.py -- check      データの確認だけ（日付と件数だけ。その後の値動きは出さない）
    tools/lab.sh research/verification/price_limits.py -- dev        2019年まで。4通りを全部出す

2020年以降の株価は、読み込んだ直後に捨てる。見る入口は作っていない。発注はしない。

制限値幅（1日に動ける幅）は、前の日の終値の「実際の円」で決まる。Yahoo の株価は分割のぶんを割り引いてあるので、
分割の記録を使って実際の円に戻してから、表と突き合わせる。
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
END, RECENT = pd.Timestamp("2019-12-31"), pd.Timestamp("2012-01-01")
NEW_TABLE = pd.Timestamp("2010-01-04")             # 制限値幅と呼値の表が変わった日（arrowhead の稼働）
FINE_TICK = pd.Timestamp("2014-01-14")             # 一部の大型株で、呼値（値段の刻み）が細かくなり始めた時期
HALVED = (pd.Timestamp("2001-09-12"), pd.Timestamp("2001-09-14"))      # 制限値幅が一時的に半分だった日
MIN_NAMES, STALE_MONTH = 30, 0.25
START, OLD_MAX = pd.Timestamp("2000-07-17"), 20000      # 表を確かめられた期間と、2009年までに使う値段の上限
ROUND, LATEST = 0.004, 10                                # 往復の費用、売れないときに延ばす営業日の上限
ALIKE = (0.8, 1.25)                                      # 「同じくらい動いた」とみなす、騰落率の大きさの比
RULES = {"41-1": ("up", 1), "41-2": ("up", 5), "41-3": ("down", 1), "41-4": ("down", 5)}
NAMES = {"41-1": "ストップ高の翌日、始値→終値", "41-2": "ストップ高の翌日、始値→5日目の終値",
         "41-3": "ストップ安の翌日、始値→終値", "41-4": "ストップ安の翌日、始値→5日目の終値"}

# 制限値幅。前の日の値段が EDGES[k-1] 以上 EDGES[k] 未満なら k 番目。
# 新しい表：日本取引所グループの公式ページ。古い表：東証の2009年4月の改正案にある「現行」の列。
EDGES = np.array([100, 200, 500, 700, 1000, 1500, 2000, 3000, 5000, 7000, 10000, 15000, 20000, 30000, 50000, 70000,
                  100000, 150000, 200000, 300000, 500000, 700000, 1000000, 1500000, 2000000, 3000000, 5000000], float)
OLD = np.array([30, 50, 80, 100, 100, 200, 300, 400, 500, 1000, 1000, 2000, 2000, 3000, 4000, 5000, 10000, 20000, 30000,
                40000, 50000, 100000, 100000, 200000, 300000, 400000, 500000, 1000000], float)
NEW = np.array([30, 50, 80, 100, 150, 300, 400, 500, 700, 1000, 1500, 3000, 4000, 5000, 7000, 10000, 15000, 30000, 40000,
                50000, 70000, 100000, 150000, 300000, 400000, 500000, 700000, 1000000], float)
# 呼値。値段が端の値「以下」なら、その刻み（端数の切り上げに使う）
TICK_EDGES = np.array([2000, 3000, 5000, 30000, 50000, 300000, 500000, 3000000], float)
TICK_OLD = np.array([1, 5, 10, 10, 50, 100, 1000, 1000, 10000], float)
TICK_NEW = np.array([1, 1, 5, 10, 50, 100, 500, 1000, 5000], float)
FINE_EDGES = np.array([1000, 3000, 10000, 30000, 100000], float)
FINE = np.array([0.1, 0.5, 1, 5, 10, 50], float)


def module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---- 制限値幅 ----

def width(base, new):
    """制限値幅（円）。new は、新しい表を使う日なら True。"""
    k = np.searchsorted(EDGES, base, side="right")
    return np.where(np.isfinite(base), np.where(new, NEW[k], OLD[k]), np.nan)


def round_up(price, new):
    """呼値に満たない端数を切り上げる（規則第2条。上限も下限も切り上げ）。"""
    k = np.searchsorted(TICK_EDGES, price, side="left")
    tick = np.where(new, TICK_NEW[k], TICK_OLD[k])
    return np.ceil(price / tick - 1e-7) * tick, tick


def round_up_fine(price):
    tick = FINE[np.searchsorted(FINE_EDGES, price, side="left")]
    return np.ceil(price / tick - 1e-7) * tick


def noise(price):
    """元の値段に戻すときの計算の誤差として許す幅。刻みの最小（0.1円か1円）より十分に小さい。"""
    return np.maximum(0.02, price * 3e-6)


def bounds(base, days):
    """その日の上限と下限。細かい呼値の銘柄もありうるので、2通り返す（3つ目は、ふつうの呼値の刻み）。"""
    new = np.asarray(days >= NEW_TABLE)[:, None] & np.ones(base.shape, bool)
    fine = np.asarray(days >= FINE_TICK)[:, None]
    w = width(base, new)
    up, tick = round_up(base + w, new)
    down, _ = round_up(np.maximum(base - w, 1), new)
    return {"w": w, "tick": tick, "up": up, "down": down, "up2": np.where(fine, round_up_fine(base + w), up),
            "down2": np.where(fine, round_up_fine(np.maximum(base - w, 1)), down)}


def at(price, b, side):
    """値段が、制限値幅の上限（または下限）にちょうど一致するか。"""
    with np.errstate(invalid="ignore"):
        return (np.abs(price - b[side]) <= noise(price)) | (np.abs(price - b[side + "2"]) <= noise(price))


def split_factor(splits, index):
    """その日より後の分割の比率をすべて掛けたもの。Yahoo の値段に掛けると、その日の実際の円に戻る。"""
    s = splits.where(splits > 0, 1.0).fillna(1.0)
    after = s[::-1].cumprod()[::-1].shift(-1).fillna(1.0)      # その行の日の分割は含めない
    pos = splits.index.searchsorted(index, side="right") - 1   # index の日以前の、最後の行
    first = s.prod()
    vals = np.where((pos >= 0)[:, None], after.to_numpy()[np.maximum(pos, 0)], first.to_numpy()[None, :])
    return pd.DataFrame(vals, index, splits.columns)


def classify(yen, volume, special):
    """日ごと・銘柄ごとの印。前の日と、その日の終値だけで決まる。special は権利落ちか分割の日（基準の値段が変わるので使わない）。"""
    base = yen.shift(1)
    b = bounds(base.to_numpy(), yen.index)
    P, B = yen.to_numpy(), base.to_numpy()
    ok = np.isfinite(P) & np.isfinite(B) & (volume.to_numpy() > 0) & (volume.shift(1).to_numpy() > 0) & ~special.to_numpy()
    ok &= ~((yen.index >= HALVED[0]) & (yen.index <= HALVED[1]))[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        used = np.where(ok, (P - B) / b["w"], np.nan)          # 制限値幅の何割動いたか（符号つき）
        slack = b["tick"] + noise(P)
        up, down = ok & at(P, b, "up"), ok & at(P, b, "down")
        beyond = ok & ~up & ~down & ((P > b["up"] + slack) | (P < b["down"] - slack))
        within = ok & ~up & ~down & ~beyond & (np.minimum(np.abs(P - b["up"]), np.abs(P - b["down"])) <= slack)
    f = lambda x: pd.DataFrame(x, yen.index, yen.columns)
    return {"up": f(up), "down": f(down), "beyond": f(beyond), "within": f(within), "used": f(used), "base": base, "ok": f(ok)}


# ---- 読み込み ----

def load():
    from kabu import factors, lab
    from kabu.runner import load_config
    cfg = load_config()
    p = lab.load(cfg, cutoff=END).dev()
    codes = p.codes("original")
    # 分割の記録だけは2020年以降も使う（いまの値段の単位から、当時の円に戻すため）。2020年以降の株価は使わない
    splits = factors.load_dividends(Path(lab.settings(cfg)["cache_dir"]))[2].reindex(columns=codes)
    days = module("calendar_flows_b").tokyo_sessions()
    days = days[days <= END]
    fac = split_factor(splits, days)
    g = lambda df: df[codes].reindex(days)
    O, C, H, V, raw = g(p.opens), g(p.closes), g(p.highs), g(p.volumes).fillna(0), g(p.raw_closes)
    yen = raw * fac
    ratio = yen / C                                            # 調整後の値段を、その日の実際の円に戻す倍率
    special = (g(p.dividends).fillna(0) != 0) | (splits.reindex(days).fillna(0) != 0)
    d = {"O": O, "C": C, "V": V, "yen": yen, "open_yen": O * ratio, "high_yen": H * ratio, "special": special, "factor": fac}
    assert max(x.index.max() for x in d.values()) <= END, "2020年以降が混じっている"
    extra = p.closes.index.difference(days)
    d["missing"] = int((C.notna().sum(axis=1) < MIN_NAMES).sum())
    d["extra"] = len(extra)
    return p, d


def broken_months(O, C):
    """始値が前の日の終値と同じ銘柄が、1日平均で4分の1以上ある月（提案018の点検と同じ数え方）。"""
    prev = C.shift(1)
    known = O.notna() & prev.notna()
    day = (((O / prev - 1).abs() < 1e-6) & known).sum(axis=1) / known.sum(axis=1).where(lambda n: n >= MIN_NAMES)
    m = day.groupby(day.index.to_period("M")).mean()
    return m[m >= STALE_MONTH]


# ---- データの確認（値動きは出さない）----

def check():
    from kabu import lab
    p, d = load()
    yen, V, O = d["yen"], d["V"], d["O"]
    k = classify(yen, V, d["special"])
    rep = lab.Report("price-limits-check", "ストップ高・ストップ安の印は、正しく付けられるか（件数だけ、2019年まで）", p,
                     "実際の円に戻した終値は、制限値幅の表の上限・下限にちょうど一致するか。",
                     ["その後の値動きは計算も出力もしない。日付と件数だけ。", "2020年以降の株価は、読み込んだ直後に捨てた。"])
    rep.p(f"もとからの {yen.shape[1]} 銘柄。取引所の営業日 {len(yen)} 日のうち、株価がほとんど無い日 {d['missing']} 日。営業日でないのに行があって捨てた日 {d['extra']} 日。")
    yr = yen.index.year
    rep.h("1. 実際の円に戻せているか（1円の倍数からのずれ）")
    off = (yen - yen.round()).abs()
    off = off.where(yen < 20000)
    rows = []
    for y in range(2000, 2020):
        a, f = off[yr == y].to_numpy(), d["factor"][yr == y].to_numpy()
        for name, m in (("分割なし", f == 1), ("あとで分割あり", f != 1)):
            x = a[m & np.isfinite(a)]
            if len(x):
                rows.append([y, name, len(x)] + [f"{(x > z).mean():.1%}" for z in (0.001, 0.01, 0.02, 0.05)])
    rep.table(["年", "銘柄", "銘柄×日", "0.001円を超える", "0.01円を超える", "0.02円を超える", "0.05円を超える"], rows)
    rep.h("2. 上限・下限にちょうど一致した件数")
    rep.p("「あと1刻み以内」と「幅を超えた」は、本来ほとんど起きないはず。多ければ、値段の復元か表が間違っている。")
    size = k["used"].abs()
    groups = {"2万円未満": k["base"] < 20000, "2万円以上": k["base"] >= 20000}
    for name, g in groups.items():
        rows = []
        for y in range(2000, 2020):
            m = (yr == y)[:, None] & g
            if y == 2000:
                rows.append(["2000（7/16まで）"] + row(k, size, m & (yen.index < pd.Timestamp("2000-07-17"))[:, None]))
                m = m & (yen.index >= pd.Timestamp("2000-07-17"))[:, None]
            rows.append([y] + row(k, size, m))
        rep.p(f"前の日の値段が{name}：")
        rep.table(["年", "上限に一致", "下限に一致", "あと1刻み以内", "幅を超えた", "幅の90〜99%（本物の値動きも含む）"], rows)
    rep.h("3. 表は時期に合っているか（反対の時期の表を当てたときの一致）")
    rows = []
    global NEW_TABLE
    keep = NEW_TABLE
    for label, day in (("正しい切り替え日（2010-01-04）", keep), ("ずっと新しい表", pd.Timestamp("1990-01-01")), ("ずっと古い表", pd.Timestamp("2100-01-01"))):
        NEW_TABLE = day
        z = classify(yen, V, d["special"])
        for a, b in (("2000-07-17", "2009-12-31"), ("2010-01-04", "2019-12-31")):
            m = ((yen.index >= a) & (yen.index <= b))[:, None] & (z["base"] >= 700) & (z["base"] < 20000) & ~((z["base"] >= 5000) & (z["base"] < 7000))
            rows.append([label, f"{a}〜{b}"] + row(z, z["used"].abs(), m))
    NEW_TABLE = keep
    rep.p("2つの表で幅が違う価格帯（700円以上2万円未満、5,000〜7,000円を除く）だけで数えた。")
    rep.table(["使った表", "期間", "上限に一致", "下限に一致", "あと1刻み以内", "幅を超えた", "幅の90〜99%"], rows)
    rep.h("4. 翌朝の状態（件数だけ）")
    bad = broken_months(O, d["C"])
    rep.p(f"始値の記録が壊れている月は {len(bad)}：" + "、".join(f"{a} {b:.0%}" for a, b in bad.items()) + "。")
    b2 = bounds(yen.to_numpy(), yen.index + pd.Timedelta(days=1))
    nxt, vol = d["open_yen"].shift(-1).to_numpy(), V.shift(-1).to_numpy()
    out = yen.index.to_period("M").isin(bad.index)
    rows = []
    for name in ("up", "down"):
        for label, m in (("壊れた月を除く", ~out), ("壊れた月だけ", out)):
            e = k[name].to_numpy() & m[:, None] & (yen.index >= pd.Timestamp("2000-07-17"))[:, None]
            low = (k["base"] < 20000).to_numpy()
            for g, s in (("2万円未満", low), ("2万円以上", ~low)):
                x = e & s
                stale = (d["O"].shift(-1) / d["C"] - 1).abs().to_numpy() < 1e-6
                rows.append([{"up": "ストップ高", "down": "ストップ安"}[name], label, g, int(x.sum()), len(set(yen.index[x.any(axis=1)].to_period("M"))),
                             int((x & ~(np.isfinite(nxt) & (vol > 0))).sum()), int((x & at(nxt, b2, "up")).sum()), int((x & at(nxt, b2, "down")).sum()), int((x & stale).sum())])
    rep.table(["", "月", "前の日の値段", "件数", "月の数", "翌日に売買か値段の記録なし", "翌朝も上限で始まる", "翌朝も下限で始まる", "翌朝の始値が前日の終値と同じ"], rows)
    print(rep.save(out_dir="research/verification").read_text(encoding="utf-8"))


def row(k, size, m):
    n = lambda x: int((x & m).to_numpy().sum())
    near = (size >= 0.9) & (size < 1) & ~k["up"] & ~k["down"] & ~k["within"] & ~k["beyond"]
    return [n(k["up"]), n(k["down"]), n(k["within"]), n(k["beyond"]), n(near)]


# ---- 売買 ----

def known_table(base, days):
    """制限値幅の表を確かめられた銘柄×日。"""
    late = np.asarray(days >= NEW_TABLE)[:, None]
    return np.asarray(days >= START)[:, None] & (late | (base.to_numpy() < OLD_MAX))


def simulate(d, k, flags, side, hold, wide=False):
    """flags の日に合図。翌営業日の始値で買い、hold 日目の終値で売る。1行＝1回の取引。

    ex は費用込みの、同じ始値→同じ終値の全銘柄の平均との差。month は買った月。count に、取引しなかった理由ごとの件数を入れる。
    """
    O, C, V, days = d["O"].to_numpy(), d["C"].to_numpy(), d["V"].to_numpy(), d["C"].index
    nxt = bounds(np.vstack([np.full((1, C.shape[1]), np.nan), d["yen"].to_numpy()[:-1]]), days)      # その日の上限・下限（前の日の終値から）
    open_up, open_down = at(d["open_yen"].to_numpy(), nxt, "up"), at(d["open_yen"].to_numpy(), nxt, "down")
    stuck = k["down"].to_numpy() | ~(V > 0) | ~np.isfinite(C)
    use = flags if wide else flags & known_table(k["base"], days)
    rows, count = [], dict.fromkeys(["合図", "翌日の記録なし", "翌朝も上限で買えない", "前の取引と重なる", "期間の終わり", "取引", "翌朝も下限で始まる", "売る日を延ばした"], 0)
    cache = {}

    def market(a, b):
        if (a, b) not in cache:
            x = C[b] / O[a] - 1
            x = x[np.isfinite(x)]
            cache[a, b] = x.mean() if len(x) >= MIN_NAMES else np.nan
        return cache[a, b]

    for j in range(C.shape[1]):
        free = -1
        for i in np.flatnonzero(use[:, j]):
            count["合図"] += 1
            a, b = i + 1, i + hold
            if b >= len(days):
                count["期間の終わり"] += 1
                continue
            if not np.isfinite(O[a, j]) or not V[a, j] > 0:
                count["翌日の記録なし"] += 1
                continue
            if side == "up" and open_up[a, j]:
                count["翌朝も上限で買えない"] += 1
                continue
            if i < free:
                count["前の取引と重なる"] += 1
                continue
            last = min(b + LATEST, len(days) - 1)
            while b < last and stuck[b, j]:
                b += 1
            if not np.isfinite(C[b, j]) or not np.isfinite(market(a, b)):
                count["翌日の記録なし"] += 1
                continue
            free = b
            count["取引"] += 1
            count["翌朝も下限で始まる"] += int(open_down[a, j])
            count["売る日を延ばした"] += int(b > i + hold)
            r = C[b, j] / O[a, j] - 1
            rows.append({"day": days[i], "month": days[a].to_period("M"), "code": d["C"].columns[j], "raw": r - ROUND, "gross": r - market(a, b),
                         "ex": r - market(a, b) - ROUND, "size": abs(C[i, j] / C[i - 1, j] - 1), "same": abs(O[a, j] / C[i, j] - 1) < 1e-6,
                         "gap": O[a, j] / C[i, j] - 1 - np.nanmean(O[a] / C[i] - 1), "sold": days[b]})
    cols = ["day", "month", "code", "raw", "gross", "ex", "size", "same", "gap", "sold"]
    return pd.DataFrame(rows, columns=cols), count


def nearly(d, k, side):
    """大きく動いたが、制限値幅には届かなかった銘柄×日（あと1刻み以内と、表に合わないものは入れない）。"""
    r = d["C"] / d["C"].shift(1) - 1
    big = r >= 0.04 if side == "up" else r <= -0.04
    return (big & k["ok"].astype(bool) & ~k["up"] & ~k["down"] & ~k["within"] & ~k["beyond"]).to_numpy()


def matched(events, others):
    """制限値幅で止まった取引と、同じ年に同じくらい動いた取引の平均との差。相手がいない取引は数えない。"""
    out = events.copy()
    pools = {y: (g["size"].to_numpy(), g["gross"].to_numpy()) for y, g in others.groupby(others.day.dt.year)}
    ref, n = [], []
    for e in events.itertuples():
        s, g = pools.get(e.day.year, (np.array([]), np.array([])))
        x = g[(s >= ALIKE[0] * e.size) & (s <= ALIKE[1] * e.size)]
        ref.append(x.mean() if len(x) else np.nan)
        n.append(len(x))
    out["ref"], out["pairs"] = ref, n
    out["limit"] = out["gross"] - out["ref"]
    return out.dropna(subset=["limit"])


def monthly(t, col="ex"):
    m = t.groupby("month")[col].mean().dropna()
    sd = m.std(ddof=1) if len(m) >= 3 else np.nan
    return len(m), m.mean() if len(m) else np.nan, m.mean() / sd * len(m) ** 0.5 if sd > 0 else np.nan


def judge(t):
    n, m, v = monthly(t)
    late = monthly(t[t.day >= RECENT])[1]
    if m > 0 and v >= 3 and n >= 20 and late > 0:
        return "合格"
    return "保留" if m > 0 and v >= 2 else "不合格"


def pct(x):
    return "–" if x != x else f"{x * 100:+.2f}%"


def num(x):
    return "–" if x != x else f"{x:.2f}"


HEAD = ["条件", "取引の数", "月の数", "損益そのもの（費用込み）", "差（費用の前。成績ではない）", "全銘柄の平均との差（費用込み）", "t値", "2012〜2019年の差（t値、月の数、取引の数）"]


def line(name, t):
    n, m, v = monthly(t)
    late = t[t.day >= RECENT]
    n2, m2, v2 = monthly(late)
    return [name, len(t), n, pct(monthly(t, "raw")[1]), pct(monthly(t, "gross")[1]), pct(m), num(v), f"{pct(m2)}（{num(v2)}、{n2}か月、{len(late)}回）"]


def run(d, bad, wide=False):
    """4つの条件の取引と、比べる相手の取引。bad は始値の記録が壊れている月（ここでは除かない）。"""
    k = classify(d["yen"], d["V"], d["special"])
    out = {}
    for rule, (side, hold) in RULES.items():
        t, count = simulate(d, k, k[side].to_numpy(), side, hold, wide)
        o, _ = simulate(d, k, nearly(d, k, side), side, hold, wide)
        for x in (t, o):
            x["broken"] = x["month"].isin(bad.index)
        out[rule] = (t, o, count)
    return out


def dev():
    from kabu import lab
    p, d = load()
    bad = broken_months(d["O"], d["C"])
    res, wide = run(d, bad), run(d, bad, wide=True)
    rep = lab.Report("price-limits-dev", "ストップ高・ストップ安の翌日（提案020、2019年まで）", p,
                     "ストップ高・ストップ安で終わった株を翌営業日の始値で買うと、同じ日の全銘柄の平均を上回るか。それは制限値幅で止められたことの効果か。",
                     ["条件は4通り（`research/proposals/020-price-limits.md`）。全部出す。往復 0.40% を引く。月を単位に t値を出す。",
                      f"判定は、始値の記録が壊れている {len(bad)} か月に買う取引を除いた数字で行う。除かない数字も並べる。",
                      "制限値幅の表を確かめられた期間と値段だけ：2000-07-17〜（2009年までは、前の日の値段が2万円未満だけ）。",
                      "2020年以降の株価は、読み込んだ直後に捨てた（分割の記録だけは、実際の円に戻すために使う）。"])
    clean = lambda t: t[~t.broken]
    rep.h("1. 判定")
    rep.table(HEAD + ["判定"], [line(f"{r} {NAMES[r]}", clean(res[r][0])) + [judge(clean(res[r][0]))] for r in RULES])
    rep.h("2. 制限値幅そのものの効果か（同じ年に同じくらい動いて、制限値幅に届かなかった銘柄との差）")
    rows = []
    for r in RULES:
        m = matched(clean(res[r][0]), clean(res[r][1]))
        n, a, v = monthly(m, "limit")
        n2, a2, v2 = monthly(m[m.day >= RECENT], "limit")
        rows.append([f"{r} {NAMES[r]}", len(m), n, pct(monthly(m, "gross")[1]), pct(monthly(m, "ref")[1]), pct(a), num(v), f"{pct(a2)}（{num(v2)}、{n2}か月）", f"{m.pairs.median():.0f}" if len(m) else "–"])
    rep.p("どちらも費用の前（同じだけ費用がかかるので、差し引くと消える）。成績ではない。")
    rep.table(["条件", "比べられた取引", "月の数", "止まった銘柄（全銘柄の平均との差）", "届かなかった銘柄（同）", "2つの差", "t値", "2012〜2019年の2つの差（t値）", "相手の数（中央値）"], rows)
    rep.h("3. 参考（判定に使わない）")
    rows = []
    for r in RULES:
        rows += [line(f"{r} 始値の壊れた月も入れる", res[r][0]), line(f"{r} 壊れた月だけ", res[r][0][res[r][0].broken]),
                 line(f"{r} 判定の数字から、始値が前の日の終値と同じ取引を除く", clean(res[r][0])[~clean(res[r][0]).same]),
                 line(f"{r} 2009年までの2万円以上も入れる", clean(wide[r][0]))]
    rep.table(HEAD, rows)
    rep.h("4. 待っていた人の大きさ（終値→翌朝の始値、全銘柄の平均との差。買えない値段からの動きなので、成績ではない）")
    rows = []
    for r in ("41-1", "41-3"):
        t, o = clean(res[r][0]), clean(res[r][1])
        n, a, v = monthly(t, "gap")
        m = matched(t.assign(gross=t.gap), o.assign(gross=o.gap))
        rows.append([{"41-1": "ストップ高", "41-3": "ストップ安"}[r], len(t), n, pct(a), num(v), pct(monthly(m, "ref")[1]), f"{pct(monthly(m, 'limit')[1])}（{num(monthly(m, 'limit')[2])}）"])
    rep.table(["", "取引の数", "月の数", "翌朝までの動き", "t値", "届かなかった銘柄", "2つの差（t値）"], rows)
    rep.h("5. 合図から取引まで（始値の壊れた月も含む件数）")
    keys = list(res["41-1"][2])
    rep.table(["条件"] + keys, [[r] + [res[r][2][x] for x in keys] for r in RULES])
    rep.h("6. 年ごと（判定の数字。費用込みの差、取引の数）")
    rep.table(["条件", "年ごと"], [[r, "、".join(f"{y} {pct(g.ex.mean())}（{len(g)}）" for y, g in clean(res[r][0]).groupby(clean(res[r][0]).day.dt.year))] for r in RULES])
    rep.table(["条件", "1回ごとの中央値（費用込みの差）", "プラスの割合", "最悪", "最良", "銘柄の数"],
              [[r, pct(t.ex.median()), f"{(t.ex > 0).mean():.0%}", pct(t.ex.min()), pct(t.ex.max()), t.code.nunique()] for r in RULES for t in [clean(res[r][0])]])
    rep.limit("ストップ安のあとに上場をやめた会社が入っていないので、ストップ安の買い（41-3・41-4）は実際より良く出る。")
    rep.limit("1日中売買が成立しなかったストップ高・安は、株価の記録からは分からず、入っていない。")
    rep.limit("始値で必ず買えるとした。ストップ高の翌朝は値段が飛びやすく、実際のずれは 0.10% より大きい可能性がある。")
    print(rep.save(out_dir="research/verification").read_text(encoding="utf-8"))


if __name__ == "__main__":
    modes = {"check": check, "dev": dev}
    modes[sys.argv[1]]() if len(sys.argv) == 2 and sys.argv[1] in modes else sys.exit("引数は check か dev")
