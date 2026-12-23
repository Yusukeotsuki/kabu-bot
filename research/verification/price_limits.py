"""ストップ高・ストップ安の翌日（提案020、エッジの一覧 41）。決まりは research/proposals/020-price-limits.md（結果を見る前に固定）。

    tools/lab.sh research/verification/price_limits.py -- check      データの確認だけ（日付と件数だけ。その後の値動きは出さない）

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


if __name__ == "__main__":
    mode = sys.argv[1:]
    check() if mode == ["check"] else sys.exit("引数は check だけ（まだ成績を出す入口はない）")
