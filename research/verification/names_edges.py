"""個別の銘柄の3つのエッジ（提案019：48 業種の連想、42 株式分割、8 伊藤園の優先株）。

決まりは research/proposals/019-names.md（結果を見る前に固定）。

    tools/lab.sh research/verification/names_edges.py -- dev        2019年まで。12通りを全部出す

2020年以降は、読み込んだ直後に捨てる。この版には、2020年以降を見る入口を作っていない。
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

END, RECENT = pd.Timestamp("2019-12-31"), pd.Timestamp("2012-01-01")
ROUND = 0.004                                      # 往復の費用
NEW_SPLIT_RULE = pd.Timestamp("2006-01-04")        # 分割で増えた株が、すぐ売買できるようになった日
MIN_TURNOVER = 1e7
SEASONS = ((1, "1月"), (4, "4月"), (7, "7月"), (10, "10月"))      # それぞれ20日から翌月20日まで

# 日経平均の構成銘柄の業種分け（日経の公式ページ、2026-12-23 時点）。もとからの対象のうち3社以上ある業種だけ
SECTORS = {
    "電気機器": "6479 6501 6503 6504 6506 6645 6701 6702 6723 6752 6758 6762 6857 6861 6902 6920 6954 6971 6981 7735 7751 7752 8035",
    "情報通信": "3659 4307 4689 4704 7974 9432 9433 9434 9984", "サービス": "2413 4324 4661 4755 6098 6178 9735",
    "化学": "3407 4063 4188 4452 4901 4911 6988", "医薬品": "4502 4503 4507 4519 4523 4568 4578",
    "機械": "6273 6301 6326 6367 7011 7013", "自動車": "7201 7203 7267 7269 7270", "商社": "8001 8002 8031 8053 8058",
    "銀行": "8306 8308 8309 8316 8411", "食品": "2502 2503 2802 2914", "小売業": "3382 8267 9843 9983",
    "精密機器": "4543 6146 7733 7741", "保険": "8630 8725 8750 8766", "鉄道・バス": "9020 9021 9022", "海運": "9101 9104 9107"}
SECTORS = {k: v.split() for k, v in SECTORS.items()}

RULES = {"48a 先の会社が上昇・5日": (1, 5), "48b 先の会社が上昇・20日": (1, 20),
         "48c 先の会社が下落・5日": (-1, 5), "48d 先の会社が下落・20日": (-1, 20)}
SPLIT_RULES = {"42a 1.5〜10倍・5日": (1.5, 5), "42b 1.5〜10倍・20日": (1.5, 20),
               "42c 1.5〜10倍・60日": (1.5, 60), "42d 2〜10倍・20日": (2.0, 20)}
PAIR_RULES = {"8a 差3%・5日": (0.03, 5), "8b 差3%・20日": (0.03, 20), "8c 差5%・5日": (0.05, 5), "8d 差5%・20日": (0.05, 20)}


# ---- 48 業種の連想 ----

def season(day):
    """決算の時期の名前（例：2015-04）。時期の外なら None。"""
    for m, _ in SEASONS:
        if (day.month == m and day.day >= 20) or (day.month == m + 1 and day.day <= 20):
            return f"{day.year}-{m:02d}"
    return None


def leaders(C, V, sectors=None):
    """先に動いた会社と、まだ動いていない同じ業種の会社。その日の終値までの値だけで決まる。"""
    r = C.pct_change(fill_method=None)
    ab = r.sub(r.mean(axis=1).where(r.notna().sum(axis=1) >= 30), axis=0)
    z = ab / ab.rolling(60, min_periods=40).std().shift(1)
    heavy = V / V.rolling(20, min_periods=15).mean().shift(1) >= 2
    big = (z.abs() >= 3) & heavy
    tag = pd.Series([season(d) for d in C.index], index=C.index)
    out = []
    for name, members in (sectors or SECTORS).items():
        m = [c for c in members if c in C]
        hit = big[m].any(axis=1) & tag.notna()
        for s, days in hit[hit].groupby(tag[hit]):
            t = days.index[0]
            who = [c for c in m if big.at[t, c]]
            sign = {int(np.sign(z.at[t, c])) for c in who}
            quiet = [c for c in m if abs(z.at[t, c]) < 1]        # 値の無い銘柄は、比べられないので入らない
            if len(sign) == 1 and len(quiet) >= 2:
                out.append({"day": t, "unit": s, "sector": name, "sign": sign.pop(), "who": who, "quiet": quiet})
    return out


def read_across(O, C, V, sectors=None):
    ev, rows = leaders(C, V, sectors), []
    for rule, (sign, hold) in RULES.items():
        fwd = O.shift(-1 - hold) / O.shift(-1) - 1
        every = fwd.mean(axis=1)
        for e in ev:
            if e["sign"] == sign:
                own = fwd.loc[e["day"], e["quiet"]].mean()
                rows.append({"rule": rule, "day": e["day"], "unit": e["unit"], "code": e["sector"],
                             "raw": sign * own - ROUND, "ex": sign * (own - every[e["day"]]) - ROUND})
    return pd.DataFrame(rows).dropna(subset=["ex"]) if rows else pd.DataFrame()


# ---- 42 株式分割 ----

def splits(O, C, S):
    rows, skipped = [], []
    for rule, (low, hold) in SPLIT_RULES.items():
        fwd = O.shift(-hold) / O - 1                             # 権利落ちの日の始値で買う（日付は前もって分かる）
        every = fwd.mean(axis=1)
        for c in S:
            for d in S.index[(S[c] >= low) & (S[c] < 10)]:
                before = C[c].loc[:d].iloc[:-1].dropna()
                if not len(before) or np.isnan(O.at[d, c]):
                    continue
                if abs(np.log(O.at[d, c] / before.iloc[-1])) >= 0.5 * np.log(S.at[d, c]):
                    skipped.append((c, str(d.date())))
                    continue
                unit = str(pd.Period(d, "Q-JAN") if hold == 60 else pd.Period(d, "M"))
                rows.append({"rule": rule, "day": d, "unit": unit, "code": c, "raw": fwd.at[d, c] - ROUND,
                             "ex": fwd.at[d, c] - every[d] - ROUND})
    return (pd.DataFrame(rows).dropna(subset=["ex"]) if rows else pd.DataFrame()), sorted(set(skipped))


# ---- 8 伊藤園 ----

def pair(O, C, V, every_open=None, a="25935", b="2593"):
    """a と b の差がふだんより開いたら、安い方を翌営業日の始値で買う。相手は高い方。"""
    both = O[[a, b]].notna().all(axis=1) & C[[a, b]].notna().all(axis=1)
    O, C, V = O.loc[both, [a, b]], C.loc[both, [a, b]], V.loc[both, [a, b]].fillna(0)
    ok = ((V > 0) & ((C * V).rolling(20, min_periods=15).median() >= MIN_TURNOVER)).all(axis=1)
    fill = (V > 0).all(axis=1).shift(-1, fill_value=False)       # 翌日に売買が無ければ、買えなかったものとする
    x = np.log(C[a] / C[b])
    dev = x - x.rolling(120, min_periods=90).median().shift(1)
    rows, days = [], C.index
    for rule, (th, hold) in PAIR_RULES.items():
        free = -1
        for i in np.where(((dev.abs() >= th) & ok & fill).to_numpy())[0]:
            if i < free or i + 1 + hold >= len(days):
                continue
            free = i + 1 + hold
            cheap, dear = (a, b) if dev.iloc[i] < 0 else (b, a)
            buy, sell = O.iloc[i + 1], O.iloc[i + 1 + hold]
            mine, other = sell[cheap] / buy[cheap] - 1, sell[dear] / buy[dear] - 1
            seen = sell[cheap] / C[cheap].iloc[i] - sell[dear] / C[dear].iloc[i] - ROUND
            mkt = np.nan
            if every_open is not None and days[i + 1] in every_open.index and days[i + 1 + hold] in every_open.index:
                mkt = mine - (every_open.loc[days[i + 1 + hold]] / every_open.loc[days[i + 1]] - 1).mean() - ROUND
            rows.append({"rule": rule, "day": days[i], "unit": str(pd.Period(days[i], "M")), "code": cheap, "raw": mine - ROUND,
                         "ex": mine - other - ROUND, "seen": seen, "mkt": mkt, "stale_sell": bool((V.iloc[i + 1 + hold] == 0).any())})
    return (pd.DataFrame(rows).dropna(subset=["ex"]) if rows else pd.DataFrame()), dev[ok]


# ---- まとめ ----

def unit_stats(d, col="ex"):
    if not len(d):
        return 0, np.nan, np.nan
    m = d.groupby("unit")[col].mean().dropna()
    sd = m.std(ddof=1) if len(m) >= 3 else np.nan
    return len(m), m.mean() if len(m) else np.nan, m.mean() / sd * len(m) ** 0.5 if sd > 0 else np.nan


def judge(d):
    n, mean, t = unit_stats(d)
    late = unit_stats(d[d.day >= RECENT])[1]
    if n >= 20 and mean > 0 and t >= 3 and late > 0:
        return "合格"
    return "保留" if mean > 0 and t >= 2 else "不合格"


def pct(x):
    return "–" if x != x else f"{x * 100:+.2f}%"


def num(x):
    return "–" if x != x else f"{x:.2f}"


def table(d, names, unit):
    L = [f"| 条件 | 件数 | 単位の数（{unit}） | 損益そのもの（費用込み） | 物差しとの差（費用込み） | t値 | 2012〜2019年の差（t値、単位の数） | 判定 |", "|---|---|---|---|---|---|---|---|"]
    for n in names:
        g = d[d.rule == n] if len(d) else d
        k, m, t = unit_stats(g)
        k2, m2, t2 = unit_stats(g[g.day >= RECENT]) if len(g) else (0, np.nan, np.nan)
        L.append(f"| {n} | {len(g)} | {k} | {pct(unit_stats(g, 'raw')[1])} | {pct(m)} | {num(t)} | {pct(m2)}（{num(t2)}、{k2}） | {judge(g) if len(g) else '不合格'} |")
    return L


def yearly(d, names):
    L = ["| 条件 | 年ごとの差（費用込み、件数） |", "|---|---|"]
    for n in names:
        g = d[d.rule == n]
        y = g.groupby(g.day.dt.year).ex.agg(["mean", "count"])
        L.append(f"| {n} | " + "、".join(f"{k} {pct(r['mean'])}（{int(r['count'])}）" for k, r in y.iterrows()) + " |")
    return L


def load():
    from kabu import lab, research
    from kabu.runner import load_config
    p = lab.load(load_config(), cutoff=END).dev()
    codes = p.codes("original")
    with tempfile.TemporaryDirectory() as tmp:
        # 2つを同時に取ると取得の部品がぶつかって失敗したので、1つずつ取る（1回目の実行は、結果を出す前にここで止まった）
        meta = research.fetch(["2593", "25935"], "2004-01-01", tmp, chunk=1)
        frames, _ = research.load(tmp)
    frames = {k: f[f.index <= END] for k, f in frames.items()}
    clean, issues = research.assets(frames, END)
    days = clean["2593"].index.union(clean["25935"].index)
    ito = [pd.DataFrame({c: clean[c][k] for c in ("25935", "2593")}).reindex(days) for k in ("o", "c")]
    ito.append(frames["Volume"].reindex(index=days, columns=["25935", "2593"]))
    main_ = (p.opens[codes], p.closes[codes], p.volumes[codes], p.splits[codes])
    assert max(x.index.max() for x in (*main_, *ito)) <= END, "2020年以降が混じっている"
    return main_, ito, {"fetched": p.meta.get("fetched_on"), "ito": issues["trimmed"], "trim": p.issues["trimmed"], "n": len(codes), "missing": meta["missing"]}


def main():
    (O, C, V, S), ito, info = load()
    a = read_across(O, C, V)
    b, skipped = splits(O, C, S)
    c, dev = pair(*ito, every_open=O)
    old, new = b[b.day < NEW_SPLIT_RULE], b[b.day >= NEW_SPLIT_RULE]
    L = ["# 個別の銘柄の3つのエッジ（提案019、2019年まで）", "",
         f"Claude、{pd.Timestamp.now(tz='Asia/Tokyo').date()}。株価は Yahoo Finance（{info['fetched']} 取得）、{O.index[0].date()}〜{O.index[-1].date()}、もとからの {info['n']} 銘柄と伊藤園の2つ。"
         "過去の動きであり、将来を保証しない。売買はしていない。",
         "費用は往復0.40%をすべて引いてある。平均と t値は、単位ごとの平均から。決まりは `research/proposals/019-names.md`。**2020年以降は読み込んだ直後に捨てた。**", "",
         "## 48 業種の連想（決算そのものは試していない。決算の時期の大きな値動きを、代わりの印にした）", ""]
    L += table(a, RULES, "決算の時期") + ["", "c・d は、下がると正になるように符号を反転した（空売り側。貸株料は入れていない）。", ""]
    ev = leaders(C, V)
    who = pd.Series([e["sector"] for e in ev]).value_counts()
    L += [f"先に動いた会社があった回数：{len(ev)}（上昇 {sum(e['sign'] > 0 for e in ev)}、下落 {sum(e['sign'] < 0 for e in ev)}）。買う会社は1回あたり平均 {np.mean([len(e['quiet']) for e in ev]):.1f} 社。",
          "業種ごとの回数：" + "、".join(f"{k} {v}" for k, v in who.items()), ""] + yearly(a, RULES)
    L += ["", "## 42 株式分割（2006-01-04 以降）", ""] + table(new, SPLIT_RULES, "月。60日は3か月")
    L += ["", f"記録の誤りの疑いで見送ったもの：{'、'.join(f'{x} {y}' for x, y in skipped) or 'なし'}", "",
          "参考（判定に使わない）：2005年以前（増えた株がすぐには売れなかった制度）", ""]
    L += [x.rsplit("|", 2)[0].rsplit("|", 1)[0] + "|" if i != 1 else "|---|---|---|---|---|---|" for i, x in enumerate(table(old, SPLIT_RULES, "月。60日は3か月"))]
    L += [""] + yearly(new, SPLIT_RULES)
    L += ["", "## 8 伊藤園の普通株と優先株", ""] + table(c, PAIR_RULES, "月")
    L += ["", f"使えた日（両方の売買代金の条件を満たし、差が計算できた日）：{int(dev.notna().sum())}日、{dev.dropna().index[0].date()}〜{dev.dropna().index[-1].date()}", "",
          "| 条件 | 参考：全銘柄の平均との差（t値） | 参考：合図の日の終値で買えたと仮定（t値） | 優先株を買った回数 | 売る日に出来高0 |", "|---|---|---|---|---|"]
    for n in PAIR_RULES:
        g = c[c.rule == n]
        L.append(f"| {n} | {pct(unit_stats(g, 'mkt')[1])}（{num(unit_stats(g, 'mkt')[2])}） | {pct(unit_stats(g, 'seen')[1])}（{num(unit_stats(g, 'seen')[2])}） | {(g.code == '25935').sum()} / {len(g)} | {int(g.stale_sell.sum())} |")
    L += [""] + yearly(c, PAIR_RULES)
    L += ["", "## 限界", "",
          "- 対象は、いまの大型株。分割のあとに落ちて消えた会社が入っておらず、42 は良く出やすい。",
          "- 48 の業種はいまの分類で、多少あと知恵が入る。決算の発表日は使っていない。",
          f"- 8 は1組だけ。切れ目より前を使わなかったもの：{info['ito'] or 'なし'}。"]
    out = Path("research/verification") / f"{pd.Timestamp.now(tz='Asia/Tokyo').date()}-names-edges-dev.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main() if sys.argv[1:] == ["dev"] else sys.exit("引数は dev だけ")
