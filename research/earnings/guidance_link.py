"""提案009：会社予想からの上振れの見込みは、その後の株価と結びつくか。棄却のための確認。

`python -m kabu screen` が、決算の数字の点数の検証のあとに呼ぶ（J-Quants の鍵が要るため）。
まとめた数字だけを返す。銘柄ごとの数字は、表示も保存もしない。口座にも日々の判断にも触れない。
"""
import numpy as np
import pandas as pd

HOLD, SHORT, MIN_GROUP = 60, 20, 8
SIGNALS = {"progress": "進み具合（主）", "pace": "前年と同じ進み方（参考、2026年だけ）", "oracle": "神様の予測（わざと先読み。使えない）"}


def table(fund: pd.DataFrame, universe) -> pd.DataFrame:
    """1行＝1社・1シーズン。第3四半期の最初の開示だけ。"""
    f = fund[fund["code"].isin(universe) & (fund["kind"] == "fs") & (fund["CurFYEn"].dt.month == 3)]
    q3 = f[(f["CurPerType"] == "3Q") & f["disc"].dt.month.isin([1, 2, 3])]
    q3 = q3.sort_values(["disc", "DiscTime"]).drop_duplicates(["code", "CurFYEn"], keep="first")
    fy = f[f["CurPerType"] == "FY"].sort_values(["disc", "DiscTime"]).drop_duplicates(["code", "CurFYEn"], keep="first")
    done = {(r.code, r.CurFYEn): (r.OP, r.disc) for r in fy.itertuples()}
    past = {(r.code, r.CurFYEn): r.OP for r in q3.itertuples()}
    out = []
    for r in q3.itertuples():
        if not (r.OP > 0 and r.FOP > 0):
            continue
        prev = r.CurFYEn - pd.DateOffset(years=1)
        prev = prev + pd.offsets.MonthEnd(0)
        a, day = done.get((r.code, r.CurFYEn), (np.nan, pd.NaT))
        p_fy, p_9m = done.get((r.code, prev), (np.nan,))[0], past.get((r.code, prev), np.nan)
        out.append(dict(code=r.code, season=r.disc.year, op=r.OP, company=r.FOP, actual=a, disc=r.disc, fy_disc=day, progress=r.OP / r.FOP,
                        pace=r.OP * p_fy / p_9m / r.FOP - 1 if p_fy > 0 and p_9m > 0 else np.nan,
                        oracle=a / r.FOP - 1))
    return pd.DataFrame(out)


def excess(rows: pd.DataFrame, opens: pd.DataFrame, universe, hold=None) -> pd.Series:
    """開示日の翌営業日の始値で買い、hold 営業日後（None なら本決算の開示の翌営業日）の始値で売る。同じ期間の全銘柄の平均との差。"""
    days, px = opens.index, opens[[c for c in universe if c in opens.columns]]
    out = {}
    for i, r in rows.iterrows():
        a = days.searchsorted(r["disc"], side="right")
        b = a + hold if hold is not None else (days.searchsorted(r["fy_disc"], side="right") if pd.notna(r["fy_disc"]) else len(days))
        if r["code"] not in px.columns or b >= len(days) or b <= a:
            continue
        ret = (px.iloc[b] / px.iloc[a] - 1).replace([np.inf, -np.inf], np.nan)
        if pd.notna(ret.get(r["code"])):
            out[i] = float(ret[r["code"]] - ret.mean())
    return pd.Series(out, dtype=float)


def compare(rows: pd.DataFrame, ex: pd.Series, key: str, cost: float) -> dict | None:
    """見込みの順に3つに分ける。t値は、開示日ごとの（上位の合計 − 下位の合計）の寄与から、日を単位に計算する。"""
    d = rows.assign(ex=ex).dropna(subset=[key, "ex"]).sort_values(key, ascending=False, kind="stable")
    k = len(d) // 3
    if k < MIN_GROUP:
        return None
    top, low = d.iloc[:k], d.iloc[-k:]
    spread = top["ex"].mean() - low["ex"].mean()
    e = pd.concat([(top["ex"] - top["ex"].mean()) / k, -(low["ex"] - low["ex"].mean()) / k])
    by = e.groupby(d.loc[e.index, "disc"]).sum()
    g = len(by)
    se = float(np.sqrt((by ** 2).sum() * g / (g - 1))) if g > 1 else 0.0
    return dict(n=len(d), k=k, days=g, spread=float(spread), t=float(spread / se) if se > 0 else None, top_net=float(top["ex"].mean() - 2 * cost),
                top=float(top["ex"].mean()), low=float(low["ex"].mean()), rank=float(d[key].rank().corr(d["ex"].rank())))


def run(fund, opens, universe, cost) -> dict:
    rows = table(fund, universe)
    res = dict(cost=cost, seasons={})
    if rows.empty:
        return res
    for season, g in rows.groupby("season"):
        s = dict(n=len(g), first=str(g["disc"].min().date()), last=str(g["disc"].max().date()), days=int(g["disc"].nunique()),
                 with_actual=int(g["oracle"].notna().sum()), beat=float((g["oracle"].dropna() > 0).mean()) if g["oracle"].notna().any() else None, out={})
        for label, hold in ((f"{HOLD}営業日", HOLD), (f"{SHORT}営業日", SHORT), ("本決算の翌日まで", None)):
            ex = excess(g, opens, universe, hold)
            s["out"][label] = {k: compare(g, ex, k, cost) for k in SIGNALS}
        res["seasons"][int(season)] = s
    return res


def verdict(res: dict) -> list[str]:
    main = [s["out"][f"{HOLD}営業日"] for s in res["seasons"].values()]
    got = {k: [m[k]["spread"] for m in main if m[k]] for k in ("progress", "oracle")}
    if any(len(v) < 2 for v in got.values()):
        return ["2シーズンがそろわないので、判定しない。"]
    a, b = (all(x <= 0 for x in got[k]) for k in ("progress", "oracle"))
    lines = [f"A（進み具合が2シーズンとも0以下）：{'当てはまる → op-v2 の株価の採点は参考に下げる' if a else '当てはまらない'}",
             f"B（神様の予測が2シーズンとも0以下）：{'当てはまる → 予測を売買に使う案を捨てる' if b else '当てはまらない'}"]
    if all(x > 0 for x in got["oracle"]) and not all(x > 0 for x in got["progress"]):
        lines.append("神様の予測は2シーズンともプラス、進み具合はそうでない：当てる価値はありうるが、機械的な式では取れない（証拠ではない）")
    return lines


def to_markdown(res: dict) -> str:
    p = lambda x: "–" if x is None else f"{x * 100:+.2f}%"
    n = lambda x: "–" if x is None else f"{x:.2f}"
    L = ["# 提案009：会社予想からの上振れの見込みと、その後の株価", "",
         "**過去の動きで、将来を保証しない。棄却のための確認で、良い結果でも証拠にしない。** 決まりは `research/proposals/009-guidance-link.md`。銘柄ごとの数字は出していない。", "",
         f"コストは片道 {res['cost'] * 100:.2f}%。騰落率は、同じ期間の対象全銘柄の平均との差。", ""]
    for season, s in res["seasons"].items():
        beat = "–" if s["beat"] is None else f"{s['beat'] * 100:.0f}%"
        L += [f"## {season}年のシーズン", "", f"{s['n']}社、開示 {s['first']}〜{s['last']}（{s['days']}日）。通期の実績が分かる {s['with_actual']}社のうち、会社予想を上回ったのは {beat}。", "",
              "| 持つ期間 | 見込み | 社数（1グループ） | 上位 − 下位 | t値（日を単位） | 上位（コスト込み） | 下位 | 順位の相関 |", "|---|---|---|---|---|---|---|---|"]
        for label, m in s["out"].items():
            for k, name in SIGNALS.items():
                r = m[k]
                L.append(f"| {label} | {name} | " + ("データが足りない | | | | | |" if r is None else
                         f"{r['n']}（{r['k']}） | {p(r['spread'])} | {n(r['t'])} | {p(r['top_net'])} | {p(r['low'])} | {r['rank']:+.2f} |"))
        L.append("")
    return "\n".join(L + ["## 判定（前もって決めた条件）", ""] + [f"- {x}" for x in verdict(res)]) + "\n"


# ---- op-v2 の物差しの準備（2026-12-23、Claude）。係数の決め方は、数字を見る前に records/op-v2/README.md に書いた ----

def calibrate(rows: pd.DataFrame) -> dict:
    """「一律の補正」の係数と、読まなくても作れる予測の強さ。まとめた数字だけを返す。

    係数 = 2シーズンを合わせた（通期の実績 ÷ 第3四半期のときの会社予想）の中央値を、小数第3位に丸めたもの。
    強さは、1つ目のシーズンの係数を2つ目に当てて測る（同じ年で決めて同じ年で測らない）。
    """
    d = rows.dropna(subset=["actual"])
    d = d[d["actual"] > 0].assign(ratio=lambda x: x["actual"] / x["company"])
    seasons = sorted(int(x) for x in d["season"].unique())
    out = dict(n=len(d), factor=round(float(d["ratio"].median()), 3) if len(d) else None, seasons={}, test=None)
    for s in seasons:
        g = d[d["season"] == s]
        moved = g[g["actual"] != g["company"]]
        out["seasons"][s] = dict(n=len(g), median=float(g["ratio"].median()), q25=float(g["ratio"].quantile(.25)), q75=float(g["ratio"].quantile(.75)),
                                 up=int((moved["actual"] > moved["company"]).sum()), moved=len(moved))
    if len(seasons) == 2:
        f = out["seasons"][seasons[0]]["median"]
        g = d[d["season"] == seasons[1]]
        ape = {"会社予想": (g["company"] / g["actual"] - 1).abs(), "一律の補正": (g["company"] * f / g["actual"] - 1).abs(),
               "進み具合（前年と同じ割合）": ((1 + g["pace"]) * g["company"] / g["actual"] - 1).abs()}
        out["test"] = dict(season=seasons[1], factor=f, methods={
            k: dict(n=int(v.notna().sum()), median=float(v.median()), wins=int((v < ape["会社予想"]).sum()), ties=int((v == ape["会社予想"]).sum()))
            for k, v in ape.items() if v.notna().any()})
    return out


def calibration_text(c: dict) -> str:
    L = ["# op-v2 の物差しの準備（まとめた数字だけ）", "", f"一律の補正の係数（{c['n']}件の中央値）：**{c['factor']}**", "",
         "| シーズン | 社数 | 実績 ÷ 会社予想の中央値 | 25〜75% | 会社予想を上回った |", "|---|---|---|---|---|"]
    L += [f"| {s} | {x['n']} | {x['median']:.3f} | {x['q25']:.3f}〜{x['q75']:.3f} | {x['up']} / {x['moved']} |" for s, x in c["seasons"].items()]
    if c["test"]:
        t = c["test"]
        L += ["", f"{t['season']}年のシーズンで測る（係数は前のシーズンの {t['factor']:.3f}）：", "",
              "| 予測 | 社数 | 誤差の割合の中央値 | 会社予想より近い |", "|---|---|---|---|"]
        L += [f"| {k} | {m['n']} | {m['median'] * 100:.2f}% | {m['wins']} 勝 {m['ties']} 分 |" for k, m in t["methods"].items()]
    return "\n".join(L) + "\n"
