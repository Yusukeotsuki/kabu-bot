"""研究：決算の数字で付けた点数は、その後の値動きと関係があるか。

`python -m kabu screen` で、決算の数字（J-Quants）と株価（Yahoo Finance）を取得して検証し、
`reports/research_screen.md` を作る。口座にも日々の模擬売買にも触れない。点数の決まりは `kabu/fundamentals.py`。

- 月の最初の営業日の終値で点数を付け、翌営業日の始値で入れ替える（先読みなし）。
- レポートには、まとめた成績だけを書く。J-Quants のデータそのものや、銘柄ごとの数字は書かない。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, fundamentals
from .metrics import compute_metrics
from .research import _ticker
from .runner import new_sim, run_dates
from .strategies import Strategy

MIN_NAMES = 30                         # 点数の付いた銘柄がこれより少ない月は、比べない


# ---- 株価（分割だけを調整した終値と、分割の記録）----

def fetch_prices(codes: list[str], start: str, cache_dir: str | Path, chunk: int = 40) -> None:
    import yfinance as yf

    closes, splits = [], {}
    for i in range(0, len(codes), chunk):
        tickers = [_ticker(c) for c in codes[i:i + chunk]]
        df = yf.download(tickers, start=start, auto_adjust=False, actions=True, progress=False,
                         group_by="column", threads=True)
        if df is None or df.empty:
            continue
        if not isinstance(df.columns, pd.MultiIndex):
            df.columns = pd.MultiIndex.from_product([df.columns, tickers[:1]])
        part = df["Close"].copy()
        part.columns = [str(t).removesuffix(".T") for t in part.columns]
        closes.append(part)
        if "Stock Splits" in df.columns.get_level_values(0):
            sp = data._clean(df["Stock Splits"].copy())
            sp.columns = [str(t).removesuffix(".T") for t in sp.columns]
            for code in sp.columns:
                s = sp[code].dropna()
                s = s[s > 0]
                if len(s):
                    splits[code] = {d.strftime("%Y-%m-%d"): float(v) for d, v in s.items()}
    if not closes:
        raise RuntimeError("株価を1件も取得できませんでした。")
    d = Path(cache_dir)
    d.mkdir(parents=True, exist_ok=True)
    data._clean(pd.concat(closes, axis=1)).to_csv(d / "close_split_adjusted.csv")
    (d / "splits.json").write_text(json.dumps(splits), encoding="utf-8")


def load_prices(cache_dir: str | Path):
    d = Path(cache_dir)
    prices = pd.read_csv(d / "close_split_adjusted.csv", index_col=0, parse_dates=True)
    prices.columns = prices.columns.astype(str)
    raw = json.loads((d / "splits.json").read_text(encoding="utf-8"))
    splits = {c: pd.Series({pd.Timestamp(k): v for k, v in m.items()}).sort_index() for c, m in raw.items()}
    return prices.where(prices > 0), splits


# ---- 点数と、その後の値動き ----

def month_starts(index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    s = pd.Series(index, index=index)
    return list(s.groupby([index.year, index.month]).first())


def _spearman(a: pd.Series, b: pd.Series) -> float | None:
    both = pd.concat([a, b], axis=1).dropna()
    if len(both) < 10:
        return None
    r = both.rank()
    if r.iloc[:, 0].std() == 0 or r.iloc[:, 1].std() == 0:    # 全銘柄が同じ値なら、相関は出せない
        return None
    return float(np.corrcoef(r.iloc[:, 0], r.iloc[:, 1])[0, 1])


def study(fund: pd.DataFrame, opens: pd.DataFrame, closes: pd.DataFrame, prices: pd.DataFrame, splits: dict,
          universe: list[str], cost: float, since: str | None = None) -> dict:
    """月ごとに点数で5つに分け、次の月の入れ替えまでの騰落率を比べる。"""
    days = closes.index
    starts = [d for d in month_starts(days) if since is None or d >= pd.Timestamp(since)]
    pos = {d: i for i, d in enumerate(days)}
    months, prev_top = [], None
    for a, b in zip(starts[:-1], starts[1:]):
        ia, ib = pos[a] + 1, pos[b] + 1                       # 点数を付けた翌営業日の始値で入り、次の入れ替えの始値で出る
        if ib >= len(days):
            break
        cs = fundamentals.cross_section(fund, a, closes, prices, splits, universe)
        if cs.empty:
            continue
        fwd = (opens.iloc[ib] / opens.iloc[ia] - 1).replace([np.inf, -np.inf], np.nan)
        cs = cs.assign(fwd=fwd.reindex(cs.index))
        scored = cs.dropna(subset=["score", "fwd"]).sort_values("score", ascending=False)
        if len(scored) < MIN_NAMES:
            continue
        k = max(len(scored) // 5, 1)
        top, bottom = scored.index[:k], scored.index[-k:]
        turnover = 1.0 if prev_top is None else 1 - len(set(top) & prev_top) / k
        prev_top = set(top)
        row = {"date": a.strftime("%Y-%m-%d"), "n": int(len(scored)),
               "top": float(scored.loc[top, "fwd"].mean()), "bottom": float(scored.loc[bottom, "fwd"].mean()),
               "all": float(scored["fwd"].mean()), "turnover": float(turnover),
               "ic": _spearman(scored["score"], scored["fwd"]), "groups_ic": {}, "coverage": {}}
        row["top_net"] = row["top"] - 2 * cost * turnover
        for g in fundamentals.GROUPS:
            row["groups_ic"][g] = _spearman(cs[g], cs["fwd"]) if g in cs else None
            row["coverage"][g] = int(cs[g].notna().sum()) if g in cs else 0
        months.append(row)
    return {"months": months, "summary": summarize(months)}


def _cum(xs) -> float:
    return float(np.prod([1 + x for x in xs]) - 1)


def _mean_t(xs) -> tuple:
    xs = [x for x in xs if x is not None]
    if len(xs) < 3:
        return (float(np.mean(xs)) if xs else None, None, len(xs))
    sd = float(np.std(xs, ddof=1))
    return float(np.mean(xs)), (float(np.mean(xs)) / sd * np.sqrt(len(xs)) if sd > 0 else None), len(xs)


def summarize(months: list) -> dict:
    if not months:
        return {"n_months": 0}
    spread = [m["top"] - m["bottom"] for m in months]
    out = {"n_months": len(months), "start": months[0]["date"], "end": months[-1]["date"],
           "names_avg": float(np.mean([m["n"] for m in months])),
           "cum": {k: _cum([m[k] for m in months]) for k in ("top", "top_net", "all", "bottom")},
           "top_beats_all": sum(1 for m in months if m["top"] > m["all"]),
           "top_net_beats_all": sum(1 for m in months if m["top_net"] > m["all"]),
           "turnover_avg": float(np.mean([m["turnover"] for m in months])),
           "spread": dict(zip(("mean", "t", "n"), _mean_t(spread))),
           "ic": dict(zip(("mean", "t", "n"), _mean_t([m["ic"] for m in months]))), "groups": {}}
    for g in fundamentals.GROUPS:
        out["groups"][g] = {**dict(zip(("mean", "t", "n"), _mean_t([m["groups_ic"].get(g) for m in months]))),
                            "coverage_avg": float(np.mean([m["coverage"].get(g, 0) for m in months]))}
    return out


# ---- 元手・銘柄数・100株単位の制約を入れた模擬（既存のシミュレーターを使う）----

class ScreenStrategy(Strategy):
    """点数の高い順に並べる。研究用で、日々の模擬売買（config.toml の [strategies]）には入れていない。"""
    name = "screen"
    label = "決算の数字でふるいにかける"

    def __init__(self, fund, closes, prices, splits, universe, **params):
        super().__init__(**params)
        self.fund, self.closes, self.prices, self.splits, self.universe = fund, closes, prices, splits, universe

    def rank(self, closes, benchmark):
        asof = closes.index[-1]
        cs = fundamentals.cross_section(self.fund, asof, self.closes[self.closes.index <= asof], self.prices,
                                        self.splits, self.universe)
        if cs.empty or cs["score"].notna().sum() < MIN_NAMES:
            return []
        return cs["score"].dropna().sort_values(ascending=False).index.tolist()


def simulate(cfg: dict, fund, opens, closes, prices, splits, universe: list[str], start: str, end: str) -> dict:
    bench = cfg["data"]["benchmark"]
    days = closes.index[(closes.index >= pd.Timestamp(start)) & (closes.index <= pd.Timestamp(end))]
    sim = new_sim(cfg)
    run_dates(sim, ScreenStrategy(fund, closes, prices, splits, universe), opens, closes, universe, bench, days)
    s = sim.state
    initial = cfg["account"]["initial_cash"]
    b = closes[bench].ffill().loc[days]
    hold = [[d.strftime("%Y-%m-%d"), float(initial * v / b.iloc[0]), 0.0] for d, v in b.items()]
    return {"start": days[0].strftime("%Y-%m-%d"), "end": days[-1].strftime("%Y-%m-%d"),
            "initial_cash": initial, "max_positions": cfg["risk"]["max_positions"],
            "screen": compute_metrics(s["history"], s["trades"], s["costs_paid"], initial),
            "halted_on": s["halted_on"], "benchmark": compute_metrics(hold, [], 0.0, initial)}


def diagnose(fund: pd.DataFrame, universe: list[str]) -> dict:
    """取得できた決算の数字の状態。件数だけで、中身は出さない。"""
    if fund.empty:
        return {"rows": 0}
    u = fund[fund["code"].isin(universe)]
    return {"rows": int(len(u)), "codes": int(u["code"].nunique()), "universe": len(universe),
            "first_disclosure": str(u["disc"].min().date()), "last_disclosure": str(u["disc"].max().date()),
            "kinds": {k: int(v) for k, v in u["kind"].value_counts().items()},
            "period_types": {str(k): int(v) for k, v in u[u["kind"] == "fs"]["CurPerType"].value_counts().items()},
            "filled": {c: int(u[c].notna().sum()) for c in ("Sales", "OP", "EPS", "BPS", "EqAR", "f_op", "f_eps")}}


def run(cfg: dict, fund: pd.DataFrame, frames: dict, prices: pd.DataFrame, splits: dict, universe: list[str],
        cutoff: pd.Timestamp | None = None, meta: dict | None = None) -> dict:
    cost = (cfg["costs"]["commission_bps"] + cfg["costs"]["slippage_bps"]) / 10_000
    bench = cfg["data"]["benchmark"]
    diag = diagnose(fund, universe)
    res = {"data": {**(meta or {}), **diag}, "cost_bps_one_way": cost * 10_000}
    if not diag["rows"]:
        return res
    # 決算の数字がある期間の少し前（勢いの計算に約1年ぶん必要）からの株価だけを使う
    first = pd.Timestamp(diag["first_disclosure"])
    since = first - pd.Timedelta(days=500)
    opens, closes = (frames[f].where(frames[f] > 0) for f in ("Open", "Close"))
    keep = (closes.index >= since) & ((closes.index <= cutoff) if cutoff is not None else True)
    opens, closes, issues = data.quality_filter(opens[keep], closes[keep],
                                                max_ratio=cfg["data"].get("max_daily_ratio", 1.6))
    universe = [c for c in universe if c in closes.columns and c not in issues["excluded"] and c != bench]
    res["data"]["price_excluded"] = len(issues["excluded"])
    res["study"] = study(fund, opens, closes, prices, splits, universe, cost, since=str(first.date()))
    # 結果を見たあとに足した集計：決算の数字がそろっている月（最後の開示日まで）だけ。
    # それより後の月は、当時は出ていた新しい決算が手元になく、古い決算で点数を付けている。
    last_disc = diag["last_disclosure"]
    res["study"]["complete_until"] = last_disc
    res["study"]["summary_complete"] = summarize([m for m in res["study"]["months"] if m["date"] <= last_disc])
    s = res["study"]["summary"]
    if s["n_months"] and bench in closes.columns and bench not in issues["excluded"]:
        later = [d for d in month_starts(closes.index) if d > pd.Timestamp(s["end"])]   # 最後の月を持ち終える日まで
        last = later[0] if later else closes.index[-1]
        res["sim"] = simulate(cfg, fund, opens, closes, prices, splits, universe, s["start"],
                              last.strftime("%Y-%m-%d"))
    return res


# ---- レポート ----

def _pct(x, digits=1):
    return "–" if x is None else f"{x * 100:+.{digits}f}%"


def _num(x, digits=2):
    return "–" if x is None else f"{x:.{digits}f}"


def to_markdown(res: dict) -> str:
    d = res["data"]
    L = ["# 決算の数字で付けた点数は、その後の値動きと関係があるか", "",
         "**過去の成績であり、将来を保証しない。** 点数の決まりは、この結果を見る前に決めた（`kabu/fundamentals.py`）。", "",
         "## 点数の付け方", "",
         "月の最初の営業日の終値の時点で、その日より前に開示された決算だけを使って、5つの観点で点数を付ける。"
         "観点ごとに、対象の銘柄の中での順位に直して平均する。", "",
         "- **成長**：売上高と営業利益の、前年の同じ期間に対する伸び",
         "- **会社予想**：営業利益の会社予想に対する進み具合、会社予想の修正の大きさ",
         "- **割安**：予想1株利益 ÷ 株価、1株純資産 ÷ 株価",
         "- **健全**：自己資本比率",
         "- **勢い**：60・125・250営業日の騰落率の平均", "",
         f"入れ替えは翌営業日の始値。コストは片道 {res['cost_bps_one_way'] / 100:.2f}%。", "",
         "## データ", ""]
    if not d.get("rows"):
        L += ["決算の数字を取得できていない。J-Quants のAPIキーと、プランの期間を確認する。"]
        return "\n".join(L) + "\n"
    L += [f"- 決算の数字：J-Quants（JPX公式）。対象 {d['universe']} 銘柄のうち {d['codes']} 銘柄、{d['rows']:,} 件、"
          f"開示日 {d['first_disclosure']} 〜 {d['last_disclosure']}。",
          "- 株価：Yahoo Finance。",
          "- J-Quants のデータそのものと、銘柄ごとの数字は、このレポートにも Git にも入れていない。", ""]
    s = res.get("study", {}).get("summary", {"n_months": 0})
    if not s["n_months"]:
        L += ["点数を付けられた月がない（点数の付いた銘柄が少なすぎる）。"]
        return "\n".join(L) + "\n"
    c = s["cum"]
    L += [f"## 結果（{s['start']} 〜 {s['end']} に点数を付けた {s['n_months']} か月、1か月あたり平均 {s['names_avg']:.0f} 銘柄）", "",
          "点数の高い順に5つに分け、次の月の入れ替えまで同額ずつ持った場合。", "",
          "| | 期間の損益 |", "|---|---|",
          f"| 点数が上位5分の1 | {_pct(c['top'])} |",
          f"| 同上（入れ替えのコスト込み） | {_pct(c['top_net'])} |",
          f"| 点数の付いた全銘柄 | {_pct(c['all'])} |",
          f"| 点数が下位5分の1 | {_pct(c['bottom'])} |", "",
          f"- 上位が全銘柄を上回った月：{s['top_beats_all']} / {s['n_months']}（コスト込みでは {s['top_net_beats_all']} / {s['n_months']}）。",
          f"- 上位と下位の差は、1か月あたり平均 {_pct(s['spread']['mean'], 2)}（t値 {_num(s['spread']['t'])}）。",
          f"- 点数と翌月の騰落率の順位の相関は、平均 {_num(s['ic']['mean'], 3)}（t値 {_num(s['ic']['t'])}）。",
          f"- 上位の銘柄の入れ替わりは、1か月あたり平均 {s['turnover_avg'] * 100:.0f}%。", "",
          "t値は、平均が偶然のぶれに対してどれだけ大きいかの目安。2を超えないうちは、偶然でも起こりうる。", "",
          "### 観点ごと", "",
          "| 観点 | 翌月の騰落率との順位の相関（平均） | t値 | 月数 | 点数を出せた銘柄数（平均） |", "|---|---|---|---|---|"]
    for g, v in s["groups"].items():
        L.append(f"| {g} | {_num(v['mean'], 3)} | {_num(v['t'])} | {v['n']} | {v['coverage_avg']:.0f} |")
    L.append("")
    sc = res["study"].get("summary_complete") or {"n_months": 0}
    if 0 < sc["n_months"] < s["n_months"]:
        k = sc["cum"]
        L += [f"### 決算の数字がそろっている月だけ（{sc['start']} 〜 {sc['end']} の {sc['n_months']} か月）", "",
              f"**結果を見たあとに足した集計。** 取得できた決算は {res['study']['complete_until']} の開示まで。それより後の "
              f"{s['n_months'] - sc['n_months']} か月は、当時は出ていた新しい決算が手元になく、古い決算で点数を付けている。"
              "その月を除いた場合：", "",
              f"- 上位5分の1 {_pct(k['top'])}（コスト込み {_pct(k['top_net'])}）、全銘柄 {_pct(k['all'])}、下位5分の1 {_pct(k['bottom'])}。",
              f"- 上位が全銘柄を上回った月：{sc['top_beats_all']} / {sc['n_months']}。",
              f"- 上位と下位の差は平均 {_pct(sc['spread']['mean'], 2)}（t値 {_num(sc['spread']['t'])}）、"
              f"順位の相関は平均 {_num(sc['ic']['mean'], 3)}（t値 {_num(sc['ic']['t'])}）。", ""]
    sim = res.get("sim")
    if sim:
        a, b = sim["screen"], sim["benchmark"]
        man = f"{sim.get('initial_cash', 0) / 10_000:.0f}万円"
        L += [f"## 元手{man}・{sim.get('max_positions', 5)}銘柄・100株単位での模擬（{sim['start']} 〜 {sim['end']}）", "",
              f"点数の高い順に、買える銘柄を{sim.get('max_positions', 5)}つまで持つ。月に1回入れ替える。", "",
              "| | 損益 | 最大下落 | 売買回数 |", "|---|---|---|---|",
              f"| 決算の数字でふるいにかける | {_pct(a['total_return'])} | -{a['max_drawdown'] * 100:.1f}% | {a['n_trades']} |",
              f"| 基準（指数を買って持つだけ） | {_pct(b['total_return'])} | -{b['max_drawdown'] * 100:.1f}% | 0 |", ""]
        if sim["halted_on"]:
            L += [f"損失の上限に達して {sim['halted_on']} に停止した。", ""]
    L += ["## 読み方と限界", "",
          f"- 月数が {s['n_months']} か月しかない。この長さでは、良くても悪くても偶然の範囲を出ない。仕組みが動くことの確認として読む。",
          "- 無料プランは過去2年ぶん・12週間遅れ。最後の約3か月は、当時は出ていた新しい決算を使えていない。前年比の観点は、後半の約1年ぶんしか出ない。",
          "- 観点を5つ並べて見ているので、どれか1つのt値が2前後になることは、偶然でも起こりやすい。",
          "- 対象は現在の大型株だけ（外れた銘柄や上場廃止の銘柄が入っていない）。",
          "- 銀行や保険は売上高・営業利益の形が違うため、成長と会社予想の観点が出にくい。自己資本比率でも不利になる。",
          "- 開示のあとに株式分割があった場合、1株あたりの数字を Yahoo Finance の分割の記録でそろえている。記録に誤りがあると割安の観点がずれる。",
          "- 税金は入っていない。"]
    return "\n".join(L) + "\n"


def write(res: dict, out_dir: str | Path = "reports") -> Path:
    d = Path(out_dir)
    d.mkdir(exist_ok=True)
    (d / "research_screen.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str),
                                            encoding="utf-8")
    path = d / "research_screen.md"
    path.write_text(to_markdown(res), encoding="utf-8")
    return path
