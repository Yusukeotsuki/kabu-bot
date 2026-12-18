"""研究：論文にもとづく銘柄選びの候補を、過去の株価と配当で確かめる。

`python -m kabu factors` で株価と配当を取得して検証し、`reports/research_factors.md` を作る。
口座にも日々の模擬売買にも触れない。

候補・決まり・合格の条件は、検証の前に `research/proposals/001-論文にもとづく銘柄選びの候補.md` に書いて固定した。
このファイルは、それをそのままコードにしたもの。結果を見て、ここの数字を変えない。

- 月の最初の営業日の終値で順位を付け、次の営業日の始値で入れ替える（先読みなし）。
- 上位5分の1を同額で持つ。物差しは、その月に順位の付いた全銘柄を同額で持った場合。
- **2020年以降は取り分けた年。** 合格かどうかは2019年までで決め、取り分けた年は全部の候補を1回だけ動かす。
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, research, trigger_study
from .metrics import compute_metrics
from .research import _ticker
from .runner import _equal_weight_series, new_sim, run_dates
from .strategies import Strategy

HOLDOUT_FROM = "2020-01-01"
MIN_NAMES = 30
TOP = 5                                # 上位5分の1
PASS_T = 2.0
SINGLES = {"A": "配当利回り", "B": "低ボラティリティ", "C": "短期リバーサル", "D": "モメンタム（12-1）",
           "E": "残差モメンタム", "F": "長期リバーサル", "G": "52週高値への近さ"}
COMBOS = {"H": ("A", "B"), "I": ("A", "D")}
LABELS = {**SINGLES, "H": "配当利回り＋低ボラティリティ", "I": "配当利回り＋モメンタム"}


# ---- 配当の取得（分割だけを調整した終値と、配当の記録）----

def fetch_dividends(codes: list[str], start: str, cache_dir: str | Path, chunk: int = 40) -> None:
    import yfinance as yf

    closes, divs, splits = [], [], []
    for i in range(0, len(codes), chunk):
        tickers = [_ticker(c) for c in codes[i:i + chunk]]
        df = yf.download(tickers, start=start, auto_adjust=False, actions=True, progress=False,
                         group_by="column", threads=True)
        if df is None or df.empty:
            continue
        if not isinstance(df.columns, pd.MultiIndex):
            df.columns = pd.MultiIndex.from_product([df.columns, tickers[:1]])
        for name, bucket in (("Close", closes), ("Dividends", divs), ("Stock Splits", splits)):
            if name in df.columns.get_level_values(0):
                part = df[name].copy()
                part.columns = [str(t).removesuffix(".T") for t in part.columns]
                bucket.append(part)
    if not closes or not divs or not splits:
        raise RuntimeError("株価・配当・分割の記録のどれかを取得できませんでした。")
    d = Path(cache_dir)
    d.mkdir(parents=True, exist_ok=True)
    data._clean(pd.concat(closes, axis=1)).to_csv(d / "close_split_adjusted.csv")
    data._clean(pd.concat(divs, axis=1)).to_csv(d / "dividends.csv")
    data._clean(pd.concat(splits, axis=1)).to_csv(d / "splits.csv")


def load_dividends(cache_dir: str | Path):
    d = Path(cache_dir)
    out = []
    for name in ("close_split_adjusted.csv", "dividends.csv", "splits.csv"):
        df = pd.read_csv(d / name, index_col=0, parse_dates=True)
        df.columns = df.columns.astype(str)
        out.append(df)
    return out[0].where(out[0] > 0), out[1], out[2]


# ---- 指標（どれも、その日までの値だけで決まる。大きいほど上位）----

def month_starts(index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    s = pd.Series(index, index=index)
    return list(s.groupby([index.year, index.month]).first())


SPLIT_NEAR = 5        # 分割の前後、この営業日数のうちに権利落ちした配当は、金額が当てにならない


def unreliable(dividends: pd.DataFrame, splits: pd.DataFrame | None) -> pd.DataFrame:
    """直近365日に、分割の日のすぐ近くで権利落ちした配当がある銘柄・日付。

    Yahoo Finance の配当の記録は、分割と同じ日に権利落ちした配当で、分割の調整が抜けたり二重に掛かったりしている例があった
    （例：5401 の 2025-09-29。分割前の60円のまま載っていて、利回りが5倍に見える）。正しい金額を推測して直すことはせず、
    その配当が直近365日に入っている間は、その銘柄の配当利回りを「分からない」として扱う。
    """
    d = dividends.fillna(0.0) > 0
    if splits is None:
        return pd.DataFrame(False, index=d.index, columns=d.columns)
    sp = splits.reindex(index=d.index, columns=d.columns).fillna(0.0) != 0
    w = SPLIT_NEAR + 1
    recent_split = sp.astype(float).rolling(w, min_periods=1).max() > 0      # その日までの数日に分割があった
    recent_div = d.astype(float).rolling(w, min_periods=1).max() > 0         # その日までの数日に配当の権利落ちがあった
    event = (d & recent_split) | (sp & recent_div)                           # 2つがそろった日（あとのほうの日）に印を付ける。先の日付は見ない
    return event.astype(float).rolling("365D").sum() > 0


def dividend_yield(prices: pd.DataFrame, dividends: pd.DataFrame, splits: pd.DataFrame | None = None,
                   lag: int = 0) -> pd.DataFrame:
    """直近365日の配当の合計 ÷ その日の株価。直近730日に配当の記録がない銘柄は欠損（順位を付けない）。

    分割のすぐ近くで権利落ちした配当が直近365日にある間も欠損にする（unreliable）。
    lag を入れると、配当の記録を lag 営業日だけ遅らせて使う（金額が決まるのは権利落ちより後なので、その確認用）。
    """
    d = dividends.reindex(index=prices.index, columns=prices.columns).fillna(0.0).clip(lower=0)
    paid = d.rolling("365D").sum()
    known = (d > 0).rolling("730D").sum() > 0
    bad = unreliable(d, splits)
    if lag:
        paid, known, bad = paid.shift(lag), known.shift(lag, fill_value=False), bad.shift(lag, fill_value=False)
    return (paid / prices).where(known & prices.notna() & ~bad)


def residual_momentum(closes: pd.DataFrame, dates) -> pd.DataFrame:
    """直近756営業日で、日々の騰落を全銘柄の平均の騰落に回帰し、残差を252〜21営業日前の間で足して、残差の標準偏差で割る。"""
    r = closes.pct_change(fill_method=None)
    market = r.mean(axis=1)
    R, M = r.to_numpy(), market.to_numpy()
    pos = {d: i for i, d in enumerate(closes.index)}
    out = pd.DataFrame(np.nan, index=list(dates), columns=closes.columns)
    for d in dates:
        i = pos[d]
        if i < 756:
            continue
        y, x = R[i - 755:i + 1], M[i - 755:i + 1]
        ok = ~np.isnan(y) & ~np.isnan(x)[:, None]
        n = ok.sum(axis=0)
        xs = np.where(ok, x[:, None], 0.0)
        ys = np.where(ok, y, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mx, my = xs.sum(axis=0) / n, ys.sum(axis=0) / n
            sxx = (np.where(ok, (x[:, None] - mx) ** 2, 0.0)).sum(axis=0)
            sxy = (np.where(ok, (x[:, None] - mx) * (y - my), 0.0)).sum(axis=0)
            beta = sxy / sxx
            alpha = my - beta * mx
            resid = np.where(ok, y - alpha - beta * x[:, None], np.nan)
            part = resid[756 - 252:756 - 21]                   # 252営業日前〜21営業日前
            k = (~np.isnan(part)).sum(axis=0)
            score = np.nansum(part, axis=0) / np.nanstd(part, axis=0, ddof=1)
        score[(n < 600) | (k < 200) | ~np.isfinite(score)] = np.nan
        out.loc[d] = score
    return out


def signals(closes: pd.DataFrame, prices: pd.DataFrame, dividends: pd.DataFrame, dates=None, splits=None) -> dict:
    """候補ごとの指標の表（行=日付、列=銘柄）。dates を渡すと、その日だけを返す。"""
    c = closes
    r = c.pct_change(fill_method=None)
    dates = list(c.index if dates is None else dates)
    out = {
        "A": dividend_yield(prices.reindex(index=c.index, columns=c.columns), dividends, splits),
        "B": -r.rolling(250, min_periods=200).std(),
        "C": -(c / c.shift(21) - 1),
        "D": c.shift(21) / c.shift(252) - 1,
        "F": -(c.shift(252) / c.shift(1260) - 1),
        "G": c / c.rolling(252, min_periods=200).max(),
    }
    out = {k: v.loc[dates] for k, v in out.items()}
    out["E"] = residual_momentum(c, dates)
    ranks = {k: v.rank(axis=1, pct=True) for k, v in out.items()}
    for key, (a, b) in COMBOS.items():
        out[key] = ((ranks[a] + ranks[b]) / 2).where(ranks[a].notna() & ranks[b].notna())
    return {k: out[k] for k in LABELS}


# ---- 月ごとに上位5分の1を持った場合 ----

def study(sig: pd.DataFrame, opens: pd.DataFrame, cost: float, since=None, until=None, delay: int = 0) -> dict:
    """sig の行は、月の最初の営業日。delay=1 なら、その1営業日前の値で順位を付ける（判定が1日遅れた場合）。"""
    days = opens.index
    pos = {d: i for i, d in enumerate(days)}
    starts = [d for d in sig.index if d in pos]
    rows, prev = [], None
    for a, b in zip(starts[:-1], starts[1:]):
        if (since is not None and a < pd.Timestamp(since)) or (until is not None and a > pd.Timestamp(until)):
            continue
        ia, ib = pos[a] + 1, pos[b] + 1
        if ib >= len(days):
            break
        fwd = (opens.iloc[ib] / opens.iloc[ia] - 1).replace([np.inf, -np.inf], np.nan)
        df = pd.DataFrame({"s": sig.loc[a], "f": fwd}).dropna().sort_values("s", ascending=False, kind="stable")
        if len(df) < MIN_NAMES:
            continue
        k = len(df) // TOP
        top, bottom = df.index[:k], df.index[-k:]
        turnover = 1.0 if prev is None else 1 - len(set(top) & prev) / k
        prev = set(top)
        ranks = df.rank()
        ic = float(np.corrcoef(ranks["s"], ranks["f"])[0, 1]) if ranks["s"].std() > 0 and ranks["f"].std() > 0 else None
        rows.append({"date": a.strftime("%Y-%m-%d"), "n": len(df), "top": float(df.loc[top, "f"].mean()),
                     "bottom": float(df.loc[bottom, "f"].mean()), "all": float(df["f"].mean()),
                     "turnover": turnover, "ic": ic})
    return {"months": rows, **summarize(rows, cost)}


def _t(xs) -> float | None:
    xs = np.asarray(xs, dtype=float)
    if len(xs) < 3 or xs.std(ddof=1) == 0:
        return None
    return float(xs.mean() / xs.std(ddof=1) * np.sqrt(len(xs)))


def _dd(rets) -> float:
    eq = np.cumprod(1 + np.asarray(rets, dtype=float))
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    return float((1 - eq / peak).max()) if len(eq) else 0.0


def summarize(rows: list, cost: float) -> dict:
    if not rows:
        return {"n_months": 0}
    top = np.array([m["top"] for m in rows])
    allr = np.array([m["all"] for m in rows])
    bottom = np.array([m["bottom"] for m in rows])
    turn = np.array([m["turnover"] for m in rows])
    net = top - 2 * cost * turn
    years = len(rows) / 12
    ann = lambda r: float(np.prod(1 + r) ** (1 / years) - 1)
    ics = [m["ic"] for m in rows if m["ic"] is not None]
    return {"n_months": len(rows), "start": rows[0]["date"], "end": rows[-1]["date"],
            "names_avg": float(np.mean([m["n"] for m in rows])),
            "top_ann": ann(top), "net_ann": ann(net), "all_ann": ann(allr), "bottom_ann": ann(bottom),
            "excess_ann": float((top - allr).mean() * 12), "excess_net_ann": float((net - allr).mean() * 12),
            "excess_net_x2_ann": float((top - 4 * cost * turn - allr).mean() * 12),
            "t_net": _t(net - allr), "t_gross": _t(top - allr), "t_spread": _t(top - bottom),
            "spread_ann": float((top - bottom).mean() * 12), "win": float((net > allr).mean()),
            "dd_net": _dd(net), "dd_all": _dd(allr), "turnover": float(turn.mean()),
            "ic": float(np.mean(ics)) if ics else None, "ic_t": _t(ics) if ics else None}


def passes(dev: dict) -> bool:
    """合格の条件（提案 001 の5）。2019年までの結果だけで決める。"""
    return bool(dev.get("n_months", 0) >= 60 and dev["excess_net_ann"] > 0 and (dev["t_net"] or 0) >= PASS_T
                and dev["excess_net_x2_ann"] > 0)


# ---- 元手・銘柄数・100株単位の制約を入れた模擬 ----

class FactorStrategy(Strategy):
    """指標の大きい順に並べる。研究用で、日々の模擬売買（config.toml の [strategies]）には入れていない。"""
    name = "factor"

    def __init__(self, table: pd.DataFrame, label: str):
        super().__init__()
        self.table, self.label = table, label

    def rank(self, closes, benchmark):
        day = closes.index[-1]
        if day not in self.table.index:
            return []
        s = self.table.loc[day].dropna()
        return s.sort_values(ascending=False, kind="stable").index.tolist() if len(s) >= MIN_NAMES else []


def account(cfg: dict, table: pd.DataFrame, label: str, opens, closes, universe: list[str], since, until=None) -> dict:
    c2 = copy.deepcopy(cfg)
    c2["risk"] = {**cfg["risk"], "max_drawdown_stop": 1.0}     # 損失の上限での停止は外し、当たった日を記録する
    days = closes.index[(closes.index >= pd.Timestamp(since)) & ((closes.index <= pd.Timestamp(until)) if until else True)]
    table = table[table.index >= days[0]]
    days = days[days >= table.dropna(how="all").index[0]]
    sim = new_sim(c2)
    run_dates(sim, FactorStrategy(table, label), opens, closes, universe, universe[0], days)
    s = sim.state
    eq = pd.Series([h[1] for h in s["history"]], index=days)
    dd = 1 - eq / eq.cummax()
    hit = dd[dd >= cfg["risk"]["max_drawdown_stop"]]
    equal = _equal_weight_series(closes, universe, days, s["initial_cash"])
    return {"start": str(days[0].date()), "end": str(days[-1].date()), "initial_cash": s["initial_cash"],
            "metrics": compute_metrics(s["history"], s["trades"], s["costs_paid"], s["initial_cash"]),
            "stop_hit_on": str(hit.index[0].date()) if len(hit) else None, "equal": equal["metrics"],
            "equal_label": equal["label"]}


def run(frames: dict, prices: pd.DataFrame, dividends: pd.DataFrame, meta: dict, cfg: dict, universe: list[str],
        added: list[str], cutoff=None, splits=None) -> dict:
    cost = (cfg["costs"]["commission_bps"] + cfg["costs"]["slippage_bps"]) / 10_000
    opens, closes, _, issues = trigger_study.wide_frames(frames, cutoff, cfg["data"].get("max_daily_ratio", 1.6))
    codes = [c for c in universe if c in closes.columns and c not in set(added)]
    opens, closes = opens[codes], closes[codes]
    prices = prices.reindex(index=closes.index, columns=codes).where(closes.notna())
    starts = month_starts(closes.index)
    before = [closes.index[max(closes.index.get_loc(d) - 1, 0)] for d in starts]       # 1営業日前（1日遅れの確認用）
    sig = signals(closes, prices, dividends, starts, splits)
    late = signals(closes, prices, dividends, before, splits)
    bad = unreliable(dividends.reindex(index=closes.index, columns=codes), splits)
    late = {k: v.set_axis(starts) for k, v in late.items()}
    dev_end = str((pd.Timestamp(HOLDOUT_FROM) - pd.Timedelta(days=1)).date())
    res = {"data": {**meta, "end": str(closes.index[-1].date()), "n": len(codes), "trimmed": issues["trimmed"],
                    "dividend_coverage": {str(y): int(sig["A"].loc[[d for d in starts if d.year == y][0]].notna().sum())
                                          for y in sorted({d.year for d in starts})},
                    "dividend_unreliable": {str(y): int(bad.loc[[d for d in starts if d.year == y][0]].sum())
                                            for y in sorted({d.year for d in starts})}},
           "cost_bps_one_way": cost * 10_000, "holdout_from": HOLDOUT_FROM, "candidates": {}}
    for key, label in LABELS.items():
        dev = study(sig[key], opens, cost, until=dev_end)
        entry = {"label": label, "dev": {k: v for k, v in dev.items() if k != "months"},
                 "dev_delay": {k: v for k, v in study(late[key], opens, cost, until=dev_end).items() if k != "months"},
                 "holdout": {k: v for k, v in study(sig[key], opens, cost, since=HOLDOUT_FROM).items() if k != "months"}}
        entry["passed"] = passes(entry["dev"])
        if entry["passed"] and entry["dev"]["n_months"]:
            entry["account_dev"] = account(cfg, sig[key], label, opens, closes, codes, entry["dev"]["start"], dev_end)
            entry["account_holdout"] = account(cfg, sig[key], label, opens, closes, codes, HOLDOUT_FROM)
        res["candidates"][key] = entry
    if res["candidates"]["A"]["passed"]:                       # 事後の確認（提案 001 の8）。判定は変えない
        res["posthoc_A"] = posthoc_dividend(cfg, sig["A"], closes, opens, prices, dividends, splits, starts, codes, cost, dev_end)
    return res


POSTHOC_LAG = 63


def by_year(rows: list, cost: float) -> dict:
    out: dict = {}
    for m in rows:
        out[m["date"][:4]] = out.get(m["date"][:4], 0.0) + m["top"] - 2 * cost * m["turnover"] - m["all"]
    return out


def posthoc_dividend(cfg, sig, closes, opens, prices, dividends, splits, starts, codes, cost, dev_end) -> dict:
    """配当利回りが合格したときの、事後の確認。結果を見たあとに決めたもので、合格・不合格は変えない。"""
    lagged = dividend_yield(prices, dividends, splits, lag=POSTHOC_LAG).loc[starts]
    strip = lambda r: {k: v for k, v in r.items() if k != "months"}
    full = study(sig, opens, cost)
    years = by_year(full["months"], cost)
    c10 = copy.deepcopy(cfg)
    c10["risk"] = {**cfg["risk"], "max_positions": 10, "max_position_weight": 0.10}
    first = study(sig, opens, cost, until=dev_end)["start"]
    return {"lag_days": POSTHOC_LAG,
            "lag_dev": strip(study(lagged, opens, cost, until=dev_end)),
            "lag_holdout": strip(study(lagged, opens, cost, since=HOLDOUT_FROM)),
            "periods": {"2000〜2009年": strip(study(sig, opens, cost, until="2009-12-31")),
                        "2010〜2019年": strip(study(sig, opens, cost, since="2010-01-01", until=dev_end)),
                        "2020年以降": strip(study(sig, opens, cost, since=HOLDOUT_FROM))},
            "years": years,
            "account10_dev": account(c10, sig, "A", opens, closes, codes, first, dev_end),
            "account10_holdout": account(c10, sig, "A", opens, closes, codes, HOLDOUT_FROM)}


def diagnose(frames: dict, prices: pd.DataFrame, dividends: pd.DataFrame, cfg: dict, universe: list[str], cutoff=None,
             splits=None) -> str:
    """データの状態だけを表示する（成績は計算しない）。取り分けた年の結果を見る前に、データの欠けを確かめるため。"""
    opens, closes, _, issues = trigger_study.wide_frames(frames, cutoff, cfg["data"].get("max_daily_ratio", 1.6))
    codes = [c for c in universe if c in closes.columns]
    closes = closes[codes]
    prices = prices.reindex(index=closes.index, columns=codes).where(closes.notna())
    starts = [d for d in month_starts(closes.index) if d.month == 1]
    sig = signals(closes, prices, dividends, starts, splits)
    bad = unreliable(dividends.reindex(index=closes.index, columns=codes), splits)
    L = [f"銘柄 {len(codes)}、{closes.index[0].date()}〜{closes.index[-1].date()}、切れ目より前を使わなかった銘柄 {len(issues['trimmed'])}",
         "年の最初の月に、順位の付いた銘柄の数（候補ごと）と、配当利回りの中央値："]
    for d in starts:
        y = sig["A"].loc[d].dropna()
        L.append(f"  {d.date()} 株価あり {int(closes.loc[d].notna().sum())} | " +
                 " ".join(f"{k}:{int(sig[k].loc[d].notna().sum())}" for k in LABELS) +
                 f" | 利回りの中央値 {y.median() * 100:.2f}% 最大 {y.max() * 100:.1f}% 無配 {int((y == 0).sum())}"
                 f" 分割の近くの配当で外した {int(bad.loc[d].sum())}")
        for code, v in y[y > 0.08].sort_values(ascending=False).items():      # 高すぎる利回りは、記録の誤りかどうかを目で確かめる
            past = dividends[code].loc[d - pd.Timedelta(days=364):d]
            past = past[past > 0]
            L.append(f"    {code} 利回り {v * 100:.1f}% 株価 {prices.loc[d, code]:.0f} 配当 " +
                     " ".join(f"{k.date()}:{a:g}" for k, a in past.items()))
    return "\n".join(L)


# ---- レポート ----

def _p(x, d=1):
    return "–" if x is None else f"{x * 100:+.{d}f}%"


def _n(x, d=2):
    return "–" if x is None else f"{x:.{d}f}"


def _table(res: dict, part: str) -> list[str]:
    L = ["| 候補 | 月数 | 上位5分の1（年率、コスト込み） | 全銘柄（年率） | 差（年率、コスト込み） | 差のt値 | コスト2倍での差 | "
         "最大下落（上位 / 全銘柄） | 入れ替え（月平均） | 下位との差（年率） |", "|---|---|---|---|---|---|---|---|---|---|"]
    for key, c in res["candidates"].items():
        m = c[part]
        if not m.get("n_months"):
            L.append(f"| {key} {c['label']} | 0 | – | – | – | – | – | – | – | – |")
            continue
        L.append(f"| {key} {c['label']} | {m['n_months']} | {_p(m['net_ann'])} | {_p(m['all_ann'])} | "
                 f"{_p(m['excess_net_ann'])} | {_n(m['t_net'])} | {_p(m['excess_net_x2_ann'])} | "
                 f"-{m['dd_net'] * 100:.0f}% / -{m['dd_all'] * 100:.0f}% | {m['turnover'] * 100:.0f}% | {_p(m['spread_ann'])} |")
    return L + [""]


def to_markdown(res: dict) -> str:
    d = res["data"]
    hy = res["holdout_from"][:4]
    passed = [k for k, c in res["candidates"].items() if c["passed"]]
    L = ["# 論文にもとづく銘柄選びの候補を、過去の株価と配当で確かめる", "",
         f"株価と配当は Yahoo Finance（{d['fetched_on']} 取得、〜{d['end']}）。**過去の成績であり、将来を保証しない。**",
         "候補・決まり・合格の条件は、検証の前に `research/proposals/001-論文にもとづく銘柄選びの候補.md` に書いて固定した。", "",
         "## 決まり", "",
         f"- 対象は、もとの大型株 {d['n']} 銘柄（テーマとして足した銘柄は入れない）。",
         "- 月の最初の営業日の終値で順位を付け、次の営業日の始値で入れ替える。上位5分の1を同額で持つ。買いだけ。",
         "- 物差しは、その月に順位の付いた全銘柄を同額で持った場合。",
         f"- コストは片道 {res['cost_bps_one_way'] / 100:.2f}% を、入れ替えた割合に掛ける。",
         f"- **{hy}年以降は取り分けた年。** 合格かどうかは {int(hy) - 1}年までで決める。",
         f"- 合格の条件：差（コスト込み）がプラス、差のt値が {PASS_T:.1f} 以上、コスト2倍でも差がプラス。", "",
         "## 候補", ""]
    for key, label in SINGLES.items():
        L.append(f"- **{key} {label}**")
    for key, (a, b) in COMBOS.items():
        L.append(f"- **{key} {LABELS[key]}**：{a} と {b} の順位の平均")
    L += ["", f"## {int(hy) - 1}年までの結果（合格かどうかを決める期間）", ""] + _table(res, "dev")
    L += ["**合格した候補：" + ("、".join(f"{k} {LABELS[k]}" for k in passed) if passed else "なし") + "。**",
          "9つを試しているので、偶然でt値が2を超える候補が1つ出ても不思議ではない。", "",
          "判定が1日遅れた場合の差（年率、コスト込み）：" +
          "、".join(f"{k} {_p(c['dev_delay'].get('excess_net_ann'))}" for k, c in res["candidates"].items()) + "。", "",
          f"## 取り分けた年（{hy}年以降）の結果。全部の候補を1回だけ動かした", ""] + _table(res, "holdout")
    same = [k for k, c in res["candidates"].items()
            if c["dev"].get("n_months") and c["holdout"].get("n_months")
            and (c["dev"]["excess_net_ann"] > 0) == (c["holdout"]["excess_net_ann"] > 0)]
    L += [f"2つの期間で、差の向きが同じだった候補：{'、'.join(same) or 'なし'}（{len(same)} / {len(res['candidates'])}）。", ""]
    for key in passed:
        c = res["candidates"][key]
        man = f"{c['account_dev']['initial_cash'] / 10_000:.0f}万円"
        L += [f"## 合格した候補 {key} {c['label']} を、元手{man}・5銘柄・100株単位で動かした場合", "",
              "指標の大きい順に、買える銘柄を5つまで持つ。月に1回入れ替える。損失の上限での停止は外し、当たった日を右端に書いた。", "",
              "| 期間 | | 損益 | 年率 | 最大下落 | シャープ | 売買回数 | 損失の上限（-25%）に当たる日 |", "|---|---|---|---|---|---|---|---|"]
        for part, name in (("account_dev", f"{int(hy) - 1}年まで"), ("account_holdout", f"{hy}年以降")):
            a = c[part]
            m, e = a["metrics"], a["equal"]
            L.append(f"| {name}（{a['start']}〜） | この候補 | {_p(m['total_return'])} | {_p(m['cagr'])} | "
                     f"-{m['max_drawdown'] * 100:.1f}% | {_n(m['sharpe'])} | {m['n_trades']} | {a['stop_hit_on'] or 'なし'} |")
            L.append(f"| | 全銘柄を同額で持つだけ | {_p(e['total_return'])} | {_p(e['cagr'])} | "
                     f"-{e['max_drawdown'] * 100:.1f}% | {_n(e['sharpe'])} | – | – |")
        L.append("")
    if "posthoc_A" in res:
        ph = res["posthoc_A"]
        base = res["candidates"]["A"]
        L += ["## 事後の確認（A 配当利回り）。結果を見たあとに足した", "",
              "合格・不合格の判定は変えない。何を、なぜ確かめるかは、動かす前に提案 001 の8に書いた。", "",
              f"### 1. 配当の記録を{ph['lag_days']}営業日（約3か月）遅らせて使った場合", "",
              "配当の金額が決まるのは、権利落ちの日より1〜2か月あと。Yahoo Finance の記録は、決まった金額を権利落ちの日に載せているので、"
              "そのままでは、まだ発表されていない増配を知っていたことになりうる（先読み）。", "",
              "| | 期間 | 差（年率、コスト込み） | 差のt値 | コスト2倍での差 |", "|---|---|---|---|---|"]
        for name, a, b in ((f"{int(hy) - 1}年まで", base["dev"], ph["lag_dev"]), (f"{hy}年以降", base["holdout"], ph["lag_holdout"])):
            L.append(f"| そのまま（1回目） | {name} | {_p(a['excess_net_ann'])} | {_n(a['t_net'])} | {_p(a['excess_net_x2_ann'])} |")
            L.append(f"| 遅らせた場合 | {name} | {_p(b['excess_net_ann'])} | {_n(b['t_net'])} | {_p(b['excess_net_x2_ann'])} |")
        L += ["", "### 2. 期間を分けた場合", "",
              "| 期間 | 月数 | 上位5分の1（年率、コスト込み） | 全銘柄（年率） | 差（年率、コスト込み） | 差のt値 | 最大下落（上位 / 全銘柄） |", "|---|---|---|---|---|---|---|"]
        for name, m in ph["periods"].items():
            if not m.get("n_months"):
                L.append(f"| {name} | 0 | – | – | – | – | – |")
                continue
            L.append(f"| {name} | {m['n_months']} | {_p(m['net_ann'])} | {_p(m['all_ann'])} | {_p(m['excess_net_ann'])} | {_n(m['t_net'])} | "
                     f"-{m['dd_net'] * 100:.0f}% / -{m['dd_all'] * 100:.0f}% |")
        ys = ph["years"]
        pos = [y for y, v in ys.items() if v > 0]
        L += ["", f"年ごとに見ると、全銘柄を上回った年は {len(pos)} / {len(ys)}。年ごとの差（コスト込み）：" +
              "、".join(f"{y}年 {_p(v)}" for y, v in ys.items()) + "。", "",
              "### 3. 元手300万円・10銘柄（1銘柄あたり資産の10%まで）・100株単位で動かした場合", "",
              "| 期間 | | 損益 | 年率 | 最大下落 | シャープ | 売買回数 | 損失の上限（-25%）に当たる日 |", "|---|---|---|---|---|---|---|---|"]
        for part, name in (("account10_dev", f"{int(hy) - 1}年まで"), ("account10_holdout", f"{hy}年以降")):
            a = ph[part]
            m, e = a["metrics"], a["equal"]
            L.append(f"| {name}（{a['start']}〜） | 10銘柄 | {_p(m['total_return'])} | {_p(m['cagr'])} | "
                     f"-{m['max_drawdown'] * 100:.1f}% | {_n(m['sharpe'])} | {m['n_trades']} | {a['stop_hit_on'] or 'なし'} |")
            L.append(f"| | 全銘柄を同額で持つだけ | {_p(e['total_return'])} | {_p(e['cagr'])} | "
                     f"-{e['max_drawdown'] * 100:.1f}% | {_n(e['sharpe'])} | – | – |")
        L.append("")
    cov = d["dividend_coverage"]
    years = sorted(cov)
    L += ["## データについて", "",
          "- 配当利回りの順位が付いた銘柄の数（各年の最初の月）：" +
          "、".join(f"{y}年 {cov[y]}" for y in years if int(y) % 3 == 0 or y == years[-1]) + "。",
          "- 配当の記録は Yahoo Finance のもの。古い年ほど欠けている可能性がある。記録のない銘柄は、配当利回りの順位を付けていない。",
          "- **分割と同じころに権利落ちした配当は、金額が当てにならなかった**（分割の調整が抜けたり、二重に掛かったりしていた）。"
          "直さずに、その配当が直近365日に入っている間は、その銘柄の配当利回りを「分からない」として順位を付けていない。"
          "そうした銘柄の数（各年の最初の月）：" +
          "、".join(f"{y}年 {d['dividend_unreliable'][y]}" for y in years if d["dividend_unreliable"][y]) + "。"
          "この扱いは、成績を見る前に、データの状態だけを見て決めた（提案 001 の追記）。"]
    if d["trimmed"]:
        L.append("- 古い株価に調整の切れ目があり、その日より前を使わなかった銘柄：" + "、".join(f"{k}（{v} より前）" for k, v in d["trimmed"].items()) + "。")
    L += ["", "## 読み方と限界", "",
          f"- **取り分けた年は、候補を選ぶ段階では完全には「見ていない」と言えない。** 候補は論文や指数会社の検証をもとに選んでいて、その中には{hy}年代の成績を含むものがある。本当に見ていない期間は、これから先の模擬売買だけ。",
          "- 対象は現在の大型株。過去に外れた銘柄や上場廃止の銘柄がない。物差しも同じ偏りを持つので差で見ているが、指標によっては偏りが残る（長く下げてきたのに生き残った銘柄は、その後に戻ったものが多い。長期リバーサルは良く出やすい）。",
          "- 上位5分の1は24銘柄ほど。月ごとのぶれが大きい。",
          "- 論文の多くは、売りと買いを組み合わせた利益を報告している。ここは買いだけ。",
          "- 税金は入っていない。入れ替えの多い候補ほど、実際には不利になる。"]
    return "\n".join(L) + "\n"


def write(res: dict, out_dir: str | Path = "reports") -> Path:
    d = Path(out_dir)
    d.mkdir(exist_ok=True)
    (d / "research_factors.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    path = d / "research_factors.md"
    path.write_text(to_markdown(res), encoding="utf-8")
    return path
