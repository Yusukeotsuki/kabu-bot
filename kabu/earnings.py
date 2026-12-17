"""業績開示後の値動きと、保有枠のある模擬口座を別々に測る。"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from .metrics import compute_metrics
from .review import clean_prices
from .runner import load_config, new_sim, settled_cutoff

GROUPS = ("revision", "growth")
HOLD = 20


def from_jquants(folder, codes):
    """決算分析用のローカルキャッシュを読む。累計は当時の前四半期累計を引く。"""
    rows = []
    for code in codes:
        path = Path(folder) / f"summary_{code}.json"
        if not path.exists():
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        cumulative = {}
        for row in sorted(
            raw, key=lambda x: (x["DiscDate"], x.get("DiscTime", ""), x.get("DiscNo", ""))
        ):
            if row["Code"] not in (code, code + "0"):
                raise ValueError(f"{code} のファイルに別銘柄があります")
            day, fy = row["DiscDate"], row.get("CurFYEn")
            doc = row.get("DocType", "")
            fs = "FinancialStatements" in doc
            if not fs and "EarnForecastRevision" not in doc:
                continue
            for year, field in [(fy, "FOP"), (row.get("NxtFYEn"), "NxFOP")]:
                if year and row.get(field) not in ("", None):
                    rows.append([code, "forecast", year[:7], day, None, row[field]])
            if not fs or not fy or not row.get("CurPerEn"):
                continue
            n = {"1Q": 1, "2Q": 2, "3Q": 3, "FY": 4}.get(row.get("CurPerType"))
            if not n:
                continue
            pair = np.array(
                [float(row[k]) if row.get(k) not in ("", None) else np.nan for k in ("Sales", "OP")]
            )
            end = pd.Period(row["CurPerEn"], "M")
            expected = pd.Period(fy, "M") - (4 - n) * 3
            if end != expected:
                continue
            cumulative[fy, n] = pair
            prev = cumulative.get((fy, n - 1))
            if n == 1 or prev is not None:
                rows.append([code, "quarter", str(end), day, *(pair if n == 1 else pair - prev)])
    return pd.DataFrame(rows, columns=["code", "kind", "period", "day", "sales", "op"])


def signals(raw, start, end):
    """同日・同銘柄は種類ごとに最新の対象期だけを1回数える。"""
    d = raw.copy()
    if not d.kind.isin(["forecast", "quarter"]).all():
        raise ValueError("kind は forecast または quarter")
    d["day"] = pd.to_datetime(d.day, format="%Y-%m-%d")
    d = d[d.day <= end].copy()
    d["period"] = pd.PeriodIndex(d.period, freq="M")
    if d[["day", "period", "code"]].isna().any().any():
        raise ValueError("開示日、期間、銘柄コードが必要です")
    for col in ("sales", "op"):
        d[col] = pd.to_numeric(d[col])
        if np.isinf(d[col]).any():
            raise ValueError("金額に無限大は使えません")
    d = d.sort_values(["day", "period"], kind="stable").drop_duplicates(
        ["code", "day", "kind", "period"], keep="last"
    )
    events = []
    history = {}
    for (code, day, kind), reports in d.groupby(["code", "day", "kind"], sort=False):
        r = reports.iloc[-1]
        correction = kind == "quarter" and (code, kind, r.period) in history
        forecast = kind == "forecast"
        prev = history.get((code, kind, r.period if forecast else r.period - 12))
        for x in reports.itertuples():
            history[code, kind, x.period] = x
        if correction or day < start or prev is None or not (prev.op > 0 and pd.notna(r.op)):
            continue
        change = r.op / prev.op - 1
        if forecast:
            hit = change > 0
        else:
            if not (prev.sales > 0 and r.sales > 0):
                continue
            hit = change > 0 and r.sales > prev.sales and r.op / r.sales > prev.op / prev.sales
        events.append(
            {
                "day": day,
                "code": code,
                "group": "revision" if forecast else "growth",
                "hit": bool(hit),
                "change": float(change),
            }
        )
    return events


def describe(rows):
    valid = [x for x in rows if x["status"] == "ok"]
    diffs = [x["excess"] for x in valid]
    months = defaultdict(list)
    for x in valid:
        months[x["day"][:7]].append(x["excess"])
    return {
        "events": len(rows),
        "n": len(valid),
        "codes": len({x["code"] for x in valid}),
        "pending": sum(x["status"] == "pending" for x in rows),
        "missing": sum(x["status"] == "missing" for x in rows),
        "net": float(np.mean([x["net"] for x in valid])) if valid else None,
        "benchmark": float(np.mean([x["benchmark"] for x in valid])) if valid else None,
        "mean_excess": float(np.mean(diffs)) if valid else None,
        "median_excess": float(np.median(diffs)) if valid else None,
        "beat_rate": sum(z > 0 for z in diffs) / len(diffs) if valid else None,
        "monthly": {m: {"n": len(v), "excess": float(np.mean(v))} for m, v in sorted(months.items())},
    }


def outcomes(events, opens, benchmark, costs, horizon, delay=0):
    # 発表翌営業日の始値から数えて horizon 営業日経過後の始値まで。
    factor = (
        (1 - costs.slippage) * (1 - costs.commission) / ((1 + costs.slippage) * (1 + costs.commission))
    )
    rows = []
    for e in events:
        i = opens.index.searchsorted(e["day"], side="right") + delay
        j = i + horizon
        row = {**e, "day": str(e["day"].date())}
        rows.append(row)
        if j >= len(opens):
            row.update(status="pending")
            continue
        prices = opens.iloc[[i, j]].reindex(columns=[e["code"], benchmark])
        if not (np.isfinite(prices) & (prices > 0)).all().all():
            row.update(status="missing")
            continue
        stock, index = prices.iloc[1] / prices.iloc[0]
        row.update(
            status="ok",
            entry=str(prices.index[0].date()),
            exit=str(prices.index[1].date()),
            net=float(stock * factor - 1),
            benchmark=float(index - 1),
            excess=float(stock * factor - index),
        )
    return rows


def timing_check(events, opens, benchmark, costs):
    """事後の探索。全く同じ開示に対し、保有日数を15日にそろえて開始だけ遅らせる。"""
    signals_only = [e for e in events if e["hit"]]
    first = outcomes(signals_only, opens, benchmark, costs, 15)
    later = outcomes(signals_only, opens, benchmark, costs, 15, delay=5)
    pairs = [(a, b) for a, b in zip(first, later) if a["status"] == b["status"] == "ok"]
    return {"immediate": describe([a for a, b in pairs]), "delayed": describe([b for a, b in pairs])}


def account(cfg, events, opens, closes, *, hold=HOLD):
    """保有中の再発表で保有期間を延長しない。同日に出た候補は増益率順。"""
    sim = new_sim(cfg)
    announced = defaultdict(list)
    for e in events:
        if e["hit"]:
            announced[e["day"]].append(e)
    exits = {}
    invested = []
    for i, day in enumerate(closes.index):
        prices = closes.loc[day].to_dict()
        equity = sim.step(str(day.date()), opens.loc[day].to_dict(), prices)
        held = sim.state["positions"]
        invested.append(1 - sim.state["cash"] / equity)
        if sim.halted:
            continue
        exits = {k: exits.get(k, i + hold) for k in held}
        keep = [k for k in held if exits[k] > i + 1]
        new = sorted(announced[day], key=lambda e: (-e["change"], e["code"]))
        ranked = keep + [e["code"] for e in new if e["code"] not in held]
        # 約定後の保有銘柄が確定した段階で、翌営業日の予約だけを作る。
        sim._plan(equity, prices, ranked)
    s = sim.state
    metrics = compute_metrics(s["history"], s["trades"], s["costs_paid"], s["initial_cash"])
    return {
        **metrics,
        "halted_on": s["halted_on"],
        "positions": len(s["positions"]),
        "mean_invested": float(np.mean(invested)),
        "trades": s["trades"],
    }


def sensitivity(cfg, sample, opens, closes, baseline):
    """結果を見て選んだストレス試験。新規シグナルや採用候補に使わない。"""
    pnl = defaultdict(float)
    for trade in baseline["trades"]:
        if trade["side"] == "sell":
            pnl[trade["code"]] += trade["pnl"]
    winners = sorted([k for k in pnl if pnl[k] > 0], key=lambda k: -pnl[k])[:2]
    cases = {}

    def add(key, settings, records):
        a = account(settings, records, opens, closes)
        cases[key] = {k: a[k] for k in ("total_return", "max_drawdown", "n_trades", "halted_on")}

    larger = {**cfg["account"], "initial_cash": 2 * cfg["account"]["initial_cash"]}
    add("double_cash", {**cfg, "account": larger}, sample)
    add("double_cost", {**cfg, "costs": {k: v * 2 for k, v in cfg["costs"].items()}}, sample)
    for i in range(1, len(winners) + 1):
        add(f"omit_top_{i}", cfg, [x for x in sample if x["code"] not in winners[:i]])
    return {"winners": winners, "cases": cases}


def evaluate(cfg, raw, opens, closes, start, end):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    benchmark = cfg["data"]["benchmark"]
    costs = new_sim(cfg).costs
    if not (0 < costs.slippage < 1 and 0 < costs.commission < 1):
        raise ValueError("手数料とスリッページを確認してください")
    if not closes.index.is_monotonic_increasing or not closes.index.is_unique:
        raise ValueError("日付が昇順・一意ではありません")
    if closes.empty or closes.index[0] >= start or benchmark not in closes:
        raise ValueError("検証開始日前からの価格と基準ETFが必要です")
    if not opens.index.is_unique:
        raise ValueError("始値の重複日があります")
    o, c, masked = clean_prices(opens, closes.loc[:end])
    c = c.loc[start:]
    if c.empty or c[benchmark].iloc[[0, -1]].isna().any():
        raise ValueError("検証期間または基準価格が不正です")
    o = o.loc[c.index]
    events = signals(raw, start, c.index[-1])
    if not events:
        raise ValueError("比較可能な開示がありません")
    if any(x["day"] not in c.index for x in events):
        raise ValueError("取引日以外の開示、または価格日付の欠落を確認してください")
    if any(e["code"] not in c or e["code"] not in opens for e in events):
        raise ValueError("対象銘柄の価格列がありません")
    b = c[benchmark].ffill()
    result = {
        "period": [str(c.index[0].date()), str(c.index[-1].date())],
        "benchmark": benchmark,
        "benchmark_return": float(b.iloc[-1] / b.iloc[0] - 1),
        "benchmark_dd": float((1 - b / b.cummax()).max()),
        "masked": len(masked),
        "assumptions": {k: cfg[k] for k in ("account", "risk", "costs")},
        "groups": {},
    }
    for group in GROUPS:
        sample = [x for x in events if x["group"] == group]
        if not sample:
            continue
        study = {"account": account(cfg, sample, o, c), "windows": {}}
        study["diagnostics"] = sensitivity(cfg, sample, o, c, study["account"])
        for horizon in (5, HOLD):
            rows = outcomes(sample, o, benchmark, costs, horizon)
            hit, other = [describe([x for x in rows if x["hit"] == flag]) for flag in (True, False)]
            study["windows"][str(horizon)] = {"signal": hit, "other": other, "rows": rows}
        study["exploratory_timing"] = timing_check(sample, o, benchmark, costs)
        result["groups"][group] = study
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.toml")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--csv", type=Path)
    inputs.add_argument("--summaries", type=Path)
    args = parser.parse_args()
    cfg = load_config(args.config)
    codes = data.load_universe(cfg["data"]["universe_file"]).code.tolist()
    raw = pd.read_csv(args.csv, dtype={"code": str}) if args.csv else from_jquants(args.summaries, codes)
    opens, closes, _ = data.load_cache(cfg["data"]["cache_dir"])
    end = min(pd.Timestamp(args.end), settled_cutoff())
    result = evaluate(cfg, raw[raw.code.isin(codes)], opens, closes, args.start, end)
    path = Path("work/earnings.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    print(result["period"], "基準ETF", result["benchmark_return"], "最大下落", result["benchmark_dd"])
    for name, study in result["groups"].items():
        print(name, {k: v for k, v in study["account"].items() if k != "trades"})
        print(study["diagnostics"])
        for horizon, window in study["windows"].items():
            for kind in ("signal", "other"):
                print(horizon, kind, {k: v for k, v in window[kind].items() if k != "monthly"})
    print(path)


if __name__ == "__main__":
    main()
