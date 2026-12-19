"""好決算から5営業日待つ案を固定して崩す。運用設定には書き込まない。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from kabu import data
from . import events as earnings
from .common import local_path, clean_prices, digest, require
from kabu.runner import load_config, settled_cutoff

# (判定までの日数, 保有日数, コスト倍率)。最良条件を選ばない。
CASES = {
    "next_open": (0, 15, 1),
    "base": (5, 15, 1),
    "cost_x2": (5, 15, 2),
    "late": (6, 15, 1),
    "early": (4, 15, 1),
    "shorter": (5, 10, 1),
    "longer": (5, 20, 1),
    "late_cost_x2": (6, 15, 2),
}


def growth(raw, start, end, kind="quarter"):
    sample = raw.loc[raw.kind == kind].copy()
    sample["kind"] = "quarter"
    return [x for x in earnings.signals(sample, start, end) if x["hit"]]


def delayed(events, dates, lag):
    """保有終了の可否で注文を絞らない。"""
    out = []
    for e in events:
        i = dates.get_loc(e["day"]) + lag
        if i < len(dates):
            out.append({**e, "day": dates[i]})
    return out


def audit(cfg, raw, opens, closes, codes, start, end, kind="quarter"):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    bench = cfg["data"]["benchmark"]
    require(
        kind in ("quarter", "annual") and codes and len(codes) == len(set(codes)) and bench not in codes,
        "対象銘柄または開示の種別が不正です",
    )
    require(
        closes.index.equals(opens.index)
        and closes.index.is_unique
        and closes.index.is_monotonic_increasing
        and len(closes)
        and closes.index[0] < start,
        "価格日付を確認してください",
    )
    require(all(0 < x < 5000 for x in cfg["costs"].values()), "コストが不正です")
    o, c, masked = clean_prices(opens, closes.loc[:end, [bench, *codes]])
    c = c.loc[start:]
    require(len(c) > 26 and c[bench].iloc[[0, -1]].notna().all(), "期間または基準価格が不足しています")
    require(c[codes].notna().all().all(), "全銘柄の均等保有を計算できません")
    o = o.loc[c.index]
    events = growth(raw[raw.code.isin(codes)], start, c.index[-1], kind)
    require(
        events and all(e["day"] in c.index for e in events), "有効な開示と価格日付を確認してください"
    )
    curves = {
        "equal": (c[codes] / c[codes].iloc[0]).mean(axis=1),
        "index": c[bench].ffill() / c[bench].iloc[0],
    }
    benchmarks = {
        key: {"total_return": float(v.iloc[-1] - 1), "max_drawdown": float((1 - v / v.cummax()).max())}
        for key, v in curves.items()
    }
    # 全ケースが成熟している共通開示のみ。模擬口座の注文には使わない。
    max_end = max(lag + hold + 1 for lag, hold, _ in CASES.values())
    mature = [x for x in events if c.index.get_loc(x["day"]) + max_end < len(c)]
    complete_opens = o[[bench, *codes]].notna().all(axis=1).to_numpy()

    def complete(event):
        entry = c.index.get_loc(event["day"]) + 1
        return all(
            complete_opens[entry + lag] and complete_opens[entry + lag + hold]
            for lag, hold, _ in CASES.values()
        )

    ready = len(mature)
    mature = [e for e in mature if complete(e)]
    tests = {}
    for label, (lag, hold, mult) in CASES.items():
        settings = {**cfg, "costs": {k: v * mult for k, v in cfg["costs"].items()}}
        sim = earnings.new_sim(settings)
        orders = delayed(events, c.index, lag)
        result = earnings.account(settings, orders, o, c, hold=hold)
        result.pop("trades")
        raw_windows = earnings.outcomes(mature, o, bench, sim.costs, hold, delay=lag)
        # 別計算。手数料込みで1株を買い換金した手取りと、同日同額で持つ全銘柄を比較。
        diffs = []
        for ev, row in zip(mature, raw_windows, strict=True):
            i = c.index.get_loc(ev["day"]) + lag + 1
            p, q = o.iloc[i], o.iloc[i + hold]
            require(
                row["status"] == "ok" and p[codes].notna().all() and q[codes].notna().all(),
                "比較窓に価格不足があります",
            )
            buy = p[ev["code"]] * (1 + sim.costs.slippage) * (1 + sim.costs.commission)
            sell = q[ev["code"]] * (1 - sim.costs.slippage) * (1 - sim.costs.commission)
            require(
                row["entry"] == str(p.name.date())
                and row["exit"] == str(q.name.date())
                and np.isclose(sell / buy - 1, row["net"], rtol=0, atol=1e-12),
                "売買日または手取りが再計算と不一致です",
            )
            diffs.append(float(sell / buy - (q[codes] / p[codes]).mean()))
        result.update(
            lag=lag,
            hold=hold,
            cost_multiplier=mult,
            vs_equal=float(np.mean(diffs)) if diffs else None,
            vs_index=earnings.describe(raw_windows)["mean_excess"],
        )
        tests[label] = result
    return {
        "start": str(c.index[0].date()),
        "end": str(c.index[-1].date()),
        "n_codes": len(codes),
        "kind": kind,
        "events": len(events),
        "matched": len(mature),
        "pending": len(events) - ready,
        "missing": ready - len(mature),
        "masked_prices": len(masked),
        "benchmarks": benchmarks,
        "cases": tests,
        "spec": digest(CASES),
        "settings": {k: cfg[k] for k in ("account", "costs", "risk")},
        "historical_only": True,
        "promotion": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.toml")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--kind", choices=("quarter", "annual"), default="quarter")
    parser.add_argument("--out", type=Path, default=Path("work/challenge.json"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    o, c, _ = data.load_cache(cfg["data"]["cache_dir"])
    codes = data.load_universe(cfg["data"]["universe_file"]).code.tolist()
    raw = pd.read_csv(args.csv, dtype={"code": str})
    result = audit(
        cfg, raw, o, c, codes, args.start, min(settled_cutoff(), pd.Timestamp(args.end)), args.kind
    )
    args.out = local_path(args.out)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(args.out, result["matched"], result["benchmarks"])


if __name__ == "__main__":
    main()
