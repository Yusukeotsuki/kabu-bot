"""決算後の押し目とテーマ内の上昇の広がりを独立して測る。発注なし。"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from kabu import data
from . import events as earnings
from .common import local_path, clean_prices
from kabu.runner import load_config, new_sim, settled_cutoff

# 株探 2024-12-31 https://s.kabutan.jp/news/n202412310100
THEMES = {
    "AI": ["9984", "6701", "6702", "3778", "3993"],
    "半導体": ["8035", "6857", "6146", "6920", "6526"],
    "防衛": ["7011", "7013", "7012", "6503", "5631"],
}
WAIT, HOLD = 5, 15


def classify(closes, event):
    """開示後の第5営業日引けまでの情報で判定。判定前は発注できない。"""
    day, code = event["day"], event["code"]
    i = closes.index.get_loc(day)
    if i + WAIT >= len(closes):
        return "pending", None
    path = closes[code].iloc[i : i + WAIT + 1]
    decision = path.index[-1]
    if not (np.isfinite(path) & (path > 0)).all():
        return "missing", decision
    # 初日から4日目までの終値の高値から反落しても発表日終値を保っていること。
    if path.iloc[0] < path.iloc[-1] < path.iloc[1:-1].max():
        return "pullback", decision
    return "other", decision


def rollup(rows):
    stats = earnings.describe(rows)
    valid = [r for r in rows if r["status"] == "ok"]
    means = [x["excess"] for x in stats["monthly"].values()]
    stats["equal_month"] = float(np.mean(means)) if means else None
    if valid:
        stats["dates"] = len({x["day"] for x in valid})
    return stats


def study(cfg, raw, opens, closes):
    """同じ銘柄・開示の15営業日比較と、保有枠のある時系列運用を分離する。"""
    benchmark = cfg["data"]["benchmark"]
    costs = new_sim(cfg).costs
    start, end = closes.index[[0, -1]]
    events = []
    for label in ("quarter", "forecast", "annual"):
        sub = raw[raw.kind == label].copy()
        if sub.empty:
            continue
        if label == "annual":
            # 四半期単体の実績と年度の実績は混ぜず、それぞれ前年同期だけと比較。
            sub["kind"] = "quarter"
        for e in earnings.signals(sub, start, end):
            if e["hit"]:
                events.append({**e, "group": label})
    if not raw.kind.isin(["forecast", "quarter", "annual"]).all() or not events:
        raise ValueError("開示の種類または有効件数を確認してください")
    if any(e["day"] not in closes.index or e["code"] not in closes for e in events):
        raise ValueError("開示日または対象銘柄が価格表にありません")
    result = {}
    for group in sorted({e["group"] for e in events}):
        sample = [e for e in events if e["group"] == group]
        fast = earnings.outcomes(sample, opens, benchmark, costs, HOLD)
        slow = earnings.outcomes(sample, opens, benchmark, costs, HOLD, delay=WAIT)
        matched = {"immediate": [], "wait": [], "pullback": [], "other": []}
        orders = {"immediate": sample, "wait": [], "pullback": []}
        rows = []
        for e, f, s in zip(sample, fast, slow, strict=True):
            branch, decision = classify(closes, e)
            if decision is not None:
                delayed = {**e, "day": decision}
                orders["wait"].append(delayed)
                if branch == "pullback":
                    orders["pullback"].append(delayed)
            status = next(
                (v for v in ("pending", "missing") if v in (branch, f["status"], s["status"])), "ok"
            )
            rows.append(
                {
                    "code": e["code"],
                    "day": s["day"],
                    "status": status,
                    "branch": branch,
                    "decision": None if decision is None else str(decision.date()),
                    "immediate": f,
                    "wait": s,
                }
            )
            if status == "ok":
                matched["immediate"].append(f)
                matched["wait"].append(s)
                matched[branch].append(s)
        accounts = {}
        for scale in (1, 2):
            initial = cfg["account"]["initial_cash"] * scale
            settings = {**cfg, "account": {**cfg["account"], "initial_cash": initial}}
            accounts[str(initial)] = {
                key: earnings.account(settings, v, opens, closes, hold=HOLD) for key, v in orders.items()
            }
            # 事後診断。利益上位を先に取り除いて保有枠と資金を再計算。
            pnl = Counter()
            for trade in accounts[str(initial)]["wait"]["trades"]:
                if trade["side"] == "sell":
                    pnl[trade["code"]] += trade["pnl"]
            exclude = [k for k, v in pnl.most_common(2) if v > 0]
            if len(exclude) == 2:
                subset = [e for e in orders["wait"] if e["code"] not in exclude]
                replay = earnings.account(settings, subset, opens, closes, hold=HOLD)
                accounts[str(initial)]["omit_two"] = {**replay, "excluded": exclude}
        result[group] = {
            "events": len(rows),
            "pending": sum(r["status"] == "pending" for r in rows),
            "missing": sum(r["status"] == "missing" for r in rows),
            "matched": {k: rollup(v) for k, v in matched.items()},
            "accounts": accounts,
            "rows": rows,
        }
    return result


def theme_signal(history, turnover, members, benchmark):
    """当日を含む5日とその直前20日の売買代金を比較。純流入額は推定しない。"""
    c = history.reindex(columns=[benchmark] + members).tail(25)
    t = turnover.reindex(index=c.index, columns=members)
    if len(c) < 25 or not all((np.isfinite(x) & (x > 0)).all().all() for x in [c, t]):
        return None
    rel = c.iloc[-1] / c.iloc[-21]
    breadth = int((rel[members] > rel[benchmark]).sum())
    ratio = float((t.tail(5).mean() / t.iloc[:20].mean()).median())
    return {"breadth": breadth, "turnover_ratio": ratio, "active": breadth >= 3 and ratio > 1}


def themes(cfg, opens, closes, turnover, start):
    if start <= pd.Timestamp("2024-12-31"):
        raise ValueError("テーマ選定前の期間は評価できません")
    benchmark = cfg["data"]["benchmark"]
    costs = new_sim(cfg).costs
    result = {}
    for name, members in THEMES.items():
        if not set(members) <= set(turnover.columns) & set(closes.columns):
            raise ValueError(f"{name}の構成銘柄が不足しています")
        rows = []
        for d in closes.index[closes.index >= start]:
            signal = theme_signal(closes.loc[:d], turnover.loc[:d], members, benchmark)
            row = {"day": str(d.date()), "code": name}
            rows.append(row)
            if signal is None:
                row["status"] = "unavailable"
                continue
            row.update(signal)
            basket = earnings.outcomes(
                [{"day": d, "code": k} for k in members], opens, benchmark, costs, 5
            )
            row["status"] = next((x["status"] for x in basket if x["status"] != "ok"), "ok")
            if row["status"] == "ok":
                row.update(
                    entry=basket[0]["entry"],
                    exit=basket[0]["exit"],
                    benchmark=basket[0]["benchmark"],
                    net=float(np.mean([x["net"] for x in basket])),
                    excess=float(np.mean([x["excess"] for x in basket])),
                )

        def summarize(part):
            metrics = rollup(part)
            # ここでの標本は銘柄数でなく5銘柄で1回の観測。
            metrics.pop("codes")
            return metrics

        # 5営業日ごとの起算日依存を調べる。重複する系列は合算しない。
        offsets = [summarize([x for x in rows[i::5] if x.get("active") is True]) for i in range(5)]
        rows = rows[::5]
        result[name] = {
            "active_by_offset": offsets,
            "members": members,
            "rows": rows,
            "unavailable": sum(x["status"] == "unavailable" for x in rows),
            "active": summarize([x for x in rows if x.get("active") is True]),
            "other": summarize([x for x in rows if x.get("active") is False]),
            "latest": theme_signal(closes, turnover, members, benchmark),
        }
    return result


def evaluate(cfg, opens, closes, start, end, raw=None, turnover=None):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if raw is None and turnover is None:
        raise ValueError("開示または売買代金が必要です")
    if not all(0 < x < 10000 for x in cfg["costs"].values()):
        raise ValueError("コストを確認してください")
    for frame in (opens, closes, turnover):
        if frame is not None and (not frame.index.is_unique or not frame.index.is_monotonic_increasing):
            raise ValueError("日付は昇順・一意である必要があります")
    if not opens.index.equals(closes.index) or start > end or closes.empty or closes.index[0] >= start:
        raise ValueError("価格日付・期間を確認してください")
    o, c, masked = clean_prices(opens, closes.loc[:end])
    b = c.loc[start:, cfg["data"]["benchmark"]]
    if b.empty or b.iloc[[0, -1]].isna().any():
        raise ValueError("期間端の基準価格が不足しています")
    result = {
        "period": [str(b.index[0].date()), str(b.index[-1].date())],
        "masked": len(masked),
        "benchmark_return": float(b.iloc[-1] / b.iloc[0] - 1),
        "benchmark_dd": float((1 - b / b.cummax()).max()),
        "rules": {k: cfg[k] for k in ("costs", "risk", "account")},
    }
    if raw is not None:
        result["events"] = study(cfg, raw, o.loc[start:], c.loc[start:])
    if turnover is not None:
        result["themes"] = themes(cfg, o, c, turnover, start)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="config.toml")
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--csv", type=Path)
    p.add_argument("--turnover", type=Path)
    p.add_argument("--out", type=Path, default=Path("work/continuation.json"))
    args = p.parse_args()
    if not (args.csv or args.turnover):
        p.error("--csv または --turnover が必要です")
    cfg = load_config(args.config)
    o, c, _ = data.load_cache(cfg["data"]["cache_dir"])
    raw = pd.read_csv(args.csv, dtype={"code": str}) if args.csv else None
    t = pd.read_csv(args.turnover, index_col=0, parse_dates=True) if args.turnover else None
    result = evaluate(cfg, o, c, args.start, min(pd.Timestamp(args.end), settled_cutoff()), raw, t)
    args.out = local_path(args.out)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(args.out, result["period"])


if __name__ == "__main__":
    main()
