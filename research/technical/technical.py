"""Read-only technical queries for the CSV cache produced by kabu-bot."""
import argparse
from datetime import date
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def read(path, cutoff):
    data = pd.read_csv(path, index_col=0)
    data.index = pd.to_datetime(data.index, format="%Y-%m-%d", errors="raise")
    if data.index.hasnans:
        raise ValueError(f"日付が空です {path.name}")
    data = data.loc[data.index <= cutoff]
    if data.index.has_duplicates or not data.index.is_monotonic_increasing or data.index.hasnans:
        raise ValueError(f"日付の順序または重複を確認してください {path.name}")
    return data


def price(frame, code, dates):
    if code not in frame:
        raise ValueError(f"対象コードなし {code}")
    p = pd.to_numeric(frame[code].reindex(dates), errors="raise").astype(float)
    if not np.isfinite(p).all() or (p <= 0).any():
        raise ValueError(f"{code} 欠損または非正の価格")
    if p.pct_change(fill_method=None).abs().ge(.4 - 1e-12).any():
        raise ValueError(f"{code} 40%以上の価格変化あり。調整・単位を確認")
    return p


def indicators(p, window, volume=None):
    a = p.rolling(window).mean()
    delta = p - a
    prior = delta.shift()
    out = pd.DataFrame({"close": p, "day_pct": 100*p.pct_change(fill_method=None),
                        "ma": a, "gap_pct": 100*(p/a-1),
                        "ma_change20_pct": 100*(a/a.shift(20)-1),
                        "cross_up": (delta > 0) & (prior <= 0),
                        "cross_down": (delta < 0) & (prior >= 0),
                        "prior20_close_low": p.shift().rolling(20).min(),
                        "prior20_close_high": p.shift().rolling(20).max()})
    out["volume_ratio20"] = np.nan
    if volume is not None:
        v = pd.to_numeric(volume.reindex(p.index), errors="raise").astype(float)
        v = v.where(np.isfinite(v) & (v >= 0))
        base = v.shift().rolling(20).mean()
        out["volume_ratio20"] = v / base.where(base > 0)
    return out


def history(frame, opens, benchmark, signal, band, horizon, delay, bps, start):
    """Only closed observations up to the already truncated as-of date."""
    gap = frame.gap_pct
    inside = gap.abs() <= band + 1e-10
    flags = {"near": inside & (gap.shift().abs() > band + 1e-10),
             "up": frame.cross_up, "down": frame.cross_down}[signal]
    cost = ((10000-bps)/(10000+bps)) ** 2
    first = frame.index.searchsorted(start)
    rows, pending, blocked = [], [], 0
    available = -1
    for i in np.flatnonzero(flags.to_numpy()):
        if i < first:
            continue
        if i < available:
            blocked += 1
            continue
        available = i+horizon
        entry = i+1+delay
        end = entry+horizon
        day = frame.index[i].date().isoformat()
        if end >= len(frame):
            pending.append(day)
            continue
        def net(s):
            return 100*(cost*s.iloc[end]/s.iloc[entry]-1)
        row = dict(day=day, entry=str(frame.index[entry].date()),
                   exit=str(frame.index[end].date()), net_pct=net(opens))
        if benchmark is not None:
            row["benchmark_pct"] = net(benchmark)
            row["excess_pt"] = row["net_pct"]-row["benchmark_pct"]
        rows.append(row)
    summary = None
    if rows:
        values = pd.DataFrame(rows)
        r = values.net_pct
        summary = dict(mean_pct=r.mean(), median_pct=r.median(), worst_pct=r.min(),
                       wins=int((r > 0).sum()))
        if benchmark is not None:
            summary["benchmark_mean_pct"] = values.benchmark_pct.mean()
            summary["mean_excess_pt"] = values.excess_pt.mean()
    return dict(matured=len(rows), pending=pending, overlaps_skipped=blocked,
                summary=summary, events=rows)


def index_move(path, dates, us):
    x = read(path, dates[-1] - pd.Timedelta(days=int(us)))
    if len(x.columns) != 1:
        raise ValueError("指数CSVは日付と終値の2列にしてください")
    if us:
        idx = x.index.searchsorted(dates, side="left")-1
        if min(idx) < 0:
            raise ValueError("米国の確定終値が不足")
        chosen = x.index[idx]
    else:
        chosen = dates
    if (dates-chosen).days.max() > 7:
        raise ValueError("指数の更新を確認してください")
    s = price(x, x.columns[0], chosen)
    change = None if chosen[0] == chosen[1] else 100*(s.iloc[1]/s.iloc[0]-1)
    return dict(from_day=str(chosen[0].date()), to_day=str(chosen[1].date()), pct=change)


def query(args):
    root = args.cache
    cutoff = pd.Timestamp(args.asof)
    close = read(root/"close.csv", cutoff)
    if close.empty or close.index[-1] != cutoff:
        raise ValueError("指定日の価格なし。休場・キャッシュの最終日を確認")
    if not 2 <= args.ma <= 1000 or not 1 <= args.rows <= 500:
        raise ValueError("maは2〜1000、rowsは1〜500")
    if args.action == "study":
        if not args.start or not 1 <= args.horizon <= 250 or not 0 <= args.delay <= 20:
            raise ValueError("studyはstart必須。horizonは1〜250、delayは0〜20")
        if not 0 < args.band <= 100 or not 0 < args.bps <= 100:
            raise ValueError("bandとbpsは正の値で100以下")
        start = pd.Timestamp(args.start)
        i = close.index.searchsorted(start)
        if start > cutoff or i < args.ma:
            raise ValueError("開始日以前の移動平均用データが不足、または日付の逆転")
        begin = i-args.ma
    else:
        begin = len(close)-(args.rows-1 if args.action == "series" else 0)-args.ma-20
        if begin < 0:
            raise ValueError("移動平均と傾きに必要な日数が不足")
    days = close.index[begin:]
    p = price(close, args.code, days)
    vol = root/"volume.csv"
    v = read(vol, cutoff).get(args.code) if args.action != "study" and vol.exists() else None
    frame = indicators(p, args.ma, v)
    result = dict(mode=args.action, code=args.code, asof=str(args.asof), ma_days=args.ma,
                  research_only=True, adjusted_prices_assumed=True)
    if args.action == "study":
        op = read(root/"open.csv", cutoff)
        dates = close.index[i:]
        def aligned_open(code):
            return price(op, code, dates).reindex(days)
        ref = aligned_open(args.benchmark) if args.benchmark else None
        result.update(start=str(args.start), signal=args.signal, horizon=args.horizon,
                      delay=args.delay, commission_bps=args.bps, slippage_bps=args.bps,
                      benchmark=args.benchmark, band_pct=args.band if args.signal=="near" else None)
        result.update(history(frame, aligned_open(args.code), ref, args.signal, args.band,
                              args.horizon, args.delay, args.bps, start))
    else:
        subset = frame.tail(args.rows if args.action == "series" else 1).copy()
        subset.insert(0, "day", subset.index.strftime("%Y-%m-%d"))
        if args.benchmark:
            # Only the comparison window needs benchmark prices, even for a 200-day MA.
            bm = price(close, args.benchmark, days[-len(subset)-20:])
            subset["vs_benchmark20_pt"] = 100*(p/p.shift(20)-bm/bm.shift(20))
            result["benchmark"] = args.benchmark
        result["observations"] = json.loads(subset.to_json(orient="records", double_precision=7))
        if args.action == "snapshot":
            result["other_ma"] = {}
            for w in (5, 25, 75, 200):
                if len(close) < w+20:
                    result["other_ma"][str(w)] = None
                    continue
                item = indicators(price(close, args.code, close.index[-w-20:]), w)
                result["other_ma"][str(w)] = json.loads(item.iloc[-1:][
                    ["ma","gap_pct","ma_change20_pct","cross_up","cross_down"]
                ].to_json(orient="records", double_precision=7))[0]
            if args.nikkei:
                result["nikkei"] = index_move(args.nikkei, days[-2:], False)
            if args.nasdaq:
                result["nasdaq"] = index_move(args.nasdaq, days[-2:], True)
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("action", choices=["snapshot", "series", "study"])
    p.add_argument("code")
    p.add_argument("--asof", type=date.fromisoformat, required=True)
    p.add_argument("--cache", type=Path, default=Path("data_cache"))
    p.add_argument("--ma", type=int, default=200)
    p.add_argument("--benchmark")
    p.add_argument("--rows", type=int, default=20)
    p.add_argument("--nikkei", type=Path)
    p.add_argument("--nasdaq", type=Path)
    p.add_argument("--start", type=date.fromisoformat)
    p.add_argument("--signal", choices=["up","down","near"], default="near")
    p.add_argument("--band", type=float, default=2)
    p.add_argument("--horizon", type=int, default=20)
    p.add_argument("--delay", type=int, default=0)
    p.add_argument("--bps", type=float, default=10)
    return p


if __name__ == "__main__":
    try:
        args = parser().parse_args()
        if args.action != "snapshot" and (args.nikkei or args.nasdaq):
            raise ValueError("外部指数CSVはsnapshotで指定")
        print(json.dumps(query(args), ensure_ascii=False, allow_nan=False, indent=2))
    except (ValueError, OSError, KeyError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        sys.exit(2)
