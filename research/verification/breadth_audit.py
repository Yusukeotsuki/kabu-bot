"""Independent F-020 calculation. Local inputs only. Run from the repository root."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def audit(op, cl, start, end, *, bps=10, delay=0, strict=False):
    """End limits signal dates. Input frames are already truncated at the observation cutoff."""
    if not op.index.equals(cl.index) or not op.columns.equals(cl.columns):
        raise ValueError("始値と終値の行・列が一致しません")
    dates = cl.index
    if not dates.is_unique or not dates.is_monotonic_increasing or dates.hasnans:
        raise ValueError("日付の順序または重複")
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    first = dates.searchsorted(start)
    if first < 25 or end > dates[-1] or start > end:
        raise ValueError("期間不足、開始前に25営業日必要")
    if not cl.columns.is_unique or len(cl.columns) != 122 or '1306' in cl:
        raise ValueError("当初122銘柄のみを指定")
    for x in (op, cl):
        if (x <= 0).any().any() or np.isinf(x.to_numpy()).any():
            raise ValueError("価格が不正です")
    # Use a direct window and integer cross-products, independent of breadth_check.py.
    prices = cl.to_numpy(dtype=float)
    opens = op.to_numpy(dtype=float)
    cost = ((10000 - bps) / (10000 + bps)) ** 2
    events, pending, missing, base = [], [], [], []
    prev, last = None, -20
    for i in range(first - 1, dates.searchsorted(end, side="right")):
        avg = prices[i-24:i+1].mean(axis=0)
        valid = np.isfinite(avg)
        n = int(valid.sum())
        low = prices[i] <= 0.97 * avg
        k = int(low.sum())
        above = k * 122 >= 37 * n if n >= 60 else None
        hit = prev is False and above is True and i - last >= 20
        prev = above
        if hit:
            last = i
        if i < first or above is None:
            continue
        d = str(dates[i].date())
        buy, sell = i + 1 + delay, i + 21 + delay
        if sell >= len(dates):
            if hit:
                pending.append(d)
            continue
        available = np.isfinite(opens[buy]) & np.isfinite(opens[sell])
        if strict:
            available &= valid
            # Do not silently drop an eligible name with an unknown outcome.
            if not np.array_equal(available, valid):
                if hit:
                    missing.append(d)
                continue
        if available.sum() < 60:
            if hit:
                missing.append(d)
            continue
        r = 100 * (cost * opens[sell] / opens[buy] - 1)
        equal = float(r[available].mean())
        base.append(equal)
        if hit:
            selected = low & available
            events.append(dict(day=d, names=n, low_count=k, equal_count=int(available.sum()),
                               entry=str(dates[buy].date()), exit=str(dates[sell].date()),
                               equal=equal, low=float(r[selected].mean()) if selected.any() else None))
    def mean(xs):
        return float(np.mean(xs)) if xs else None
    eq = [e['equal'] for e in events]
    paired = [e for e in events if e['low'] is not None]
    return dict(start=str(start.date()), end=str(end.date()), asof=str(dates[-1].date()),
                strict=strict, bps=bps, delay=delay, base_days=len(base), base_pct=mean(base),
                matured=len(eq), paired=len(paired), equal_pct=mean(eq),
                low_pct=mean([e['low'] for e in paired]),
                low_minus_equal_pt=mean([e['low'] - e['equal'] for e in paired]),
                equal_minus_base_pt=mean(eq) - mean(base) if eq else None,
                pending=pending, missing=missing, events=events)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache', type=Path)
    p.add_argument('--start', required=True)
    p.add_argument('--end', required=True)
    p.add_argument('--asof', required=True)
    p.add_argument('--verify-cache', action='store_true', help='PR #9 の data_cache_verify 形式')
    p.add_argument('--strict', action='store_true', help='判定可能銘柄で固定し、分母に欠測がある日を除く')
    p.add_argument('--delay', type=int, choices=(0, 1), default=0)
    p.add_argument('--bps', type=int, choices=(10, 20), default=10)
    a = p.parse_args()
    cutoff = pd.Timestamp(a.asof)
    trimmed = None
    if a.verify_cache:
        from kabu import research
        frames, _ = research.load(a.cache)
        assets, issues = research.assets(frames, cutoff, max_ratio=1.6)
        trimmed = issues['trimmed']
        op, cl = (pd.DataFrame({c: df[f] for c, df in assets.items()},
                               index=issues['calendar']) for f in ('o', 'c'))
    else:
        def read(name):
            df = pd.read_csv(a.cache / (name + '.csv'), index_col=0, parse_dates=True)
            return df.drop(columns=['1306'], errors='ignore').loc[lambda x: x.index <= cutoff]
        op, cl = read('open'), read('close')
        for x in (op, cl):
            if x.isna().any().any() or x.pct_change(fill_method=None).abs().ge(.4).any().any():
                raise ValueError("欠測・40%以上の変化あり。入力を点検してください")
    if cl.empty or cl.index[-1] != cutoff:
        raise ValueError("指定した観測日がありません")
    result = audit(op, cl, a.start, a.end, bps=a.bps, delay=a.delay, strict=a.strict)
    print(json.dumps(dict(trimmed=trimmed, **result), ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
