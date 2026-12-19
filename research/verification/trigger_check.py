"""Compare a second implementation against PR 3 calculation logic on a local sample."""

import argparse

import numpy as np
import pandas as pd

from kabu import data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True)
    p.add_argument("--universe", required=True)
    p.add_argument("--volume", required=True)
    p.add_argument("--compare", action="store_true", help="PR 3 が取り込まれた環境で比較する")
    args = p.parse_args()
    o, c, _ = data.load_cache(args.cache)
    names = data.load_universe(args.universe).code.tolist()
    v = pd.read_csv(args.volume, index_col=0, parse_dates=True).loc[c.index, names]
    if args.compare:
        from kabu import trigger_study

        a = trigger_study.event_study(o, c, v, names, "2023-01-01")
    op = o[names].values
    cl = c[names].values
    vol = v[names].values
    if not (
        np.isfinite(cl).all()
        and np.isfinite(op).all()
        and np.isfinite(vol).all()
        and (cl > 0).all()
        and (op > 0).all()
        and (vol >= 0).all()
    ):
        raise ValueError("欠損等のない価格・出来高が必要です")
    if c.index.searchsorted("2023-01-01") < 61 or c.index[-1] < pd.Timestamp("2023-05-01"):
        raise ValueError("検算用の履歴が不足しています")
    for h in [1, 5, 20, 60]:
        results = {"up": [], "down": []}
        for i in range(c.index.searchsorted("2023-01-01"), len(c) - h):
            ret = cl[i] / cl[i - 1] - 1
            prev = cl[i - 60 : i] / cl[i - 61 : i - 1] - 1
            sd = prev.std(axis=0, ddof=1)
            sig = ((abs(ret) >= 3 * sd) & (sd > 0)) | (
                (vol[i] > 0)
                & (vol[i - 20 : i].mean(axis=0) > 0)
                & (vol[i] >= 3 * vol[i - 20 : i].mean(axis=0))
            )
            sig &= (vol[i - 19 : i + 1] * cl[i - 19 : i + 1]).mean(axis=0) >= 5e8
            change = cl[i + h] / op[i + 1] - 1
            for k, positive in [("up", ret > 0), ("down", ret < 0)]:
                results[k].extend((change - change.mean())[sig & positive])
        for k, l in results.items():
            print(k, h, len(l), round(np.mean(l) * 100, 5))
            if args.compare:
                baseline = a["kinds"][k][h]
                if len(l) != baseline["n"] or abs(np.mean(l) - baseline["mean"]) > 1e-10:
                    raise ValueError("件数または平均差が不一致です")


if __name__ == "__main__":
    main()
