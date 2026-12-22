"""提案009の点検：使った期間の始値に、異常値がないか（件数だけ。成績は計算しない）。Claude、2026-12-23

提案009は、異常値を除く前の始値を使っていた。除いたあとの表（lab.load）と違うマスを数える。
    tools/lab.sh research/lab/guidance_prices.py
"""
import numpy as np

from kabu import lab, research
from kabu.runner import load_config, settled_cutoff


def main():
    cfg = load_config()
    p = lab.load(cfg, cutoff=settled_cutoff())
    frames, _ = research.load(lab.settings(cfg)["cache_dir"])
    codes = p.codes("original")
    raw = frames["Open"].where(frames["Open"] > 0).reindex(index=p.opens.index, columns=codes)
    for a, b in (("2025-01-20", "2025-06-10"), ("2026-01-20", "2026-07-15")):
        r, c = raw.loc[a:b], p.opens[codes].loc[a:b]
        jump = (r / r.shift(1)).replace([np.inf, -np.inf], np.nan)
        print(f"{a}〜{b}：{len(r)}営業日 × {len(codes)}銘柄。除かれたマス {int((r.notna() & c.isna()).sum().sum())}、値が違うマス "
              f"{int(((r - c).abs() > 1e-6 * c).sum().sum())}、欠け {int(r.isna().sum().sum())}、"
              f"1日で1.3倍以上 {int((jump >= 1.3).sum().sum())}、0.77倍以下 {int((jump <= 1 / 1.3).sum().sum())}")


if __name__ == "__main__":
    main()
