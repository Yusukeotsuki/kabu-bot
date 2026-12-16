"""戦略。どれも「その日の終値までの株価表」を受け取り、買いたい順の銘柄リストを返す。

ここにあるのは教科書的な基準戦略で、仕組みが正しく動くかを確かめるためのもの。
勝てることを期待して置いているわけではない。
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd


def _d(s: str) -> date:
    return date.fromisoformat(s)


class Strategy:
    name = "base"
    label = "base"
    rebalance = "monthly"

    def __init__(self, **params):
        self.params = params
        self.rebalance = params.get("rebalance", self.rebalance)

    def is_rebalance_day(self, prev: str | None, today: str) -> bool:
        """月次は月が変わった最初の営業日、週次は週が変わった最初の営業日。"""
        if prev is None:
            return True
        p, t = _d(prev), _d(today)
        if self.rebalance == "weekly":
            return p.isocalendar()[:2] != t.isocalendar()[:2]
        return (p.year, p.month) != (t.year, t.month)

    def min_history(self) -> int:
        return 1

    def rank(self, closes: pd.DataFrame, benchmark: pd.Series) -> list[str]:
        raise NotImplementedError


class Momentum(Strategy):
    name = "momentum"
    label = "モメンタム"

    def min_history(self) -> int:
        return self.params.get("lookback", 126) + self.params.get("skip", 21) + 1

    def rank(self, closes, benchmark):
        lb, skip = self.params.get("lookback", 126), self.params.get("skip", 21)
        if len(closes) < lb + skip + 1:
            return []
        end = closes.iloc[-1 - skip]
        start = closes.iloc[-1 - skip - lb]
        ret = (end / start - 1).replace([np.inf, -np.inf], np.nan).dropna()
        return ret.sort_values(ascending=False).index.tolist()


class Reversal(Strategy):
    name = "reversal"
    label = "短期リバーサル"
    rebalance = "weekly"

    def min_history(self) -> int:
        return self.params.get("lookback", 5) + 1

    def rank(self, closes, benchmark):
        lb = self.params.get("lookback", 5)
        if len(closes) < lb + 1:
            return []
        ret = (closes.iloc[-1] / closes.iloc[-1 - lb] - 1)
        ret = ret.replace([np.inf, -np.inf], np.nan).dropna()
        return ret.sort_values(ascending=True).index.tolist()


class LowVol(Strategy):
    name = "lowvol"
    label = "低ボラティリティ"

    def min_history(self) -> int:
        return self.params.get("lookback", 60) + 1

    def rank(self, closes, benchmark):
        lb = self.params.get("lookback", 60)
        if len(closes) < lb + 1:
            return []
        window = closes.iloc[-lb - 1:]
        rets = window.pct_change(fill_method=None).iloc[1:]
        enough = rets.notna().sum() >= int(lb * 0.9)
        vol = rets.std()[enough].dropna()
        vol = vol[vol > 0]
        return vol.sort_values(ascending=True).index.tolist()


class TrendMomentum(Momentum):
    name = "trend_momentum"
    label = "トレンド確認つきモメンタム"

    def min_history(self) -> int:
        return max(super().min_history(), self.params.get("trend_window", 200))

    def rank(self, closes, benchmark):
        w = self.params.get("trend_window", 200)
        b = benchmark.dropna()
        if len(b) < w:
            return []
        if b.iloc[-1] < b.iloc[-w:].mean():
            return []                      # 相場全体が弱い間は現金で待つ
        return super().rank(closes, benchmark)


REGISTRY = {c.name: c for c in (Momentum, Reversal, LowVol, TrendMomentum)}


def build_all(cfg_strategies: dict) -> list[Strategy]:
    out = []
    for name, params in cfg_strategies.items():
        if name not in REGISTRY:
            raise KeyError(f"未知の戦略です: {name}")
        out.append(REGISTRY[name](**params))
    return out
