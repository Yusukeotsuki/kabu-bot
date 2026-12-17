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

    def rank(self, closes: pd.DataFrame, benchmark: pd.Series) -> list[str] | None:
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


class RelativeStrength(Strategy):
    """個別シグナルだけの対照群。地合い版と同じ日・銘柄で計算する。"""
    name = "relative_strength"
    label = "相対強度"
    rebalance = "weekly"
    use_market = False

    def min_history(self):
        return 200

    def inspect(self, closes, benchmark):
        """地合い、銘柄ごとの根拠を同じ時点で出す。取得不足と弱気を区別する。"""
        b = benchmark.tail(205)
        history = b.where(np.isfinite(b) & (b > 0)).dropna().tail(200)
        panel = closes.tail(64)
        valid = (np.isfinite(panel) & (panel > 0)).all()
        prices = panel.loc[:, valid]
        market = {"regime": "unknown", "valid_stocks": prices.shape[1]}
        if (len(history) < 200 or len(panel) < 64 or not b.index.equals(closes.tail(205).index)
                or not b.index[[-1, -21, -64]].isin(history.index).all()
                or prices.shape[1] < self.params.get("min_valid", 1)):
            return market, {}

        last = prices.iloc[-1]
        breadth = float((last > prices.tail(50).mean()).mean())
        trend = float(b.iloc[-1] / history.mean() - 1)
        ret = float(b.iloc[-1] / b.iloc[-64] - 1)
        regime = ("strong" if trend > 0 and breadth >= 0.5 else
                  "weak" if trend <= 0 and breadth < 0.5 else "mixed")
        market.update(regime=regime, above_ma50_fraction=breadth,
                      benchmark_vs_ma200=trend, benchmark_return63=ret,
                      benchmark_return20=float(b.iloc[-1] / b.iloc[-21] - 1))
        momentum = last / prices.iloc[0] - 1
        short = last / prices.tail(20).mean() - 1
        eligible = momentum[(momentum > max(0, ret)) & (short > 0)]
        signals = {}
        for code in eligible.sort_values(ascending=False, kind="stable").index:
            signals[code] = {"close": float(last[code]), "return63": float(momentum[code]),
                             "excess63": float(momentum[code] - ret),
                             "vs_ma20": float(short[code])}
        return market, signals

    def rank(self, closes, benchmark):
        market, signals = self.inspect(closes, benchmark)
        if market["regime"] == "unknown":
            return None  # 観測不足で売買しない。既存の損失上限は有効。
        if self.use_market and market["regime"] != "strong":
            return []
        return list(signals)


class MarketStrength(RelativeStrength):
    name = "market_strength"
    label = "地合い確認つき相対強度"
    use_market = True


REGISTRY = {c.name: c for c in (Momentum, Reversal, LowVol, TrendMomentum,
                                RelativeStrength, MarketStrength)}


def build_all(cfg_strategies: dict) -> list[Strategy]:
    out = []
    for name, params in cfg_strategies.items():
        if name not in REGISTRY:
            raise KeyError(f"未知の戦略です: {name}")
        out.append(REGISTRY[name](**params))
    return out
