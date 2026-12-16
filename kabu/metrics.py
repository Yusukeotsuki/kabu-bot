"""成績指標。資産の推移（日次）と売買記録から計算する。"""

from __future__ import annotations

import math
from datetime import date

TRADING_DAYS = 245  # 日本市場の年間営業日数の目安


def compute_metrics(history: list, trades: list, costs_paid: float, initial: float) -> dict:
    if not history:
        return {}
    equity = [h[1] for h in history]
    final = equity[-1]
    total_return = final / initial - 1

    d0, d1 = date.fromisoformat(history[0][0]), date.fromisoformat(history[-1][0])
    years = max((d1 - d0).days, 1) / 365.25
    cagr = (final / initial) ** (1 / years) - 1 if final > 0 and len(equity) > 20 else None

    rets = [equity[i] / equity[i - 1] - 1 for i in range(1, len(equity)) if equity[i - 1] > 0]
    vol = sharpe = None
    if len(rets) > 20:
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
        sd = math.sqrt(var)
        vol = sd * math.sqrt(TRADING_DAYS)
        sharpe = mean / sd * math.sqrt(TRADING_DAYS) if sd > 0 else None

    peak, max_dd = equity[0], 0.0
    for v in equity:
        peak = max(peak, v)
        max_dd = max(max_dd, 1 - v / peak)

    sells = [t for t in trades if t["side"] == "sell"]
    wins = sum(1 for t in sells if t["pnl"] is not None and t["pnl"] > 0)
    return {
        "final_equity": round(final),
        "total_return": total_return,
        "cagr": cagr,
        "volatility": vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "n_trades": len(trades),
        "n_closed": len(sells),
        "win_rate": wins / len(sells) if sells else None,
        "costs_paid": round(costs_paid),
        "days": len(equity),
    }
