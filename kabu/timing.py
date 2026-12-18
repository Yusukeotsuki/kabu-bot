"""仮想通貨（crypto-bot）で検証した「勢い」のルールを、日本株の日足に当てはめる研究用の計算。

口座にも日々の模擬売買にも使わない。数字は `python -m kabu research` が出す。

もとのルールは crypto-bot の `cbot/momentum.py`。仮想通貨は休みなく動くので暦の日数で数えていたが、
株は営業日で数える。換算は結果を見る前に決めた：28・56・90日 → 20・40・60営業日、過去1年（365日）→ 245営業日。
200日平均と「5日持つ」は、そのまま営業日で数える。

- 判定に使うのは、その日の終値まで。売買は翌営業日の始値（先読みなし）。
- 1株未満も買える前提（100株単位は無視）。元手の小ささによる制約は入っていない。
- コストは片道で 手数料 + 約定のずれ。
"""

from __future__ import annotations

import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

TD = 245                              # 年間の営業日数の目安
LOOKBACKS = (20, 40, 60)              # 仮想通貨の 28・56・90日に当たる
WINDOW, TOP, HOLD, MA_DAYS, BAND = 245, 1 / 3, 5, 200, 0.05


# ---- 判定（どれも、その日の終値までしか見ない）----

def momentum_on(closes: np.ndarray, lookback: int = 20, window: int = WINDOW, top: float = TOP) -> np.ndarray:
    """直近 lookback 日の騰落率が、きょうを含む過去 window 個の同じ騰落率の上位 top に入っていれば 1。判定できない日は nan。"""
    c = np.asarray(closes, dtype=float)
    n = len(c)
    on = np.full(n, np.nan)
    if n < lookback + window:
        return on
    r = c[lookback:] / c[:-lookback] - 1
    w = sliding_window_view(r, window)
    k = int(window * (1 - top))                       # 並べたときの境目の位置
    on[lookback + window - 1:] = ((w <= w[:, -1:]).sum(axis=1) >= k + 1).astype(float)
    return on


def tranche_weights(on: np.ndarray, hold: int = HOLD) -> np.ndarray:
    """資金を hold 個に分け、毎日1つずつ判定して hold 日持つ。持ち高は「直近 hold 日のうち条件を満たした日の割合」。"""
    out = np.full(len(on), np.nan)
    if len(on) >= hold:
        out[hold - 1:] = sliding_window_view(on, hold).mean(axis=1)   # nan が1つでもあれば nan
    return out


def ensemble_weights(closes: np.ndarray, lookbacks=LOOKBACKS, window: int = WINDOW, top: float = TOP,
                     hold: int = HOLD) -> np.ndarray:
    """複数の日数で別々に判定し、持ち高の割合を平均する。"""
    return np.mean([tranche_weights(momentum_on(closes, n, window, top), hold) for n in lookbacks], axis=0)


def _sma(c: np.ndarray, days: int) -> np.ndarray:
    out = np.full(len(c), np.nan)
    if len(c) >= days:
        out[days - 1:] = sliding_window_view(c, days).mean(axis=1)
    return out


def sma_on(closes: np.ndarray, days: int = MA_DAYS) -> np.ndarray:
    c = np.asarray(closes, dtype=float)
    avg = _sma(c, days)
    return np.where(np.isnan(avg), np.nan, (c > avg).astype(float))


def regime_on(closes: np.ndarray, ma_days: int = MA_DAYS, lookback: int = 20) -> np.ndarray:
    """向き。+1: 終値が ma_days 日平均と lookback 日前の終値の両方より上、-1: 両方より下、0: どちらでもない。"""
    c = np.asarray(closes, dtype=float)
    avg = _sma(c, ma_days)
    past = np.full(len(c), np.nan)
    past[lookback:] = c[:-lookback]
    out = np.where(c > np.maximum(avg, past), 1.0, np.where(c < np.minimum(avg, past), -1.0, 0.0))
    return np.where(np.isnan(avg) | np.isnan(past), np.nan, out)


def gated(weights: np.ndarray, regime: np.ndarray) -> np.ndarray:
    """向きが上のときだけ weights を使い、それ以外は現金。"""
    out = np.where(regime == 1, weights, 0.0)
    return np.where(np.isnan(weights) | np.isnan(regime), np.nan, out)


# ---- 売買の計算 ----

def simulate(opens, closes, weights, cost: float, start: int, *, delay: int = 1, band: float = BAND) -> dict:
    """weights[t] は t 日の終値で決めた持ち高の割合。t+delay 日の始値でその割合に合わせる。

    小さなずれ（band 以内）では売買しない。equity は start 日からの各日の終値での資産（開始時を1とする）。
    """
    o, c, w = (np.asarray(x, dtype=float).tolist() for x in (opens, closes, weights))
    cash, units = 1.0, 0.0
    equity, trades, paid, exposure = [], 0, 0.0, 0.0
    for t in range(start, len(o)):
        target = w[t - delay]
        if target == target:                                  # nan でない
            total = cash + units * o[t]
            current = units * o[t] / total if total > 0 else 0.0
            if abs(target - current) > band or (target == 0 and units > 0):
                diff = target * total - units * o[t]
                if diff > 0:                                  # 買い：コスト込みで現金の範囲に収める
                    buy = min(diff, cash / (1 + cost))
                    units += buy / o[t]
                    cash -= buy * (1 + cost)
                    paid += buy * cost
                else:
                    units += diff / o[t]
                    cash += -diff * (1 - cost)
                    paid += -diff * cost
                trades += 1
        value = cash + units * c[t]
        equity.append(value)
        exposure += units * c[t] / value if value > 0 else 0.0
    return {"equity": equity, "trades": trades, "cost_paid": paid,
            "exposure": exposure / len(equity) if equity else 0.0}


def switching(opens, highs, closes, regime, weights, cost: float, start: int, *, buy: float, sell: float,
              gate: bool, stop: float | None = 0.05, interest: float = 0.0115 / TD, delay: int = 1,
              band: float = BAND) -> dict:
    """買い・空売り・現金を切り替える（1銘柄）。crypto-bot の `momentum.switching` を1銘柄ぶんに書き直したもの。

    - 買い：資産 × buy × weights。gate=True なら向きが上のときだけ。
    - 空売り：向きが下のとき、資産 × sell を建てる。向きが下でなくなれば始値で買い戻す。
      建値から stop だけ上がったら買い戻す（始値で超えていれば始値）。買い戻した日は建て直さない。
    - 空売りには、建値の金額に1営業日あたり interest の費用がかかる（貸株料）。逆日歩は入っていない。
    """
    o, h, c, reg, w = (np.asarray(x, dtype=float).tolist() for x in (opens, highs, closes, regime, weights))
    cash, units, short = 1.0, 0.0, None                       # short: (数量, 建値)
    path, trades, stops, paid, short_pnl = [], 0, 0, 0.0, 0.0
    n = len(o)
    for t in range(start, n):
        state, weight = reg[t - delay], w[t - delay]
        nav = cash + units * o[t] + (short[0] * (short[1] - o[t]) if short else 0.0)
        held = short is not None
        if short:
            q, e = short
            gap = stop is not None and o[t] >= e * (1 + stop)
            if gap or state != -1:
                fee = q * o[t] * cost
                cash += q * (e - o[t]) - fee
                short_pnl += q * (e - o[t]) - fee
                paid += fee
                short, trades, stops = None, trades + 1, stops + int(gap)
        target = buy * weight * nav if (state == 1 or not gate) else 0.0
        diff = target - units * o[t]
        if abs(diff) > band * buy * nav or (target == 0 and units > 0):
            fee = abs(diff) * cost
            cash -= diff + fee
            paid += fee
            units = target / o[t]
            trades += 1
        if sell and state == -1 and not held:
            q = sell * nav / o[t]
            fee = q * o[t] * cost
            cash -= fee
            short_pnl -= fee
            paid += fee
            short, trades = (q, o[t]), trades + 1
        if short:                                             # 日中：貸株料と損切り
            q, e = short
            fee = q * e * interest
            cash -= fee
            short_pnl -= fee
            paid += fee
            if stop is not None and h[t] >= e * (1 + stop):
                px = e * (1 + stop)
                fee = q * px * cost
                cash += q * (e - px) - fee
                short_pnl += q * (e - px) - fee
                paid += fee
                short, trades, stops = None, trades + 1, stops + 1
        if t == n - 1:                                        # 最終日の終値で全部手仕舞う
            if short:
                q, e = short
                fee = q * c[t] * cost
                cash += q * (e - c[t]) - fee
                short_pnl += q * (e - c[t]) - fee
                paid += fee
                short, trades = None, trades + 1
            if units:
                fee = units * c[t] * cost
                cash += units * c[t] - fee
                paid += fee
                units, trades = 0.0, trades + 1
        path.append(cash + units * c[t] + (short[0] * (short[1] - c[t]) if short else 0.0))
    return {"equity": path, "trades": trades, "stops": stops, "cost_paid": paid, "short_pnl": short_pnl}


def metrics(equity, base: float = 1.0) -> dict:
    """損益、年率、最大下落、シャープ（損益を値動きの荒さで割った数字。現金の金利は0として計算）。"""
    eq = np.asarray(equity, dtype=float)
    if len(eq) < 2:
        return {}
    rets = eq / np.concatenate([[base], eq[:-1]]) - 1
    peak = np.maximum.accumulate(np.concatenate([[base], eq]))[1:]
    sd = float(rets.std())
    total = float(eq[-1] / base)
    years = len(eq) / TD
    return {"return_pct": round((total - 1) * 100, 1),
            "cagr_pct": round((total ** (1 / years) - 1) * 100, 1) if total > 0 else None,
            "max_dd_pct": round(float((1 - eq / peak).max()) * 100, 1),
            "sharpe": round(float(rets.mean()) / sd * math.sqrt(TD), 2) if sd > 0 else None}
