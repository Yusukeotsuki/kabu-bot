"""売買シミュレーター。

1日ごとに step() を呼ぶ。順番は固定:
  1. 前日までに決めた注文を、今日の始値で約定させる
  2. 今日の終値で資産を評価する
  3. 損失上限を確認する
  4. 今日の終値までの情報で決めた新しい注文を、翌営業日用に保留する

注文は必ず「決めた日の翌営業日の始値」で約定するので、未来の値段を
先に見て売買することは構造上できない。

状態はすべて self.state（JSONにできる辞書）に入っている。
バックテストも日々の模擬売買も、同じこのクラスを使う。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class Costs:
    commission_bps: float
    slippage_bps: float

    @property
    def commission(self) -> float:
        return self.commission_bps / 10_000

    @property
    def slippage(self) -> float:
        return self.slippage_bps / 10_000


@dataclass(frozen=True)
class Risk:
    max_positions: int
    max_position_weight: float
    max_drawdown_stop: float


def _valid(px) -> bool:
    return px is not None and isinstance(px, (int, float)) and math.isfinite(px) and px > 0


class Simulator:
    def __init__(self, initial_cash: float, lot_size: int, costs: Costs, risk: Risk,
                 state: dict | None = None):
        self.lot = int(lot_size)
        self.costs = costs
        self.risk = risk
        self.state = state if state is not None else {
            "initial_cash": float(initial_cash),
            "cash": float(initial_cash),
            "positions": {},        # code -> {"shares": int, "avg_cost": float}
            "pending_sells": [],    # [code]
            "pending_buys": [],     # [[code, target_value]]
            "last_close": {},       # code -> 直近の有効な終値
            "peak": float(initial_cash),
            "halted": False,
            "halted_on": None,
            "last_date": None,
            "history": [],          # [[date, equity, cash]]
            "trades": [],
            "costs_paid": 0.0,
        }

    # ---- 参照用 ----
    @property
    def halted(self) -> bool:
        return self.state["halted"]

    @property
    def last_date(self) -> str | None:
        return self.state["last_date"]

    def equity(self) -> float:
        s = self.state
        value = sum(p["shares"] * s["last_close"].get(c, p["avg_cost"])
                    for c, p in s["positions"].items())
        return s["cash"] + value

    # ---- 1日進める ----
    def step(self, date: str, opens: Mapping[str, float], closes: Mapping[str, float],
             ranked: list[str] | None = None) -> float:
        s = self.state
        if s["last_date"] is not None and date <= s["last_date"]:
            raise ValueError(f"{date} は処理済みです（最終処理日 {s['last_date']}）")

        self._fill_sells(date, opens)
        self._fill_buys(date, opens)

        for code in s["positions"]:
            px = closes.get(code)
            if _valid(px):
                s["last_close"][code] = float(px)
        equity = self.equity()
        s["history"].append([date, round(equity, 2), round(s["cash"], 2)])
        s["peak"] = max(s["peak"], equity)
        s["last_date"] = date

        drawdown = 1 - equity / s["peak"]
        if not s["halted"] and drawdown >= self.risk.max_drawdown_stop:
            s["halted"] = True
            s["halted_on"] = date
            s["pending_sells"] = list(s["positions"].keys())
            s["pending_buys"] = []

        if ranked is not None and not s["halted"]:
            self._plan(equity, closes, ranked)
        return equity

    # ---- 内部処理 ----
    def _fill_sells(self, date: str, opens: Mapping[str, float]) -> None:
        s = self.state
        remaining = []
        for code in s["pending_sells"]:
            pos = s["positions"].get(code)
            if pos is None:
                continue
            px = opens.get(code)
            if not _valid(px):
                remaining.append(code)   # 値段がない日は翌日に持ち越す
                continue
            fill = float(px) * (1 - self.costs.slippage)
            gross = pos["shares"] * fill
            fee = gross * self.costs.commission
            s["cash"] += gross - fee
            s["costs_paid"] += fee + pos["shares"] * float(px) * self.costs.slippage
            pnl = gross - fee - pos["shares"] * pos["avg_cost"]
            s["trades"].append({"date": date, "code": code, "side": "sell",
                                "shares": pos["shares"], "price": round(fill, 4),
                                "pnl": round(pnl, 2)})
            del s["positions"][code]
            s["last_close"].pop(code, None)
        s["pending_sells"] = remaining

    def _fill_buys(self, date: str, opens: Mapping[str, float]) -> None:
        s = self.state
        for code, target_value in s["pending_buys"]:
            if code in s["positions"]:
                continue
            if len(s["positions"]) >= self.risk.max_positions:
                break
            px = opens.get(code)
            if not _valid(px):
                continue                 # 買いは持ち越さず取り消す
            fill = float(px) * (1 + self.costs.slippage)
            unit_cost = fill * (1 + self.costs.commission)
            budget = min(float(target_value), s["cash"])
            shares = int(math.floor(budget / (unit_cost * self.lot))) * self.lot
            if shares <= 0:
                continue
            s["cash"] -= shares * unit_cost
            s["costs_paid"] += shares * (unit_cost - float(px))
            s["positions"][code] = {"shares": shares, "avg_cost": unit_cost}
            s["last_close"][code] = float(px)
            s["trades"].append({"date": date, "code": code, "side": "buy",
                                "shares": shares, "price": round(fill, 4), "pnl": None})
        s["pending_buys"] = []

    def _plan(self, equity: float, closes: Mapping[str, float], ranked: list[str]) -> None:
        """順位表の上から、買える銘柄を上限数まで選んで翌日の注文にする。"""
        s = self.state
        n = self.risk.max_positions
        weight = min(1 / n, self.risk.max_position_weight)
        target_value = equity * weight
        est = (1 + self.costs.slippage) * (1 + self.costs.commission) * self.lot
        targets: list[str] = []
        for code in ranked:
            if len(targets) >= n:
                break
            if code in s["positions"]:
                targets.append(code)
                continue
            px = closes.get(code)
            if not _valid(px):
                continue
            if math.floor(target_value / (float(px) * est)) >= 1:
                targets.append(code)
        s["pending_sells"] = [c for c in s["positions"] if c not in targets]
        s["pending_buys"] = [[c, round(target_value, 2)] for c in targets
                             if c not in s["positions"]]
