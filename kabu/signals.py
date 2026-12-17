"""きっかけの検出。毎営業日の引け後に、その日の終値と出来高だけから機械的に拾う。

きっかけは「調べる理由」であって「買う理由」ではない。数字は、始める前に決めて固定したもの。
  値動き：その日の騰落が、直前60営業日の日々の騰落の荒さ（標準偏差）の3倍以上
  出来高：その日の出来高が、直前20営業日の平均の3倍以上
売買の薄い銘柄（直近20営業日の売買代金の平均が5億円未満）は、きっかけが出ても買わない。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SIGMA_DAYS, SIGMA_MIN, MOVE_Z = 60, 40, 3.0
VOL_DAYS, VOL_MIN, VOL_MULT = 20, 15, 3.0
MIN_TURNOVER = 5e8                     # 円。これ未満は「売買が薄い」
TREND_DAYS = 200


def detect(closes: pd.DataFrame, volumes: pd.DataFrame | None, universe: list[str], asof) -> list[dict]:
    """asof の終値時点でのきっかけ。asof より後の値は使わない。値動きの大きい順に並べて返す。"""
    asof = pd.Timestamp(asof)
    c = closes[closes.index <= asof]
    if len(c) < 3 or c.index[-1] != asof:
        return []
    v = None if volumes is None else volumes.reindex(c.index)
    out = []
    for code in universe:
        if code not in c.columns:
            continue
        s = c[code].iloc[-(SIGMA_DAYS + 2):]
        if not (s.iloc[-1] > 0 and s.iloc[-2] > 0):          # 当日か前日の終値がない
            continue
        rets = s.pct_change(fill_method=None)
        ret, hist = float(rets.iloc[-1]), rets.iloc[:-1].dropna()
        z = None
        if len(hist) >= SIGMA_MIN and hist.std() > 0:
            z = ret / float(hist.std())
        mult = turnover = None
        if v is not None and code in v.columns:
            vv = v[code].iloc[-(VOL_DAYS + 1):]
            base = vv.iloc[:-1].dropna()
            if vv.iloc[-1] > 0 and len(base) >= VOL_MIN and base.mean() > 0:
                mult = float(vv.iloc[-1] / base.mean())
            money = (c[code] * v[code]).iloc[-VOL_DAYS:].dropna()
            if len(money) >= VOL_MIN:
                turnover = float(money.mean())
        kinds = []
        if z is not None and abs(z) >= MOVE_Z:
            kinds.append("値動き")
        if mult is not None and mult >= VOL_MULT:
            kinds.append("出来高")
        if kinds:
            out.append({"code": code, "kinds": kinds, "ret": ret, "z": z, "volume_mult": mult,
                        "turnover": turnover, "liquid": bool(turnover is not None and turnover >= MIN_TURNOVER),
                        "close": float(s.iloc[-1])})
    return sorted(out, key=lambda x: -abs(x["z"]) if x["z"] is not None else 0.0)


def liquid(closes: pd.DataFrame, volumes: pd.DataFrame | None, code: str, asof) -> bool:
    """asof までの直近20営業日の売買代金の平均が、5億円以上か。出来高が取れていなければ False。"""
    if volumes is None or code not in volumes.columns or code not in closes.columns:
        return False
    c = closes[code][closes.index <= pd.Timestamp(asof)]
    money = (c * volumes[code].reindex(c.index)).iloc[-VOL_DAYS:].dropna()
    return bool(len(money) >= VOL_MIN and money.mean() >= MIN_TURNOVER)


def market_state(bench: pd.Series, asof) -> dict:
    """相場全体の向き。基準の指数の終値が200日平均より下なら「弱い」。"""
    b = bench[bench.index <= pd.Timestamp(asof)].dropna()
    if len(b) < TREND_DAYS:
        return {"weak": None, "close": float(b.iloc[-1]) if len(b) else None}
    avg = float(b.iloc[-TREND_DAYS:].mean())
    out = {"weak": bool(b.iloc[-1] < avg), "close": float(b.iloc[-1]), "avg200": avg}
    for n in (5, 20, 60):
        if len(b) > n:
            out[f"ret{n}"] = float(b.iloc[-1] / b.iloc[-1 - n] - 1)
    return out


def to_rows(sigs: list[dict], names: dict, themes: dict) -> list[dict]:
    """人が読む用に、名前とテーマを足して数字を丸める。"""
    rows = []
    for s in sigs:
        rows.append({"code": s["code"], "name": names.get(s["code"], ""), "theme": themes.get(s["code"], ""),
                     "kinds": s["kinds"], "ret_pct": round(s["ret"] * 100, 2),
                     "z": None if s["z"] is None else round(s["z"], 1),
                     "volume_mult": None if s["volume_mult"] is None else round(s["volume_mult"], 1),
                     "turnover_oku": None if s["turnover"] is None else round(s["turnover"] / 1e8, 1),
                     "liquid": s["liquid"], "close": round(s["close"], 1)})
    return rows
