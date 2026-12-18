"""決算の数字から、銘柄ごとの点数を作る（1段目：数字でふるいにかける）。

決まりは、結果を見る前に決めた。どれも「その日より前に開示された決算」だけを使う。

5つの観点。観点ごとに、対象の銘柄の中での順位（0〜1）に直して平均する。
  成長      ：売上高と営業利益の、前年の同じ期間に対する伸び
  会社予想  ：営業利益の会社予想に対する進み具合（1Qなら25%が目安）、会社予想の修正の大きさ
  割安      ：予想1株利益 ÷ 株価、1株純資産 ÷ 株価
  健全      ：自己資本比率
  勢い      ：60・125・250営業日の騰落率の平均（株への適用の検証で、長い日数が効いた側だったもの）
点数は、出せた観点の平均。3つ以上の観点がそろい、決算にもとづく観点が1つ以上ある銘柄だけに付ける。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NUM = ["Sales", "OP", "NP", "EPS", "BPS", "EqAR", "FSales", "FOP", "FNP", "FEPS",
       "NxFSales", "NxFOP", "NxFNp", "NxFEPS"]
TEXT = ["DiscDate", "DiscTime", "Code", "DiscNo", "DocType", "CurPerType", "CurPerEn", "CurFYEn", "NxtFYEn"]
GROUPS = {"成長": ("sales_yoy", "op_yoy"), "会社予想": ("progress", "revision"),
          "割安": ("earn_yield", "book_yield"), "健全": ("equity_ratio",), "勢い": ("momentum",)}
FUNDAMENTAL = ("成長", "会社予想", "割安")
EXPECTED = {"1Q": 0.25, "2Q": 0.50, "3Q": 0.75}
MAX_AGE = 150                         # 最後の決算からこの日数を超えたら、古いとみなして使わない
MOM_DAYS = (60, 125, 250)
MIN_GROUPS = 3


def to_frame(records: list[dict]) -> pd.DataFrame:
    """J-Quants の /fins/summary の行を、計算しやすい表にする。値はすべて文字列で届き、空は欠損。"""
    df = pd.DataFrame(records)
    for col in NUM + TEXT:
        if col not in df.columns:
            df[col] = ""
    df = df[TEXT + NUM].copy()
    for col in NUM:
        df[col] = pd.to_numeric(df[col].replace("", np.nan), errors="coerce")
    code = df["Code"].astype(str)
    df["code"] = np.where((code.str.len() == 5) & code.str.endswith("0"), code.str[:4], code)
    df["disc"] = pd.to_datetime(df["DiscDate"], errors="coerce")
    for col in ("CurPerEn", "CurFYEn", "NxtFYEn"):
        df[col] = pd.to_datetime(df[col].replace("", np.nan), errors="coerce")
    doc = df["DocType"].astype(str)
    df["kind"] = np.where(doc.str.contains("FinancialStatements"), "fs",
                          np.where(doc.str.contains("EarnForecastRevision"), "rev", "other"))
    # 会社予想：今期の予想（F〜）があればそれ、なければ来期の予想（NxF〜。本決算のとき）
    cur = df[["FSales", "FOP", "FEPS"]].notna().any(axis=1)
    df["f_fy"] = df["CurFYEn"].where(cur, df["NxtFYEn"])
    df["f_op"] = df["FOP"].where(cur, df["NxFOP"])
    df["f_eps"] = df["FEPS"].where(cur, df["NxFEPS"])
    df = df.dropna(subset=["disc"]).sort_values(["code", "disc", "DiscTime", "DiscNo"], kind="stable")
    return df.reset_index(drop=True)


def split_factor_after(splits: pd.Series | None, day: pd.Timestamp) -> float:
    """day より後に行われた株式分割の倍率の積。開示時点の1株あたりの数字を、いまの株数にそろえるために使う。"""
    if splits is None or len(splits) == 0:
        return 1.0
    later = splits[(splits.index > day) & (splits > 0)]
    return float(later.prod()) if len(later) else 1.0


def snapshot(rows: pd.DataFrame, asof: pd.Timestamp, splits: pd.Series | None = None) -> dict | None:
    """1銘柄について、asof より前に開示された決算だけから、観点の材料を作る。"""
    rows = rows[rows["disc"] < asof]
    fs = rows[rows["kind"] == "fs"]
    if fs.empty:
        return None
    last = fs.iloc[-1]
    if (asof - last["disc"]).days > MAX_AGE:
        return None
    out = {"disc": last["disc"]}
    # 成長：前年の同じ期間
    gap = (last["CurPerEn"] - fs["CurPerEn"]).dt.days
    prev = fs[(fs["CurPerType"] == last["CurPerType"]) & (gap >= 350) & (gap <= 380)]
    if len(prev):
        p = prev.iloc[-1]
        if p["Sales"] > 0 and pd.notna(last["Sales"]):
            out["sales_yoy"] = last["Sales"] / p["Sales"] - 1
        if p["OP"] > 0 and pd.notna(last["OP"]):
            out["op_yoy"] = last["OP"] / p["OP"] - 1
    # 会社予想：進み具合
    expected = EXPECTED.get(last["CurPerType"])
    if expected and last["f_op"] > 0 and pd.notna(last["OP"]):
        out["progress"] = last["OP"] / last["f_op"] - expected
    # 会社予想：同じ年度の予想が、前の開示からどれだけ変わったか
    fc = rows[rows["f_op"].notna() | rows["f_eps"].notna()]
    if len(fc):
        latest = fc.iloc[-1]
        fresh = (asof - latest["disc"]).days <= MAX_AGE and pd.notna(latest["f_fy"]) \
            and latest["f_fy"] >= asof - pd.Timedelta(days=100)
        if fresh:
            same = fc[(fc["f_fy"] == latest["f_fy"]) & fc["f_op"].notna()]
            if len(same) >= 2 and same.iloc[-1]["disc"] == latest["disc"] and same.iloc[-2]["f_op"] > 0:
                out["revision"] = same.iloc[-1]["f_op"] / same.iloc[-2]["f_op"] - 1
            if pd.notna(latest["f_eps"]):
                out["f_eps"] = latest["f_eps"] / split_factor_after(splits, latest["disc"])
    bps = fs[fs["BPS"].notna()]
    if len(bps):
        out["bps"] = bps.iloc[-1]["BPS"] / split_factor_after(splits, bps.iloc[-1]["disc"])
    eq = fs[fs["EqAR"].notna()]
    if len(eq):
        out["equity_ratio"] = eq.iloc[-1]["EqAR"]
    return out


def momentum(closes: pd.DataFrame, asof: pd.Timestamp) -> pd.Series:
    """asof までの終値で、60・125・250営業日の騰落率の平均。日数が足りない銘柄は欠損。"""
    c = closes[closes.index <= asof]
    out = {}
    for code in c.columns:
        s = c[code].dropna()
        if len(s) > max(MOM_DAYS):
            out[code] = float(np.mean([s.iloc[-1] / s.iloc[-1 - n] - 1 for n in MOM_DAYS]))
    return pd.Series(out, dtype=float)


def cross_section(fund: pd.DataFrame, asof: pd.Timestamp, closes: pd.DataFrame, prices: pd.DataFrame,
                  splits: dict | None, universe: list[str]) -> pd.DataFrame:
    """asof の終値時点での、全銘柄の観点と点数。

    closes は配当と分割を調整した終値（勢いに使う）。prices は分割だけを調整した終値（割安さに使う）。
    """
    by_code = {code: g for code, g in fund.groupby("code", sort=False)}
    px = prices[prices.index <= asof].ffill(limit=5)
    last_px = px.iloc[-1] if len(px) else pd.Series(dtype=float)
    rows = {}
    for code in universe:
        if code not in by_code:
            continue
        snap = snapshot(by_code[code], asof, (splits or {}).get(code))
        if snap is None:
            continue
        p = last_px.get(code, np.nan)
        if p > 0:
            if "f_eps" in snap:
                y = snap["f_eps"] / p
                snap["earn_yield"] = y if -0.5 < y < 0.5 else np.nan       # 株価の2倍を超える利益は、株数のずれを疑う
            if "bps" in snap and snap["bps"] > 0:
                y = snap["bps"] / p
                snap["book_yield"] = y if y < 10 else np.nan
        rows[code] = snap
    df = pd.DataFrame.from_dict(rows, orient="index")
    if df.empty:
        return df
    df["momentum"] = momentum(closes[[c for c in df.index if c in closes.columns]], asof)
    for g, cols in GROUPS.items():
        have = [c for c in cols if c in df.columns]
        df[g] = df[have].rank(pct=True).mean(axis=1) if have else np.nan
    groups = df[list(GROUPS)]
    ok = (groups.notna().sum(axis=1) >= MIN_GROUPS) & groups[list(FUNDAMENTAL)].notna().any(axis=1)
    df["score"] = groups.mean(axis=1).where(ok)
    return df
