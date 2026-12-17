"""研究：仮想通貨で検証した「勢い」のルールは、日本株でも成り立つか。

`python -m kabu research` で、長い期間の株価を取得して検証し、`reports/research_timing.md` を作る。
口座にも日々の模擬売買にも触れない。計算のルールは `kabu/timing.py`。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, timing

FIELDS = ("Open", "High", "Close", "Volume")
RULES = ("持ち続ける", "200日平均より上で持つ", "勢い（20日）", "勢い（3期間均等）", "上向きのときだけ勢い")
TIMED = RULES[2:]
GRID = [(lb, top, hold) for lb in (10, 20, 40, 60) for top in (1 / 3, 1 / 2) for hold in (5, 10)]
MARGIN = 10                            # 条件を変えた場合や1日遅れの場合も、同じ日から始められるようにする余裕（営業日）
SWITCH = {"short_only": ("売りだけ（資産の100%）", 0.0, 1.0, True),
          "both_gate": ("買い100%・売り33%（上向きのときだけ買う）", 1.0, 1 / 3, True),
          "long_gate": ("買い100%・売りなし（上向きのときだけ買う）", 1.0, 0.0, True),
          "both_free": ("買い100%・売り33%（上向きの条件なし）", 1.0, 1 / 3, False)}


# ---- 株価の取得（始値・高値・終値。分割と配当は調整済み）----

def _ticker(code: str) -> str:
    return code if code.startswith("^") else f"{code}.T"     # ^ で始まるものは指数そのもの（例：^N225）


def fetch(codes: list[str], start: str, cache_dir: str | Path, chunk: int = 40) -> dict:
    import yfinance as yf

    parts: dict[str, list] = {f: [] for f in FIELDS}
    for i in range(0, len(codes), chunk):
        tickers = [_ticker(c) for c in codes[i:i + chunk]]
        df = yf.download(tickers, start=start, auto_adjust=True, progress=False, group_by="column", threads=True)
        if df is None or df.empty:
            continue
        if not isinstance(df.columns, pd.MultiIndex):
            df.columns = pd.MultiIndex.from_product([df.columns, tickers[:1]])
        for f in FIELDS:
            part = df[f].copy()
            part.columns = [str(t).removesuffix(".T") for t in part.columns]
            parts[f].append(part)
    if not parts["Close"]:
        raise RuntimeError("株価を1件も取得できませんでした。")
    d = Path(cache_dir)
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for f in FIELDS:
        out[f] = data._clean(pd.concat(parts[f], axis=1))
        out[f].to_csv(d / f"{f.lower()}.csv")
    got = [c for c in codes if c in out["Close"].columns and out["Close"][c].notna().sum() > 0]
    meta = {"provider": "yfinance", "fetched_on": pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y-%m-%d"),
            "start": str(out["Close"].index[0].date()), "end": str(out["Close"].index[-1].date()),
            "missing": [c for c in codes if c not in got]}
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def load(cache_dir: str | Path):
    d = Path(cache_dir)
    if not (d / "close.csv").exists():
        raise FileNotFoundError("研究用の株価がまだありません。`python -m kabu research` を --no-fetch なしで実行してください。")
    frames = {}
    for f in FIELDS:
        if not (d / f"{f.lower()}.csv").exists():
            continue
        frames[f] = pd.read_csv(d / f"{f.lower()}.csv", index_col=0, parse_dates=True)
        frames[f].columns = frames[f].columns.astype(str)
    return frames, json.loads((d / "meta.json").read_text(encoding="utf-8"))


def _first_break(valid: pd.Series, thr: float, revert_days: int = 5):
    """元に戻らない異常な動きの最初の日。`data.quality_filter` が銘柄を外すときと同じ基準。なければ None。"""
    logp, n, p = np.log(valid.to_numpy(dtype=float)), len(valid), 1
    while p < n:
        if abs(logp[p] - logp[p - 1]) <= thr:
            p += 1
            continue
        back = next((q for q in range(p + 1, min(p + revert_days, n - 1) + 1)
                     if abs(logp[q] - logp[p - 1]) <= thr / 2), None)
        if back is not None:
            p = back + 1
        elif p >= n - revert_days:
            return None
        else:
            return valid.index[p]
    return None


def assets(frames: dict, cutoff: pd.Timestamp | None, max_ratio: float = 1.6):
    """銘柄ごとに、始値と終値がそろった日だけを並べる。値は作らない。

    - 0以下の値は欠損にする（古い日付で、配当の調整が行きすぎて負になっていることがある）。
    - 値幅制限では起こりえない動きは `data.quality_filter` で欠損にする。
    - 元に戻らない異常な動き（調整の切れ目）がある銘柄は、その日より前を使わない。銘柄ごと外すと、
      長い期間を取ったときに対象が大きく減るため。
    """
    o, h, c = (frames[f].where(frames[f] > 0) for f in ("Open", "High", "Close"))
    if cutoff is not None:
        o, h, c = o[o.index <= cutoff], h[h.index <= cutoff], c[c.index <= cutoff]
    thr, trimmed, ratios = float(np.log(max_ratio)), {}, {}
    for _ in range(50):
        _, _, issues = data.quality_filter(o, c, max_ratio=max_ratio)
        if not issues["excluded"]:
            break
        o, c = o.copy(), c.copy()
        for code in issues["excluded"]:
            day = _first_break(c[code].dropna(), thr)
            if day is None:                                   # 念のため：切れ目が見つからなければ全部使わない
                day = c.index[-1] + pd.Timedelta(days=1)
            o.loc[o.index < day, code] = np.nan
            c.loc[c.index < day, code] = np.nan
            trimmed[code] = str(pd.Timestamp(day).date())
            if day in c.index:                                # 切れ目の大きさ（確認用）：その日の終値 ÷ 直前の終値
                before = frames["Close"][code].where(frames["Close"][code] > 0).loc[:day].dropna()
                if len(before) >= 2:
                    ratios[code] = round(float(before.iloc[-1] / before.iloc[-2]), 3)
    o, c, issues = data.quality_filter(o, c, max_ratio=max_ratio)
    issues["trimmed"], issues["break_ratio"], issues["calendar"] = trimmed, ratios, c.dropna(how="all").index
    out = {}
    for code in c.columns:
        if code in issues["excluded"] or code not in o.columns:
            continue
        df = pd.DataFrame({"o": o[code], "c": c[code]}).dropna()
        if len(df) == 0:
            continue
        hi = h[code].reindex(df.index) if code in h.columns else pd.Series(np.nan, index=df.index)
        floor = df[["o", "c"]].max(axis=1)
        df["h_missing"] = ~(hi >= floor * (1 - 1e-9))         # 高値が欠けているか、始値・終値より低い日
        df["h"] = hi.where(~df["h_missing"], floor)           # その日は、始値と終値の高い方を下限として使う
        out[code] = df
    return out, issues


# ---- 計算 ----

def rule_weights(c: np.ndarray, lookback: int = 20, top: float = timing.TOP, hold: int = timing.HOLD,
                 lookbacks=timing.LOOKBACKS) -> dict:
    mom = timing.tranche_weights(timing.momentum_on(c, lookback, timing.WINDOW, top), hold)
    ens = timing.ensemble_weights(c, lookbacks=lookbacks, top=top, hold=hold)
    return {"持ち続ける": np.ones(len(c)), "200日平均より上で持つ": timing.sma_on(c), "勢い（20日）": mom,
            "勢い（3期間均等）": ens, "上向きのときだけ勢い": timing.gated(ens, timing.regime_on(c))}


def _span(df: pd.DataFrame, since: str | None, until: str | None, delay: int, ready: np.ndarray):
    """期間 [since, until] の最初と最後の位置。初日の判定がまだ出ていない銘柄は None。"""
    idx = df.index
    lo = int(idx.searchsorted(pd.Timestamp(since))) if since else 0
    hi = int(idx.searchsorted(pd.Timestamp(until), side="right")) if until else len(idx)
    if since is None:                                         # 判定が出そろった日から、少し余裕を置いて始める
        ok = np.flatnonzero(ready)
        if len(ok) == 0:
            return None
        lo = int(ok[0]) + delay + MARGIN
    if lo < delay or hi - lo < 30 or lo - delay >= len(ready) or not ready[lo - delay]:
        return None
    return lo, hi


def run_one(df: pd.DataFrame, cost: float, since=None, until=None, delay: int = 1, rules=RULES, **kw) -> dict | None:
    """1銘柄について、各ルールの資産の推移を出す。"""
    o, c = df["o"].to_numpy(), df["c"].to_numpy()
    ws = rule_weights(c, **kw)
    ready = ~np.isnan(np.vstack([ws[r] for r in rules])).any(axis=0)
    span = _span(df, since, until, delay, ready)
    if span is None:
        return None
    lo, hi = span
    out = {"dates": df.index[lo:hi], "rules": {}}
    for r in rules:
        sim = timing.simulate(o[:hi], c[:hi], ws[r][:hi], cost, lo, delay=delay)
        out["rules"][r] = sim
    return out


def _row(equity, sim: dict | None = None) -> dict:
    m = timing.metrics(equity)
    if sim is not None:
        m["trades"], m["exposure_pct"] = sim["trades"], round(sim["exposure"] * 100)
    return m


def yearly(dates, equity) -> dict:
    s = pd.Series(np.asarray(equity, dtype=float), index=dates)
    last = s.groupby(s.index.year).last()
    prev = np.concatenate([[1.0], last.to_numpy()[:-1]])
    return {int(y): round((v / p - 1) * 100, 1) for y, v, p in zip(last.index, last.to_numpy(), prev)}


def index_study(df: pd.DataFrame, cost: float) -> dict:
    base = run_one(df, cost)
    out = {"start": str(base["dates"][0].date()), "end": str(base["dates"][-1].date()), "days": len(base["dates"]),
           "rules": {r: _row(s["equity"], s) for r, s in base["rules"].items()},
           "yearly": {r: yearly(base["dates"], s["equity"]) for r, s in base["rules"].items()}}
    since = out["start"]
    for key, kw in (("cost_x2", {"cost": cost * 2}), ("delay", {"cost": cost, "delay": 2})):
        res = run_one(df, kw["cost"], since=since, delay=kw.get("delay", 1), rules=TIMED)
        out[key] = {r: _row(s["equity"], s) for r, s in res["rules"].items()} if res else None
    out["grid"] = []
    for lb, top, hold in GRID:
        res = run_one(df, cost, since=since, rules=("持ち続ける", "勢い（20日）"), lookback=lb, top=top, hold=hold)
        if res:
            out["grid"].append({"lookback": lb, "top_pct": round(top * 100), "hold": hold,
                                **_row(res["rules"]["勢い（20日）"]["equity"]),
                                "hold_return_pct": _row(res["rules"]["持ち続ける"]["equity"])["return_pct"],
                                "hold_sharpe": _row(res["rules"]["持ち続ける"]["equity"])["sharpe"]})
    out["switch"] = switch_study(df, cost, since)
    return out


def switch_study(df: pd.DataFrame, cost: float, since: str) -> dict:
    o, h, c = (df[k].to_numpy() for k in ("o", "h", "c"))
    reg, ens = timing.regime_on(c), timing.ensemble_weights(c)
    lo = int(df.index.searchsorted(pd.Timestamp(since)))
    dates = df.index[lo:]
    out = {"high_missing_days": int(df["h_missing"].iloc[lo:].sum())}
    for key, (_, buy, sell, gate) in SWITCH.items():
        for tag, k, delay in (("", 1, 1), ("_x2", 2, 1), ("_delay", 1, 2)):
            if lo < delay or np.isnan(reg[lo - delay]) or np.isnan(ens[lo - delay]):
                continue
            s = timing.switching(o, h, c, reg, ens, cost * k, lo, buy=buy, sell=sell, gate=gate, delay=delay,
                                 interest=0.0115 / timing.TD * k)
            out[key + tag] = {**timing.metrics(s["equity"]), "trades": s["trades"], "stops": s["stops"],
                              "short_pnl_pct": round(s["short_pnl"] * 100, 1)}
            if key == "short_only" and tag == "":
                out["short_only_yearly"] = yearly(dates, s["equity"])
    return out


def portfolio(universe: dict, calendar: pd.DatetimeIndex, cost: float, since: str, until: str | None = None,
              delay: int = 1, rules=RULES, **kw) -> dict:
    """対象の銘柄に当初同額を配り、銘柄ごとに別々に運用した場合。銘柄間の資金移動はしない。"""
    cal = calendar[(calendar >= pd.Timestamp(since)) & ((calendar <= pd.Timestamp(until)) if until else True)]
    if len(cal) < 30:
        return {"n": 0}
    curves: dict[str, list] = {r: [] for r in rules}
    stats: dict[str, list] = {r: [] for r in rules}
    per_stock = []
    for code, df in universe.items():
        res = run_one(df, cost, since=since, until=until, delay=delay, rules=rules, **kw)
        if res is None or res["dates"][0] > cal[0] + pd.Timedelta(days=10):
            continue                                          # その期間の初めから判定できる銘柄だけ
        row = {"code": code}
        for r in rules:
            s = pd.Series(res["rules"][r]["equity"], index=res["dates"]).reindex(cal).ffill().fillna(1.0)
            curves[r].append(s.to_numpy())
            stats[r].append((res["rules"][r]["trades"], res["rules"][r]["exposure"]))
            row[r] = timing.metrics(res["rules"][r]["equity"])
        per_stock.append(row)
    if not per_stock:
        return {"n": 0}
    out = {"n": len(per_stock), "start": str(cal[0].date()), "end": str(cal[-1].date()), "rules": {}, "curves": {},
           "per_stock": per_stock, "dates": cal}
    for r in rules:
        eq = np.mean(curves[r], axis=0)
        out["curves"][r] = eq
        out["rules"][r] = {**timing.metrics(eq), "trades_per_stock": round(float(np.mean([t for t, _ in stats[r]])), 1),
                           "exposure_pct": round(float(np.mean([e for _, e in stats[r]])) * 100)}
    return out


LONG = (60, 125, 250)                  # 結果を見たあとに足した確認：騰落率を見る日数を長くした場合
_ONE, _ENS, _HOLD = "勢い（20日）", "勢い（3期間均等）", "持ち続ける"


def _trio(fn) -> dict:
    """fn(コスト倍率, 遅れ) -> {ルール: 成績} を、通常・コスト2倍・1日遅れの3通りで呼ぶ。"""
    return {"base": fn(1, 1), "cost_x2": fn(2, 1), "delay": fn(1, 2)}


def followup_index(df: pd.DataFrame, cost: float) -> dict | None:
    first = run_one(df, cost, rules=(_HOLD, _ONE, _ENS), lookback=max(LONG), lookbacks=LONG)
    if first is None:
        return None
    since = str(first["dates"][0].date())
    out = {"start": since, "end": str(first["dates"][-1].date()),
           "hold": _row(first["rules"][_HOLD]["equity"]), "rows": {}}

    def one(rule, **kw):
        def fn(k, delay):
            r = run_one(df, cost * k, since=since, delay=delay, rules=(rule,), **kw)
            return _row(r["rules"][rule]["equity"], r["rules"][rule]) if r else None
        return _trio(fn)

    for lb in LONG:
        out["rows"][f"勢い（{lb}日）"] = one(_ONE, lookback=lb)
    out["rows"]["勢い（60・125・250日均等）"] = one(_ENS, lookbacks=LONG)
    return out


def followup_universe(universe: dict, calendar, cost: float, since: str) -> dict | None:
    base = portfolio(universe, calendar, cost, since, rules=(_HOLD, _ENS), lookbacks=LONG)
    if not base["n"]:
        return None
    out = {"start": base["start"], "end": base["end"], "n": base["n"], "hold": base["rules"][_HOLD], "rows": {}}

    def one(rule, **kw):
        def fn(k, delay):
            # 3期間均等も一緒に判定させて、どの行も同じ銘柄の集まりで比べる
            q = portfolio(universe, calendar, cost * k, since, delay=delay, rules=tuple(dict.fromkeys((rule, _ENS))),
                          lookbacks=LONG, **kw)
            return {**q["rules"][rule], "n": q["n"]} if q["n"] else None
        return _trio(fn)

    for lb in LONG:
        out["rows"][f"勢い（{lb}日）"] = one(_ONE, lookback=lb)
    out["rows"]["勢い（60・125・250日均等）"] = one(_ENS)
    out["beats"] = beat_counts(base["per_stock"], _ENS)
    return out


def beat_counts(per_stock: list, rule: str) -> dict:
    hold = "持ち続ける"
    rows = [(x[rule], x[hold]) for x in per_stock if x.get(rule) and x.get(hold)]
    return {"n": len(rows),
            "return": sum(1 for a, b in rows if a["return_pct"] > b["return_pct"]),
            "sharpe": sum(1 for a, b in rows if (a["sharpe"] or -9) > (b["sharpe"] or -9)),
            "max_dd": sum(1 for a, b in rows if a["max_dd_pct"] < b["max_dd_pct"])}


def run(frames: dict, meta: dict, cfg: dict, cutoff: pd.Timestamp | None = None, diagnose: bool = False) -> dict:
    cost = (cfg["costs"]["commission_bps"] + cfg["costs"]["slippage_bps"]) / 10_000
    rc = cfg.get("research", {})
    bench = cfg["data"]["benchmark"]
    indices = [c for c in rc.get("extra", []) if c != bench] + [bench]
    all_assets, issues = assets(frames, cutoff, cfg["data"].get("max_daily_ratio", 1.6))
    uni = data.load_universe(cfg["data"]["universe_file"])
    names = dict(zip(uni["code"], uni["name"]))
    universe = {c: all_assets[c] for c in uni["code"] if c in all_assets and c not in indices}
    if bench not in all_assets:
        raise RuntimeError(f"基準の {bench} の株価がありません。")
    calendar = issues["calendar"]                             # 1銘柄でも値がある日
    first = sorted(str(df.index[0].date()) for df in universe.values())
    res = {"data": {**meta, "end": str(calendar[-1].date()), "masked": len(issues["masked"]),
                    "excluded": [f"{c} {names.get(c, '')}".strip() for c in issues["excluded"]],
                    "trimmed": {f"{c} {names.get(c, '')}".strip(): d for c, d in issues["trimmed"].items()},
                    "break_ratio": issues["break_ratio"],
                    "first_dates": {c: str(all_assets[c].index[0].date()) for c in indices if c in all_assets},
                    "universe_first_date_median": first[len(first) // 2] if first else None,
                    "universe_first_date_latest": first[-1] if first else None},
           "cost_bps_one_way": cost * 10_000, "universe_size": len(universe), "indices": {}, "windows": []}
    print("データの確認:", json.dumps(res["data"], ensure_ascii=False), flush=True)
    if diagnose:
        return res
    for code in indices:
        if code in all_assets:
            res["indices"][code] = index_study(all_assets[code], cost)

    res["followup"] = {code: followup_index(all_assets[code], cost) for code in indices if code in all_assets}
    spans = rc.get("windows", [])
    if spans:
        res["followup"]["universe"] = followup_universe(universe, calendar, cost, spans[0][1])
    full = None
    for label, since, until in spans:
        p = portfolio(universe, calendar, cost, since, until or None)
        if not p["n"]:
            res["windows"].append({"label": label, "n": 0})
            continue
        ref = None                                            # 参考：その期間の初めから株価がある最初の指数
        for code in [bench] + [c for c in indices if c != bench]:
            if code not in all_assets:
                continue
            bh = run_one(all_assets[code], cost, since=since, until=until or None, rules=("持ち続ける",))
            if bh is not None and bh["dates"][0] <= pd.Timestamp(p["start"]) + pd.Timedelta(days=10):
                ref = {"code": code, **_row(bh["rules"]["持ち続ける"]["equity"])}
                break
        entry = {"label": label, "n": p["n"], "start": p["start"], "end": p["end"], "rules": p["rules"],
                 "bench_hold": ref}
        if full is None:                                      # 最初の期間（いちばん長い期間）で、細かい確認をする
            full = p
            entry["yearly"] = {r: yearly(p["dates"], p["curves"][r]) for r in RULES}
            entry["beats"] = {r: beat_counts(p["per_stock"], r) for r in RULES[1:]}
            for key, c2, d2 in (("cost_x2", cost * 2, 1), ("delay", cost, 2)):
                q = portfolio(universe, calendar, c2, since, until or None, delay=d2, rules=TIMED)
                entry[key] = q["rules"] if q["n"] else None
            entry["grid"] = []
            for lb, top, hold in GRID:
                q = portfolio(universe, calendar, cost, since, until or None, rules=("持ち続ける", "勢い（20日）"),
                              lookback=lb, top=top, hold=hold)
                if q["n"]:
                    entry["grid"].append({"lookback": lb, "top_pct": round(top * 100), "hold": hold, "n": q["n"],
                                          **q["rules"]["勢い（20日）"],
                                          "hold_return_pct": q["rules"]["持ち続ける"]["return_pct"],
                                          "hold_sharpe": q["rules"]["持ち続ける"]["sharpe"]})
        res["windows"].append(entry)
    return res


# ---- レポート ----

def _p(x, sign=True):
    return "–" if x is None else (f"{x:+.1f}%" if sign else f"{x:.1f}%")


def _line(name: str, m: dict, extra: str = "") -> str:
    return (f"| {name} | {_p(m['return_pct'])} | {_p(m['cagr_pct'])} | -{m['max_dd_pct']:.1f}% | {m['sharpe']} |"
            + extra)


def _grid_md(rows: list) -> list[str]:
    if not rows:
        return []
    br = sum(1 for x in rows if x["return_pct"] > x["hold_return_pct"])
    bs = sum(1 for x in rows if (x["sharpe"] or -9) > (x["hold_sharpe"] or -9))
    L = [f"条件を変えた {len(rows)} 通り（騰落率を見る日数 10・20・40・60、上位 33%・50%、持つ日数 5・10）のうち、"
         f"持ち続けた場合を損益で上回ったのは {br} 通り、シャープで上回ったのは {bs} 通り。", "",
         "| 日数 | 上位 | 持つ日数 | 損益 | シャープ | 最大下落 | 持ち続けた場合の損益 / シャープ |", "|---|---|---|---|---|---|---|"]
    for x in rows:
        L.append(f"| {x['lookback']} | {x['top_pct']}% | {x['hold']} | {_p(x['return_pct'])} | {x['sharpe']} | "
                 f"-{x['max_dd_pct']:.1f}% | {_p(x['hold_return_pct'])} / {x['hold_sharpe']} |")
    return L + [""]


def _yearly_md(yr: dict, rules) -> list[str]:
    years = sorted({y for r in rules for y in yr[r]})
    L = ["| 年 | " + " | ".join(rules) + " |", "|---|" + "---|" * len(rules)]
    for y in years:
        L.append(f"| {y} | " + " | ".join(_p(yr[r].get(y)) for r in rules) + " |")
    return L + [""]


def _robust_md(base: dict, x2: dict | None, delay: dict | None) -> list[str]:
    L = ["| ルール | 通常 | コスト2倍 | 判定が1日遅れ |", "|---|---|---|---|"]
    cell = lambda m: "–" if not m else f"{_p(m['return_pct'])} / -{m['max_dd_pct']:.1f}% / {m['sharpe']}"
    for r in TIMED:
        L.append(f"| {r} | {cell(base.get(r))} | {cell((x2 or {}).get(r))} | {cell((delay or {}).get(r))} |")
    return L + [""]


def to_markdown(res: dict, names: dict) -> str:
    d = res["data"]
    L = ["# 仮想通貨で検証した「勢い」のルールは、日本株でも成り立つか", "",
         f"株価は Yahoo Finance（{d['fetched_on']} 取得、{d['start']} 〜 {d['end']}）。分割と配当を調整した値。",
         "**過去の成績であり、将来を保証しない。** ルールと日数の換算は、この結果を見る前に決めた（`kabu/timing.py`）。", "",
         "## ルール", "",
         "- **勢い（20日）**：直近20営業日の騰落率が、過去245営業日の同じ騰落率の上位3分の1に入った日だけ、資金の5分の1を買って5日持つ。",
         "- **勢い（3期間均等）**：20・40・60営業日で別々に判定し、持ち高を平均する。",
         "- **上向きのときだけ勢い**：3期間均等のうち、終値が200日平均と20日前の終値の両方より上の日だけ買う。",
         "- **200日平均より上で持つ**：終値が200日平均より上なら全部持ち、下なら現金。",
         f"- 判定はその日の終値まで、売買は翌営業日の始値。コストは片道 {res['cost_bps_one_way'] / 100:.2f}%。持たない分は現金（金利0）。",
         "- 1株未満も買える前提で、100株単位と元手の制約は入っていない。税金も入っていない。", ""]
    for code, r in res["indices"].items():
        L += [f"## 指数：{code} {names.get(code, '')}（{r['start']} 〜 {r['end']}、{r['days']:,}営業日）", "",
              "| ルール | 損益 | 年率 | 最大下落 | シャープ | 売買回数 | 平均の持ち高 |", "|---|---|---|---|---|---|---|"]
        for name in RULES:
            m = r["rules"][name]
            L.append(_line(name, m, f" {m['trades']} | {m['exposure_pct']}% |"))
        L += ["", "コストを2倍にした場合と、判定を1日遅らせた場合（損益 / 最大下落 / シャープ）：", ""]
        L += _robust_md(r["rules"], r["cost_x2"], r["delay"])
        L += ["年ごとの損益：", ""] + _yearly_md(r["yearly"], RULES)
        L += _grid_md(r["grid"])
        sw = r["switch"]
        if sw:
            L += ["### 空売りを足した場合", "",
                  "向きが下（終値が200日平均と20日前の終値の両方より下）のときに空売りする。建値から5%上で損切り。"
                  "貸株料は年1.15%と仮定し、逆日歩（品薄のときの追加費用）は入っていない。買いは3期間均等。",
                  "各欄は 損益 / 最大下落 / シャープ。", "",
                  "| 条件 | 通常 | コスト2倍 | 判定が1日遅れ | 売買回数 | 損切りの回数 |", "|---|---|---|---|---|---|"]
            cell = lambda m: "–" if not m else f"{_p(m['return_pct'])} / -{m['max_dd_pct']:.1f}% / {m['sharpe']}"
            for key, (text, *_rest) in SWITCH.items():
                m = sw.get(key)
                L.append(f"| {text} | {cell(m)} | {cell(sw.get(key + '_x2'))} | {cell(sw.get(key + '_delay'))} | "
                         f"{m['trades'] if m else '–'} | {m['stops'] if m else '–'} |")
            if sw.get("high_missing_days"):
                L += ["", f"高値が欠けていた {sw['high_missing_days']} 日は、始値と終値の高い方を高値の下限として使った。"]
            if sw.get("short_only_yearly"):
                yr = sw["short_only_yearly"]
                L += ["", "売りだけの年ごとの損益：" + "、".join(f"{y}年 {_p(v)}" for y, v in yr.items()), ""]
    L += [f"## 個別株：対象 {res['universe_size']} 銘柄に同額を配った場合", "",
          "銘柄ごとに同じルールで別々に運用し、資産を平均した。銘柄間の資金移動はしない。"
          "その期間の初めから判定できる銘柄だけを使う。", "",
          "| 期間 | 銘柄数 | ルール | 損益 | 年率 | 最大下落 | シャープ | 1銘柄あたりの売買回数 | 平均の持ち高 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for w in res["windows"]:
        if not w["n"]:
            L.append(f"| {w['label']} | 0 | 判定できる銘柄がない | | | | | | |")
            continue
        for name in RULES:
            m = w["rules"][name]
            L.append(f"| {w['label']} | {w['n']} " + _line(name, m, f" {m['trades_per_stock']} | {m['exposure_pct']}% |"))
        if w.get("bench_hold"):
            L.append(f"| {w['label']} | – " + _line(f"（参考）{w['bench_hold']['code']} を持ち続ける", w["bench_hold"],
                                                   " – | 100% |"))
    L.append("")
    first = next((w for w in res["windows"] if w.get("beats")), None)
    if first:
        L += [f"### {first['label']} の細かい確認", "", "銘柄ごとに見て、持ち続けた場合を上回った銘柄の数：", "",
              "| ルール | 損益で上回る | シャープで上回る | 最大下落が小さい |", "|---|---|---|---|"]
        for r, b in first["beats"].items():
            L.append(f"| {r} | {b['return']} / {b['n']} | {b['sharpe']} / {b['n']} | {b['max_dd']} / {b['n']} |")
        L += ["", "コストを2倍にした場合と、判定を1日遅らせた場合（損益 / 最大下落 / シャープ）：", ""]
        L += _robust_md(first["rules"], first.get("cost_x2"), first.get("delay"))
        L += ["年ごとの損益：", ""] + _yearly_md(first["yearly"], RULES)
        L += _grid_md(first["grid"])
    fu = {k: v for k, v in (res.get("followup") or {}).items() if v}
    if fu:
        cell = lambda m: "–" if not m else f"{_p(m['return_pct'])} / -{m['max_dd_pct']:.1f}% / {m['sharpe']}"
        L += ["## 追加の確認：騰落率を見る日数を長くした場合", "",
              "**上の結果を見たあとに足した条件。** 上の表で日数が長いほど成績が良かったため、60・125・250営業日（約3か月・半年・1年）を確かめた。"
              "結果を見てから選んだ条件なので、上の表より割り引いて読む。ほかの決まり（過去245営業日の上位3分の1、5日持つ）は同じ。",
              "各欄は 損益 / 最大下落 / シャープ。", "",
              "| 対象 | ルール | 通常 | コスト2倍 | 判定が1日遅れ |", "|---|---|---|---|---|"]
        for key, f in fu.items():
            who = f"個別株 {f['n']}銘柄" if key == "universe" else key
            who = f"{who}（{f['start']} 〜）"
            L.append(f"| {who} | 持ち続ける | {cell(f['hold'])} | | |")
            for name, t in f["rows"].items():
                L.append(f"| {who} | {name} | {cell(t['base'])} | {cell(t['cost_x2'])} | {cell(t['delay'])} |")
        if fu.get("universe", {}).get("beats"):
            b = fu["universe"]["beats"]
            L += ["", f"個別株を銘柄ごとに見ると、60・125・250日均等が持ち続けた場合を上回ったのは、損益で {b['return']} / {b['n']} 銘柄、"
                      f"シャープで {b['sharpe']} / {b['n']} 銘柄。最大下落が小さかったのは {b['max_dd']} / {b['n']} 銘柄。"]
        L.append("")
    L += ["## データについて", "",
          f"- 異常な動きとして欠損にした銘柄・日：{d['masked']} 件。対象から外した銘柄：{'、'.join(d['excluded']) or 'なし'}。"
          f"取得できなかった銘柄：{'、'.join(d['missing']) or 'なし'}。",
          "- 調整の切れ目（元に戻らない異常な動き）があり、その日より前を使わなかった銘柄："
          + ("、".join(f"{k}（{v} より前）" for k, v in d["trimmed"].items()) or "なし") + "。",
          "- 0以下になっている値（古い日付での調整の行きすぎ）は欠損として扱った。",
          "- 対象の銘柄は現在の大型株で、過去に外れた銘柄や上場廃止の銘柄が入っていない。持ち続けた場合の成績も、ルールの成績も、良く出やすい。",
          "- 現金で待つ時間が長いので、下落が小さくなるのは当然の面がある。ルールに選ぶ力があるかは、シャープで比べる。",
          "- Yahoo Finance の非公式な取得で、古い日付ほど調整の誤りが残っている可能性がある。"]
    return "\n".join(L) + "\n"


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items() if k not in ("curves", "per_stock", "dates")}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def write(res: dict, names: dict, out_dir: str | Path = "reports") -> Path:
    d = Path(out_dir)
    d.mkdir(exist_ok=True)
    (d / "research_timing.json").write_text(json.dumps(_jsonable(res), ensure_ascii=False, indent=1), encoding="utf-8")
    path = d / "research_timing.md"
    path.write_text(to_markdown(res, names), encoding="utf-8")
    return path
