"""研究：時系列モメンタムを、論文の形（12か月・値動きの荒さをそろえる・資産を分散する）で確かめる。

`python -m kabu tsmom` で、東証に上場しているETF（株・債券・金・原油・REIT）の株価を取得して検証し、
`reports/research_tsmom.md` を作る。口座にも日々の模擬売買にも触れない。

もとの論文は Moskowitz, Ooi, Pedersen "Time Series Momentum"（Journal of Financial Economics, 2012）。
決まりは、結果を見る前に、論文に合わせて決めた。変えたのは、この仕組みで実際にできる形にするための3点だけ：
  - 空売りをしない（上向きなら持ち、下向きなら現金）。売りも入れた場合は参考として出す。
  - 借り入れをしない。資産ごとの配分は、値動きの荒さの逆数の比（合計100%）にする。
  - 月に1回、月の最初の営業日の終値で判定し、次の営業日の始値で入れ替える。

**見せない年：2020年以降は、最後に1回だけ見る年として取り分ける**（`AGENTS.md`）。条件を変えた表は、2019年までだけで作る。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import research, trigger_study
from .timing import TD, metrics

LOOKBACK = 245                         # 12か月
VOL_DAYS = 60                          # 値動きの荒さを見る日数
HOLDOUT_FROM = "2020-01-01"            # ここから先は、取り分けた年
MIN_ASSETS = 5                         # 判定できる資産がこれだけそろった月から始める
CASH_BUFFER = 0.01                     # コストで現金が足りなくならないよう、どのルールも資産の1%は現金で残す
BORROW = 0.0115                        # 売りの費用（年率。参考の計算だけで使う）
RULES = {"tsmom": "時系列モメンタム（上向きの資産だけ持つ。荒さの逆数で配分）",
         "hold_invvol": "同じ配分で、いつも全部持つ",
         "hold_equal": "同額で、いつも全部持つ",
         "tsmom_equal": "時系列モメンタム（同額で配分）",
         "tsmom_ls": "参考：下向きの資産は売る（論文の形に近い）"}
GRID_LOOKBACKS = (61, 122, 184, 245)   # 3・6・9・12か月


def month_starts(index: pd.DatetimeIndex) -> list[pd.Timestamp]:
    s = pd.Series(index, index=index)
    return list(s.groupby([index.year, index.month]).first())


def weights_at(closes: pd.DataFrame, day, rule: str = "tsmom", lookback: int = LOOKBACK) -> pd.Series:
    """day の終値時点での配分。day より後の値は使わない。判定できない資産は入れない。"""
    c = closes[closes.index <= pd.Timestamp(day)]
    mom, vol = {}, {}
    for code in c.columns:
        s = c[code].dropna()
        if len(s) <= max(lookback, VOL_DAYS):
            continue
        r = s.pct_change().iloc[-VOL_DAYS:]
        sd = float(r.std()) * np.sqrt(TD)
        if sd > 0:
            mom[code], vol[code] = float(s.iloc[-1] / s.iloc[-1 - lookback] - 1), sd
    if not mom:
        return pd.Series(dtype=float)
    codes = list(mom)
    inv = pd.Series({k: 1 / vol[k] for k in codes})
    base = (inv / inv.sum()) if rule in ("tsmom", "hold_invvol", "tsmom_ls") else pd.Series(1 / len(codes), index=codes)
    up = pd.Series({k: 1.0 if mom[k] > 0 else 0.0 for k in codes})
    if rule in ("hold_invvol", "hold_equal"):
        return base
    if rule == "tsmom_ls":
        return base * (up * 2 - 1)
    return base * up


def simulate(opens: pd.DataFrame, closes: pd.DataFrame, targets: dict, cost: float, since, until=None,
             delay: int = 1, borrow: float = BORROW) -> dict:
    """targets は {判定した日: 配分}。判定の delay 営業日後の始値で、資産全体に対する割合をその配分に合わせる。

    値段のない日は、その資産を売買しない（持ち高はそのまま）。評価は、最後に付いた終値で行う。
    """
    days = closes.index
    lo = int(days.searchsorted(pd.Timestamp(since)))
    hi = int(days.searchsorted(pd.Timestamp(until), side="right")) if until else len(days)
    pos = {d: i for i, d in enumerate(days)}
    due = {pos[d] + delay: w for d, w in targets.items() if d in pos}
    cols = list(closes.columns)
    O, C = opens[cols].to_numpy(), closes[cols].to_numpy()
    last = np.full(len(cols), np.nan)
    units = np.zeros(len(cols))
    cash, equity, trades, paid, invested = 1.0, [], 0, 0.0, 0.0
    for t in range(lo, hi):
        if t in due:
            px = O[t]
            mark = np.where(np.isnan(px), last, px)
            nav = cash + float(np.nansum(units * mark))
            want = due[t].reindex(cols).fillna(0.0).to_numpy() * (1 - CASH_BUFFER)
            for j in range(len(cols)):
                if np.isnan(px[j]):
                    continue
                diff = want[j] * nav - units[j] * px[j]
                if abs(diff) < 1e-12:
                    continue
                fee = abs(diff) * cost
                cash -= diff + fee
                paid += fee
                units[j] += diff / px[j]
                trades += 1
        last = np.where(np.isnan(C[t]), last, C[t])
        short_value = float(-np.nansum(np.minimum(units, 0) * last))
        if short_value > 0:                                   # 売りの費用（貸株料）
            cash -= short_value * borrow / TD
        value = cash + float(np.nansum(units * last))
        equity.append(value)
        invested += float(np.nansum(np.maximum(units, 0) * last)) / value if value > 0 else 0.0
    return {"dates": days[lo:hi], "equity": equity, "trades": trades, "cost_paid": paid,
            "invested": invested / len(equity) if equity else 0.0}


def _targets(closes: pd.DataFrame, rule: str, lookback: int, since=None, until=None) -> dict:
    out = {}
    for d in month_starts(closes.index):
        if (since is not None and d < pd.Timestamp(since)) or (until is not None and d > pd.Timestamp(until)):
            continue
        w = weights_at(closes, d, rule, lookback)
        if len(w) >= MIN_ASSETS:
            out[d] = w
    return out


def _row(sim: dict) -> dict:
    return {**metrics(sim["equity"]), "trades": sim["trades"], "invested_pct": round(sim["invested"] * 100),
            "start": str(sim["dates"][0].date()), "end": str(sim["dates"][-1].date())}


def study(opens: pd.DataFrame, closes: pd.DataFrame, cost: float, since, until, rules=tuple(RULES),
          lookback: int = LOOKBACK, delay: int = 1) -> dict:
    """since〜until の期間について、各ルールを同じ日から動かす。判定には、since より前の株価も使う。"""
    plans = {rule: _targets(closes, rule, lookback, since=since, until=until) for rule in rules}
    if not all(plans.values()):
        return {}
    first = max(min(tg) for tg in plans.values())             # どのルールも判定できる最初の月
    start = closes.index[min(closes.index.get_loc(first) + 1, len(closes) - 1)]
    return {rule: _row(simulate(opens, closes, {d: w for d, w in tg.items() if d >= first}, cost, start, until,
                                delay=delay))
            for rule, tg in plans.items()}


def per_asset(opens, closes, cost, since, until) -> dict:
    """資産ごとに、いつも持つ場合と、上向きのときだけ持つ場合。"""
    out = {}
    for code in closes.columns:
        o, c = opens[[code]], closes[[code]]
        tg_hold, tg_mom = {}, {}
        for d in month_starts(c.index):
            if d < pd.Timestamp(since) or (until and d > pd.Timestamp(until)):
                continue
            w = weights_at(c, d, "tsmom_equal")
            if len(w):
                tg_mom[d], tg_hold[d] = w, pd.Series({code: 1.0})
        if len(tg_mom) < 12:
            continue
        first = c.index[min(c.index.get_loc(min(tg_mom)) + 1, len(c) - 1)]
        out[code] = {"hold": _row(simulate(o, c, tg_hold, cost, first, until)),
                     "tsmom": _row(simulate(o, c, tg_mom, cost, first, until))}
    return out


def run(frames: dict, meta: dict, cfg: dict, assets: list[dict], cutoff=None) -> dict:
    cost = (cfg["costs"]["commission_bps"] + cfg["costs"]["slippage_bps"]) / 10_000
    opens, closes, _, issues = trigger_study.wide_frames(frames, cutoff, cfg["data"].get("max_daily_ratio", 1.6))
    codes = [a["code"] for a in assets if a["code"] in closes.columns]
    opens, closes = opens[codes], closes[codes]
    info = {a["code"]: a for a in assets}
    first_dates = {c: str(closes[c].dropna().index[0].date()) for c in codes}
    all_targets = _targets(closes, "tsmom", LOOKBACK)
    res = {"data": {**meta, "end": str(closes.index[-1].date()), "first_dates": first_dates,
                    "trimmed": issues["trimmed"], "missing": [a["code"] for a in assets if a["code"] not in codes]},
           "assets": [{**info[c], "first": first_dates[c]} for c in codes],
           "cost_bps_one_way": cost * 10_000, "holdout_from": HOLDOUT_FROM}
    if not all_targets:
        return res
    begin = str(min(all_targets).date())
    dev_end = str((pd.Timestamp(HOLDOUT_FROM) - pd.Timedelta(days=1)).date())
    res["dev"] = {"main": study(opens, closes, cost, begin, dev_end),
                  "cost_x2": study(opens, closes, cost * 2, begin, dev_end, rules=("tsmom",)),
                  "delay": study(opens, closes, cost, begin, dev_end, rules=("tsmom",), delay=2),
                  "grid": {lb: study(opens, closes, cost, begin, dev_end, rules=("tsmom", "tsmom_equal"), lookback=lb)
                           for lb in GRID_LOOKBACKS},
                  "per_asset": per_asset(opens, closes, cost, begin, dev_end)}
    # 取り分けた年：決めたルール（12か月）だけを、1回だけ動かす
    res["holdout"] = {"main": study(opens, closes, cost, HOLDOUT_FROM, None),
                      "cost_x2": study(opens, closes, cost * 2, HOLDOUT_FROM, None, rules=("tsmom",)),
                      "delay": study(opens, closes, cost, HOLDOUT_FROM, None, rules=("tsmom",), delay=2),
                      "per_asset": per_asset(opens, closes, cost, HOLDOUT_FROM, None)}
    # 年ごと（全期間を通して動かしたもの）
    yearly = {}
    for rule in ("tsmom", "hold_invvol", "hold_equal"):
        tg = _targets(closes, rule, LOOKBACK)
        sim = simulate(opens, closes, tg, cost, closes.index[closes.index.get_loc(min(tg)) + 1])
        yearly[rule] = research.yearly(sim["dates"], sim["equity"])
    res["yearly"] = yearly
    # いまの判定（最後の月の最初の営業日）
    d = max(all_targets)
    res["latest"] = {"date": str(d.date()), "weights": {k: round(float(v), 3) for k, v in all_targets[d].items()},
                     "hold": {k: round(float(v), 3) for k, v in weights_at(closes, d, "hold_invvol").items()}}
    return res


# ---- レポート ----

def _p(x):
    return "–" if x is None else f"{x:+.1f}%"


def _line(label: str, m: dict) -> str:
    return (f"| {label} | {_p(m['return_pct'])} | {_p(m['cagr_pct'])} | -{m['max_dd_pct']:.1f}% | {m['sharpe']} | "
            f"{m['trades']} | {m['invested_pct']}% |")


def _block(part: dict, title: str) -> list[str]:
    main = part["main"]
    any_row = next(iter(main.values()))
    L = [f"### {title}（{any_row['start']} 〜 {any_row['end']}）", "",
         "| ルール | 損益 | 年率 | 最大下落 | シャープ | 売買回数 | 持っていた割合（平均） |", "|---|---|---|---|---|---|---|"]
    for rule, label in RULES.items():
        if rule in main:
            L.append(_line(label, main[rule]))
    cell = lambda m: f"{_p(m['return_pct'])} / -{m['max_dd_pct']:.1f}% / {m['sharpe']}"
    L += ["", "時系列モメンタム（荒さの逆数で配分）の壊れやすさ（損益 / 最大下落 / シャープ）：",
          f"通常 {cell(main['tsmom'])}、コスト2倍 {cell(part['cost_x2']['tsmom'])}、判定が1日遅れ {cell(part['delay']['tsmom'])}。", ""]
    return L


def _assets_block(part: dict, names: dict) -> list[str]:
    pa = part["per_asset"]
    if not pa:
        return []
    better = sum(1 for v in pa.values() if (v["tsmom"]["sharpe"] or -9) > (v["hold"]["sharpe"] or -9))
    lower = sum(1 for v in pa.values() if v["tsmom"]["max_dd_pct"] < v["hold"]["max_dd_pct"])
    L = [f"資産ごと（いつも持つ → 上向きのときだけ持つ。各欄は 損益 / 最大下落 / シャープ）。"
         f"シャープが上がったのは {better} / {len(pa)} 資産、最大下落が小さくなったのは {lower} / {len(pa)} 資産。", "",
         "| 資産 | いつも持つ | 上向きのときだけ持つ |", "|---|---|---|"]
    cell = lambda m: f"{_p(m['return_pct'])} / -{m['max_dd_pct']:.1f}% / {m['sharpe']}"
    for code, v in pa.items():
        L.append(f"| {code} {names.get(code, '')} | {cell(v['hold'])} | {cell(v['tsmom'])} |")
    return L + [""]


def to_markdown(res: dict) -> str:
    d = res["data"]
    names = {a["code"]: a["name"] for a in res["assets"]}
    L = ["# 時系列モメンタムを、論文の形で確かめる", "",
         f"株価は Yahoo Finance（{d['fetched_on']} 取得、〜{d['end']}）。分割と分配金を調整した値。**過去の成績であり、将来を保証しない。**",
         "もとの論文は Moskowitz・Ooi・Pedersen「Time Series Momentum」（2012年）。決まりは、結果を見る前に論文に合わせて決めた（`kabu/tsmom.py`）。", "",
         "## 決まり", "",
         f"- 月の最初の営業日の終値で、資産ごとに過去12か月（{LOOKBACK}営業日）の騰落を見る。プラスなら持ち、マイナスなら現金にする。",
         f"- 配分は、直近{VOL_DAYS}営業日の値動きの荒さの逆数の比。荒い資産は少なく、穏やかな資産は多く持つ。借り入れはしない（合計は100%まで）。",
         f"- 入れ替えは次の営業日の始値。コストは片道 {res['cost_bps_one_way'] / 100:.2f}%。現金の金利は0。1口未満も買える前提。",
         f"- **{res['holdout_from'][:4]}年以降は、取り分けた年。** 条件を変えた表は {int(res['holdout_from'][:4]) - 1}年までだけで作り、取り分けた年は、決めたルールで1回だけ動かした。", "",
         "## 対象の資産（東証に上場しているETF）", "", "| コード | 名称 | 種類 | 使える最初の日 |", "|---|---|---|---|"]
    for a in res["assets"]:
        L.append(f"| {a['code']} | {a['name']} | {a['kind']} | {a['first']} |")
    if d["missing"]:
        L += ["", "取得できなかった資産：" + "、".join(d["missing"]) + "。"]
    L.append("")
    if "dev" not in res:
        L += [f"判定できる資産が {MIN_ASSETS} つそろう月がなく、検証できなかった。"]
        return "\n".join(L) + "\n"
    L += ["## 結果", ""] + _block(res["dev"], f"{int(res['holdout_from'][:4]) - 1}年まで") + _assets_block(res["dev"], names)
    L += ["騰落を見る長さを変えた場合（この期間だけ。損益 / 最大下落 / シャープ）：", "",
          "| 長さ | 荒さの逆数で配分 | 同額で配分 |", "|---|---|---|"]
    cell = lambda m: f"{_p(m['return_pct'])} / -{m['max_dd_pct']:.1f}% / {m['sharpe']}"
    for lb, g in res["dev"]["grid"].items():
        if g:
            L.append(f"| {round(int(lb) / TD * 12)}か月 | {cell(g['tsmom'])} | {cell(g['tsmom_equal'])} |")
    L += [""] + _block(res["holdout"], f"取り分けた年（{res['holdout_from'][:4]}年以降）") + _assets_block(res["holdout"], names)
    L += ["### 年ごとの損益（全期間を通して動かした場合）", "",
          "| 年 | 時系列モメンタム | 同じ配分で全部持つ | 同額で全部持つ |", "|---|---|---|---|"]
    y = res["yearly"]
    for year in sorted({int(k) for r in y.values() for k in r}):
        get = lambda r: _p(y[r].get(year, y[r].get(str(year))))
        L.append(f"| {year} | {get('tsmom')} | {get('hold_invvol')} | {get('hold_equal')} |")
    lt = res["latest"]
    L += ["", f"### いまの判定（{lt['date']} の終値時点）", "", "| 資産 | 上向きか | 配分 | いつも持つ場合の配分 |", "|---|---|---|---|"]
    for code, w in lt["hold"].items():
        mine = lt["weights"].get(code, 0.0)
        L.append(f"| {code} {names.get(code, '')} | {'上向き' if mine > 0 else '下向き（現金）'} | {mine * 100:.0f}% | {w * 100:.0f}% |")
    L += ["", "## 読み方と限界", "",
          "- 比べる相手は「同じ配分で、いつも全部持つ」。違いは、下向きの資産を外すかどうかだけ。",
          "- 東証のETFは2010年前後に出そろったので、期間が短い。2008年の急落は入っていない。",
          "- 売買の薄いETFがある。値段の付かない日は売買しない計算にしているが、実際の約定は、ここで仮定したコストより不利になりうる。",
          "- 外国の資産のETFは円建てなので、為替の動きが入っている。",
          "- 債券や外国REITのETFは2016〜2017年の上場で、途中から加わる。",
          "- 取り分けた年は、ルールを選ぶのに使っていない。ただし Claude は2026年半ばまでの相場のおおまかな流れを知っているので、完全に「見ていない」とは言えない。ルールを論文の形に固定したのは、そのため。",
          "- 税金は入っていない。月ごとに売買するので、持ち続ける場合より不利になる。"]
    if d["trimmed"]:
        L.append("- 古い株価に調整の切れ目があり、その日より前を使わなかった資産：" + "、".join(f"{k}（{v} より前）" for k, v in d["trimmed"].items()) + "。")
    return "\n".join(L) + "\n"


def write(res: dict, out_dir: str | Path = "reports") -> Path:
    d = Path(out_dir)
    d.mkdir(exist_ok=True)
    (d / "research_tsmom.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    path = d / "research_tsmom.md"
    path.write_text(to_markdown(res), encoding="utf-8")
    return path
