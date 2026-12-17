"""研究：きっかけ（値動きや出来高の異常）のあと、株価の動きは続くのか。

`python -m kabu trigger-study` で、2000年からの株価と出来高で確かめ、`reports/research_triggers.md` を作る。
口座にも日々の模擬売買にも触れない。

確かめるのは、日々の運用で使っている決まりそのもの（`kabu/signals.py` の数字と、「きっかけに機械的に従う」口座）。
**数字はこの検証の結果を見ても変えない。** 条件を変えた場合の表は、決まりが1点だけの偶然でないかを見るためのもの。

物差しは「対象の全銘柄の、同じ期間の平均」。対象の銘柄は指数より良く出やすいので、指数とは比べない。
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import accounts, research, signals
from .metrics import compute_metrics
from .runner import _equal_weight_series, new_sim

HORIZONS = (1, 5, 20, 60)
PERIODS = [("全期間", None, None), ("〜2012年", None, "2012-12-31"), ("2013〜2019年", "2013-01-01", "2019-12-31"),
           ("2020年〜", "2020-01-01", None)]
KINDS = {"up": "上がったきっかけ（口座が買うもの）", "up_move": "　うち値動き", "up_volume": "　うち出来高だけ",
         "down": "下がったきっかけ（口座は買わない）", "down_move": "　うち値動き", "down_volume": "　うち出来高だけ"}


def wide_frames(frames: dict, cutoff, max_ratio: float = 1.6):
    """研究用の株価を、行=日付・列=銘柄の表にそろえる。異常な値の扱いは research.assets と同じ（値は作らない）。"""
    per_code, issues = research.assets(frames, cutoff, max_ratio)
    calendar = issues["calendar"]
    opens = pd.DataFrame({c: df["o"] for c, df in per_code.items()}).reindex(calendar)
    closes = pd.DataFrame({c: df["c"] for c, df in per_code.items()}).reindex(calendar)
    volumes = None
    if "Volume" in frames:
        v = frames["Volume"].reindex(index=calendar, columns=closes.columns)
        volumes = v.where(closes.notna())
    return opens, closes, volumes, issues


# ---- きっかけのあとの値動き ----

def forward_excess(opens: pd.DataFrame, closes: pd.DataFrame, h: int) -> pd.DataFrame:
    """きっかけの次の営業日の始値から、h 営業日目の終値までの騰落率。対象の全銘柄の同じ期間の平均を引いたもの。"""
    fwd = closes.shift(-h) / opens.shift(-1) - 1
    fwd = fwd.replace([np.inf, -np.inf], np.nan)
    return fwd.sub(fwd.mean(axis=1), axis=0)


def _masks(t: dict) -> dict:
    up, down = t["ret"] > 0, t["ret"] < 0
    ok = t["liquid"]
    only_volume = t["heavy"] & ~t["move"]
    return {"up": t["trigger"] & up & ok, "up_move": t["move"] & up & ok, "up_volume": only_volume & up & ok,
            "down": t["trigger"] & down & ok, "down_move": t["move"] & down & ok,
            "down_volume": only_volume & down & ok}


def _stat(excess: pd.DataFrame, mask: pd.DataFrame, since=None, until=None) -> dict:
    """きっかけ1件ごとの平均と、日ごとにまとめてからの平均・t値。同じ日のきっかけは一緒に動くので、t値は日ごとで見る。"""
    m = mask & excess.notna()
    if since:
        m = m[m.index >= pd.Timestamp(since)]
    if until:
        m = m[m.index <= pd.Timestamp(until)]
    x = excess.reindex(m.index).where(m)
    n = int(m.to_numpy().sum())
    if n == 0:
        return {"n": 0, "days": 0, "mean": None, "t": None, "win": None}
    daily = x.mean(axis=1).dropna()
    sd = float(daily.std()) if len(daily) > 2 else 0.0
    vals = x.to_numpy()
    vals = vals[~np.isnan(vals)]
    return {"n": n, "days": int(len(daily)), "mean": float(vals.mean()),
            "daily_mean": float(daily.mean()),
            "t": float(daily.mean() / sd * np.sqrt(len(daily))) if sd > 0 else None,
            "win": float((vals > 0).mean())}


def event_study(opens: pd.DataFrame, closes: pd.DataFrame, volumes: pd.DataFrame | None, universe: list[str],
                since: str) -> dict:
    o, c = opens[universe], closes[universe]
    v = None if volumes is None else volumes[universe]
    t = signals.detect_all(c, v)
    keep = c.index >= pd.Timestamp(since)
    masks = {k: m[keep] for k, m in _masks(t).items()}
    excess = {h: forward_excess(o, c, h)[keep] for h in HORIZONS}
    out = {"since": since, "until": str(c.index[-1].date()), "kinds": {}, "periods": {}, "grid": []}
    for k in KINDS:
        out["kinds"][k] = {h: _stat(excess[h], masks[k]) for h in HORIZONS}
    for label, a, b in PERIODS[1:]:
        out["periods"][label] = {k: {h: _stat(excess[h], masks[k], a, b) for h in (5, 20)} for k in ("up", "down")}
    # 数字を変えた場合（決まりを選び直すためではなく、1点だけの偶然でないかを見るため）
    up, ok = (t["ret"] > 0)[keep], t["liquid"][keep]
    for name, table, levels in (("値動き（荒さの何倍か）", t["z"].abs()[keep], (2.0, 3.0, 4.0)),
                                ("出来高（平均の何倍か）", t["volume_mult"][keep], (2.0, 3.0, 5.0))):
        for level in levels:
            m = (table >= level) & up & ok
            out["grid"].append({"what": name, "level": level, **{f"h{h}": _stat(excess[h], m) for h in (5, 20)}})
    return out


# ---- 「きっかけに機械的に従う」口座を、過去にさかのぼって動かす ----

def simulate(cfg: dict, opens, closes, volumes, universe: list[str], since: str, hold_days: int,
             cost_mult: float = 1.0, lag: int = 0) -> dict:
    """日々の運用と同じコード（accounts.advance_trigger）で動かす。損失上限での停止だけは外し、当たった日を記録する。"""
    c2 = copy.deepcopy(cfg)
    c2["costs"] = {k: v * cost_mult for k, v in cfg["costs"].items()}
    c2["risk"] = {**cfg["risk"], "max_drawdown_stop": 1.0}
    sim = new_sim(c2)
    days = closes.index[closes.index >= pd.Timestamp(since)]
    accounts.advance_trigger(sim, days, opens, closes, volumes, universe, hold_days,
                             detect=signals.lookup(closes[universe], None if volumes is None else volumes[universe], lag))
    s = sim.state
    m = compute_metrics(s["history"], s["trades"], s["costs_paid"], s["initial_cash"])
    eq = pd.Series([h[1] for h in s["history"]], index=pd.to_datetime([h[0] for h in s["history"]]))
    dd = 1 - eq / eq.cummax()
    stop = cfg["risk"]["max_drawdown_stop"]
    hit = dd[dd >= stop]
    invested = 1 - pd.Series([h[2] for h in s["history"]], index=eq.index) / eq
    return {"metrics": m, "stop_hit_on": str(hit.index[0].date()) if len(hit) else None,
            "invested_avg": float(invested.mean()), "yearly": research.yearly(eq.index, eq / s["initial_cash"]),
            "start": str(eq.index[0].date()), "end": str(eq.index[-1].date())}


def run(frames: dict, meta: dict, cfg: dict, universe: list[str], added: list[str], cutoff=None) -> dict:
    since = cfg.get("research", {}).get("triggers_start", "2001-01-01")
    hold = cfg.get("accounts", {}).get("trigger", {}).get("hold_days", 20)
    opens, closes, volumes, issues = wide_frames(frames, cutoff, cfg["data"].get("max_daily_ratio", 1.6))
    everything = [c for c in universe if c in closes.columns]
    original = [c for c in everything if c not in set(added)]
    res = {"data": {**meta, "end": str(closes.index[-1].date()), "has_volume": volumes is not None,
                    "trimmed": issues["trimmed"], "n_all": len(everything), "n_original": len(original)},
           "rules": {"move_z": signals.MOVE_Z, "volume_mult": signals.VOL_MULT, "sigma_days": signals.SIGMA_DAYS,
                     "volume_days": signals.VOL_DAYS, "min_turnover": signals.MIN_TURNOVER, "hold_days": hold,
                     "initial_cash": cfg["account"]["initial_cash"], "max_positions": cfg["risk"]["max_positions"],
                     "cost_bps_one_way": cfg["costs"]["commission_bps"] + cfg["costs"]["slippage_bps"]},
           "sets": {}}
    for name, codes in (("original", original), ("all", everything)):
        entry = {"n": len(codes), "events": event_study(opens, closes, volumes, codes, since)}
        base = simulate(cfg, opens, closes, volumes, codes, since, hold)
        days = closes.index[closes.index >= pd.Timestamp(since)]
        equal = _equal_weight_series(closes, codes, days, cfg["account"]["initial_cash"])
        eq = pd.Series([h[1] for h in equal["history"]], index=days)
        entry["sim"] = {"base": base,
                        "cost_x2": simulate(cfg, opens, closes, volumes, codes, since, hold, cost_mult=2.0),
                        "delay": simulate(cfg, opens, closes, volumes, codes, since, hold, lag=1),
                        "equal": {"metrics": equal["metrics"], "label": equal["label"],
                                  "yearly": research.yearly(days, eq / cfg["account"]["initial_cash"])}}
        res["sets"][name] = entry
    return res


# ---- レポート ----

def _p(x, d=2):
    return "–" if x is None else f"{x * 100:+.{d}f}%"


def _t(x):
    return "–" if x is None else f"{x:.1f}"


def _cell(v: dict) -> str:
    """1件ごとの平均 / 日ごとにまとめた平均（そのt値）。"""
    return f"{_p(v.get('mean'))} / {_p(v.get('daily_mean'))}（t {_t(v.get('t'))}）"


def _sh(x):
    return "–" if x is None else f"{x:.2f}"


def _events_md(ev: dict) -> list[str]:
    L = ["| きっかけ | 件数 | " + " | ".join(f"{h}営業日後" for h in HORIZONS) + " |", "|---|---|" + "---|" * len(HORIZONS)]
    for k, label in KINDS.items():
        row = ev["kinds"][k]
        cells = " | ".join(_cell(row[h]) for h in HORIZONS)
        L.append(f"| {label} | {row[5]['n']:,} | {cells} |")
    up5 = ev["kinds"]["up"][5]
    if up5.get("win") is not None:
        L += ["", f"上がったきっかけのうち、5営業日後に全銘柄の平均を上回ったのは {up5['win'] * 100:.1f}%。"]
    L += ["", "時期ごと（件数は5営業日後のもの）：", "",
          "| 時期 | 上がったきっかけ | 件数 | 下がったきっかけ | 件数 |", "|---|---|---|---|---|"]
    for label, row in ev["periods"].items():
        u, d = row["up"], row["down"]
        L.append(f"| {label} | 5日 {_cell(u[5])}<br>20日 {_cell(u[20])} | {u[5]['n']:,} | "
                 f"5日 {_cell(d[5])}<br>20日 {_cell(d[20])} | {d[5]['n']:,} |")
    L += ["", "数字を変えた場合（上がったきっかけだけ）：", "",
          "| 条件 | 件数 | 5営業日後 | 20営業日後 |", "|---|---|---|---|"]
    for g in ev["grid"]:
        L.append(f"| {g['what']} {g['level']:g}倍以上 | {g['h5']['n']:,} | {_cell(g['h5'])} | {_cell(g['h20'])} |")
    return L + [""]


def _sim_md(sim: dict, stop: float) -> list[str]:
    L = ["| | 損益 | 年率 | 最大下落 | シャープ | 売買回数 | 損失上限（-{:.0f}%）に当たる日 |".format(stop * 100),
         "|---|---|---|---|---|---|---|"]
    for key, label in (("base", "きっかけに機械的に従う"), ("cost_x2", "同上（コスト2倍）"), ("delay", "同上（判定が1日遅れ）")):
        m, s = sim[key]["metrics"], sim[key]
        L.append(f"| {label} | {_p(m['total_return'], 1)} | {_p(m['cagr'], 1)} | -{m['max_drawdown'] * 100:.1f}% | "
                 f"{_sh(m['sharpe'])} | {m['n_trades']:,} | {s['stop_hit_on'] or 'なし'} |")
    m = sim["equal"]["metrics"]
    L.append(f"| {sim['equal']['label']} | {_p(m['total_return'], 1)} | {_p(m['cagr'], 1)} | -{m['max_drawdown'] * 100:.1f}% | "
             f"{_sh(m['sharpe'])} | – | – |")
    L += ["", f"口座が株を持っていた割合は、平均で資産の {sim['base']['invested_avg'] * 100:.0f}%。残りは現金（金利0）。", "",
          "年ごとの損益：", "", "| 年 | きっかけに機械的に従う | 全銘柄を同額で持つ |", "|---|---|---|"]
    a, b = sim["base"]["yearly"], sim["equal"]["yearly"]
    for y in sorted(set(a) | set(b)):
        L.append(f"| {y} | {_p(a.get(y) / 100 if a.get(y) is not None else None, 1)} | "
                 f"{_p(b.get(y) / 100 if b.get(y) is not None else None, 1)} |")
    return L + [""]


def to_markdown(res: dict) -> str:
    d, r = res["data"], res["rules"]
    L = ["# きっかけのあと、株価の動きは続くのか", "",
         f"株価と出来高は Yahoo Finance（{d['fetched_on']} 取得、〜{d['end']}）。**過去の成績であり、将来を保証しない。**",
         "確かめたのは、日々の運用で使っている決まりそのもの。**数字は、この結果を見ても変えていない。**", "",
         "## 決まり", "",
         f"- きっかけ：その日の騰落が、直前{r['sigma_days']}営業日の荒さの{r['move_z']:g}倍以上。または、出来高が直前{r['volume_days']}営業日の平均の{r['volume_mult']:g}倍以上。",
         f"- 直近20営業日の売買代金の平均が{r['min_turnover'] / 1e8:.0f}億円未満の銘柄は数えない。",
         "- きっかけの次の営業日の始値で買ったとして、そこから数えた営業日の終値までの騰落率を見る。",
         "- 物差しは、対象の全銘柄の同じ期間の平均。表の数字は、その平均との差。",
         "- 各欄は「1件ごとの平均 / 日ごとにまとめた平均（そのt値）」。同じ日に出たきっかけは一緒に動くので、日ごとにまとめた方が偶然かどうかを見やすい。"
         "相場全体が大きく動いた日はきっかけが多く出るので、2つの平均はずれることがある。",
         "- t値は、平均が偶然のぶれに対してどれだけ大きいかの目安（2が一つの線）。20営業日後・60営業日後は期間が重なるので、t値は大きめに出る。", ""]
    if not d["has_volume"]:
        L += ["**出来高を取得できなかったので、出来高のきっかけと売買代金の条件は計算できていない。**", ""]
    names = {"original": f"もとの大型株 {res['sets']['original']['n']} 銘柄（主に見る方）",
             "all": f"テーマの銘柄を足した {res['sets']['all']['n']} 銘柄（あと知恵が入る）"}
    for key in ("original", "all"):
        s = res["sets"][key]
        ev = s["events"]
        L += [f"## {names[key]}", "", f"### きっかけのあとの値動き（{ev['since']} 〜 {ev['until']}）", ""] + _events_md(ev)
        sim = s["sim"]
        L += [f"### 口座として動かした場合（{sim['base']['start']} 〜 {sim['base']['end']}）", "",
              f"元手{r['initial_cash'] / 10_000:.0f}万円、最大{r['max_positions']}銘柄、100株単位、{r['hold_days']}営業日持つ。"
              f"コストは片道{r['cost_bps_one_way'] / 100:.2f}%。日々の運用と同じコードで動かしている。"
              "損失上限での停止だけは外し、当たった日を右端に書いた。", ""] + _sim_md(sim, 0.25)
    L += ["## 読み方と限界", "",
          "- **対象は現在の大型株。** 過去に外れた銘柄や上場廃止の銘柄がない。物差し（全銘柄の平均）も同じ偏りを持つので、差で見ている。",
          "- **テーマの銘柄は、2026年12月に「いま関心がある」という理由で足したもの。** 直近に上がった銘柄が選ばれているので、過去の成績は良く出る。主に見るのは、もとの大型株だけの結果。",
          "- 売買代金は、配当を調整した株価 × 出来高で計算している。古い年ほど小さく出るので、昔は「売買が薄い」とされる銘柄が実際より多い。",
          "- 株価は分割と配当を調整した値。昔の日付では実際の株価より低いので、当時は100株を買えなかった銘柄を買えたことにしている場合がある。",
          "- 始値で買えたとしている。きっかけの翌朝は値が飛びやすく、実際の約定はこれより不利になりうる。",
          "- 税金は入っていない。",
          "- Claude の判断は、この検証には入っていない。過去にさかのぼって公平に試せないため。"]
    if d["trimmed"]:
        L.append("- 古い株価に調整の切れ目があり、その日より前を使わなかった銘柄：" + "、".join(f"{k}（{v} より前）" for k, v in d["trimmed"].items()) + "。")
    return "\n".join(L) + "\n"


def write(res: dict, out_dir: str | Path = "reports") -> Path:
    d = Path(out_dir)
    d.mkdir(exist_ok=True)
    (d / "research_triggers.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str),
                                              encoding="utf-8")
    path = d / "research_triggers.md"
    path.write_text(to_markdown(res), encoding="utf-8")
    return path
