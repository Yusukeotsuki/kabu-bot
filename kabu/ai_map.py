"""AIの進歩の影響の地図：出来事のあと、地図の予想どおりに株価が動いたかを採点する。

決まりは `research/proposals/002-AIの進歩の影響の地図.md`。売買はしない。口座にも日々の模擬売買にも触れない。

- 地図（`ai_map/map_v1.csv`）は固定。中身が変わっていたら止まる（指紋で確かめる）。直すときは新しい版を足す。
- 出来事（`ai_map/events/*.json`）は、その日の次の営業日の9:00より前にコミットされたものだけが本番。
  あとから書いたもの、書き直したものは「参考」として別に出す。
- 買う時点は、出来事の日の次の営業日の始値。それより前の株価は使わない。
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import decisions

CHANNELS = {"P": "物理AI（ロボット・自動化）", "C": "計算基盤（半導体・データセンター・電力）",
            "D": "研究開発・創薬", "K": "知的作業の自動化"}
MAPS = {"v1": ("map_v1.csv", "18e14baaad2aa61eff26a14a82fdf77d5df8cba26922ff3300aea41d8723700f")}
HORIZONS = (5, 20, 60)
MAIN_HORIZON = 20
ROUND_TRIP_COST = 0.004            # 片道0.20%の往復。これより小さい差は、取れないものとして扱う
REVIEW_AT, DECIDE_AT = 20, 30      # 本番の出来事がこの件数になったら見直す／判断する
GROUPS = {"all": "点の付いた全部", "core": "中心（±2）", "related": "一部（±1）"}


def load_map(directory: str | Path = "ai_map", version: str = "v1") -> pd.DataFrame:
    name, digest = MAPS[version]
    path = Path(directory) / name
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != digest:
        raise ValueError(f"{path} の中身が、固定したときと違います。地図は書き直さず、新しい版（map_v2.csv）を別に足してください。")
    df = pd.read_csv(path, dtype={"code": str}).set_index("code")
    bad = [c for c in CHANNELS if not df[c].isin([-2, -1, 0, 1, 2]).all()]
    if bad or df.index.duplicated().any():
        raise ValueError(f"{path} の形が正しくありません（{bad or '銘柄の重複'}）。")
    return df


def validate_event(doc, stem: str) -> list[str]:
    errs = []
    if not isinstance(doc, dict):
        return ["中身が { } の形になっていない"]
    date = str(doc.get("date", ""))
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        errs.append("date が YYYY-MM-DD の形でない")
    else:
        try:
            pd.Timestamp(date)
        except ValueError:
            errs.append("date が実在しない日付")
        if not stem.startswith(date):
            errs.append("ファイル名が date で始まっていない")
    for key in ("title", "what", "written_by"):
        if not str(doc.get(key, "")).strip():
            errs.append(f"{key} がない")
    ch = doc.get("channels")
    if not isinstance(ch, dict) or not ch:
        errs.append("channels がない")
    else:
        for k, v in ch.items():
            if k not in CHANNELS:
                errs.append(f"channels に知らない経路 {k}")
            elif v not in (1, -1):
                errs.append(f"channels の {k} が +1 か -1 でない")
    src = doc.get("sources")
    if not isinstance(src, list) or not src or not all(str(s).startswith(("https://", "http://")) for s in src):
        errs.append("sources にURLがない")
    return errs


def load_events(directory: str | Path = "ai_map/events") -> tuple[list[dict], list[str]]:
    events, problems = [], []
    for path in sorted(Path(directory).glob("*.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            problems.append(f"{path.name}: 読めない（{type(e).__name__}）")
            continue
        errs = validate_event(doc, path.stem)
        if errs:
            problems.append(f"{path.name}: " + "、".join(errs))
            continue
        events.append({**doc, "file": path.name, "path": str(path)})
    return events, problems


def _signed(ex: pd.Series, scores: pd.Series, direction: int) -> dict:
    """予想どおりなら + になるようにそろえた差の平均（全部／中心／一部）。"""
    s = scores.reindex(ex.index).fillna(0)
    out = {}
    for key, mask in (("all", s != 0), ("core", s.abs() == 2), ("related", s.abs() == 1)):
        v = (np.sign(s[mask]) * direction * ex[mask]).dropna()
        out[key] = {"mean": float(v.mean()) if len(v) else None, "n": int(len(v))}
    return out


def score_event(event: dict, table: pd.DataFrame, opens: pd.DataFrame, committed=decisions.committed_at) -> dict:
    days = opens.index
    later = days[days > pd.Timestamp(event["date"])]
    res = {"file": event["file"], "date": event["date"], "title": event["title"], "channels": event["channels"],
           "entry": None, "on_time": None, "note": "", "horizons": {}}
    if not len(later):
        res["note"] = "次の営業日がまだ来ていない"
        return res
    entry = later[0]
    i = days.get_loc(entry)
    res["entry"] = str(entry.date())
    res["on_time"], res["note"] = decisions.on_time(event["path"], res["entry"], committed)
    codes = [c for c in table.index if c in opens.columns]
    for h in HORIZONS:
        if i + h >= len(days):
            continue
        ret = (opens[codes].iloc[i + h] / opens[codes].iloc[i] - 1).replace([np.inf, -np.inf], np.nan).dropna()
        ex = ret - ret.mean()
        per = {ch: _signed(ex, table[ch], d) for ch, d in event["channels"].items()}
        pooled = pd.concat([np.sign(table[ch].reindex(ex.index).fillna(0)) * d * ex for ch, d in event["channels"].items()],
                           axis=1)
        marked = pd.concat([table[ch].reindex(ex.index).fillna(0) != 0 for ch in event["channels"]], axis=1)
        vals = pd.Series(pooled.where(marked.to_numpy()).to_numpy().ravel()).dropna()
        res["horizons"][str(h)] = {"n_names": int(len(ret)), "universe_mean": float(ret.mean()), "channels": per,
                                   "pooled": {"mean": float(vals.mean()) if len(vals) else None, "n": int(len(vals))}}
    return res


def _t(xs) -> float | None:
    xs = np.asarray(xs, dtype=float)
    if len(xs) < 3 or xs.std(ddof=1) == 0:
        return None
    return float(xs.mean() / xs.std(ddof=1) * np.sqrt(len(xs)))


def _agg(xs: list) -> dict:
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"n_events": 0}
    return {"n_events": len(xs), "mean": float(np.mean(xs)), "t": _t(xs), "hit": float(np.mean([x > 0 for x in xs]))}


def summarize(scored: list[dict]) -> dict:
    out = {}
    for h in HORIZONS:
        rows = [e["horizons"][str(h)] for e in scored if str(h) in e["horizons"]]
        part = {"pooled": _agg([r["pooled"]["mean"] for r in rows]), "channels": {}}
        for ch in CHANNELS:
            part["channels"][ch] = {g: _agg([r["channels"][ch][g]["mean"] for r in rows if ch in r["channels"]]) for g in GROUPS}
        out[str(h)] = part
    return out


def verdict(live: dict, n_live: int) -> str:
    main = live[str(MAIN_HORIZON)]["pooled"]
    n = main.get("n_events", 0)
    if n < REVIEW_AT:
        return (f"まだ分からない。本番の出来事は {n_live} 件、うち{MAIN_HORIZON}営業日あとまで採点できたのは {n} 件"
                f"（{REVIEW_AT} 件で見直し、{DECIDE_AT} 件で判断する）。")
    if n >= DECIDE_AT and main["mean"] <= 0:
        return f"役に立たない。{n} 件で、{MAIN_HORIZON}営業日の差の平均が 0 以下（{main['mean'] * 100:+.2f}%）。この地図は止める。"
    if n >= DECIDE_AT and main["mean"] > ROUND_TRIP_COST and (main["t"] or 0) > 2:
        return (f"役に立つと言える基準を満たした。{n} 件で、差の平均 {main['mean'] * 100:+.2f}%、t値 {main['t']:.2f}。"
                "ただし、売買の形にしてコストを引いた検証は別に要る。")
    return f"見直しの段階。{n} 件で、差の平均 {main['mean'] * 100:+.2f}%。役に立つと言える基準（{DECIDE_AT} 件以上、+0.40% 超、t値2超）には届いていない。"


def run(table: pd.DataFrame, events: list[dict], problems: list[str], opens: pd.DataFrame, meta: dict,
        committed=decisions.committed_at) -> dict:
    scored = [score_event(e, table, opens, committed) for e in sorted(events, key=lambda e: (e["date"], e["file"]))]
    live = [e for e in scored if e["on_time"]]
    late = [e for e in scored if e["on_time"] is False]
    pending = [e for e in scored if e["on_time"] is None]
    res = {"data": {**meta, "end": str(opens.index[-1].date()), "n_names": int(sum(c in opens.columns for c in table.index)),
                    "missing": [c for c in table.index if c not in opens.columns]},
           "map": {ch: {str(v): int((table[ch] == v).sum()) for v in (2, 1, -1, -2) if (table[ch] == v).any()} for ch in CHANNELS},
           "events": scored, "problems": problems, "n_live": len(live), "n_late": len(late), "n_pending": len(pending),
           "live": summarize(live), "late": summarize(late)}
    res["verdict"] = verdict(res["live"], len(live))
    return res


# ---- レポート ----

def _p(x, d=2):
    return "–" if x is None else f"{x * 100:+.{d}f}%"


def _summary_table(summary: dict) -> list[str]:
    L = ["| 日数 | 対象 | 出来事の数 | 差の平均（予想どおりなら +） | t値 | 予想どおりだった割合 |", "|---|---|---|---|---|---|"]
    for h in HORIZONS:
        part = summary[str(h)]
        rows = [("全部の経路", part["pooled"])] + [(f"{ch} {CHANNELS[ch]}", part["channels"][ch]["all"]) for ch in CHANNELS]
        for name, a in rows:
            if not a.get("n_events"):
                continue
            t = "–" if a["t"] is None else f"{a['t']:.2f}"
            L.append(f"| {h}営業日 | {name} | {a['n_events']} | {_p(a['mean'])} | {t} | {a['hit'] * 100:.0f}% |")
    return L + [""]


def _event_lines(events: list[dict]) -> list[str]:
    L = ["| 日付 | 出来事 | 経路と向き | 買う時点 | " + " | ".join(f"{h}営業日" for h in HORIZONS) + " |",
         "|---|---|---|---|" + "---|" * len(HORIZONS)]
    for e in events:
        ch = "、".join(f"{k}{'+' if v > 0 else '-'}" for k, v in e["channels"].items())
        cells = [_p(e["horizons"][str(h)]["pooled"]["mean"]) if str(h) in e["horizons"] else "まだ" for h in HORIZONS]
        L.append(f"| {e['date']} | {e['title']} | {ch} | {e['entry'] or '–'} | " + " | ".join(cells) + " |")
    return L + [""]


def to_markdown(res: dict) -> str:
    d = res["data"]
    L = ["# AIの進歩の影響の地図：採点", "",
         f"株価は Yahoo Finance（{d.get('fetched_on', '–')} 取得、〜{d['end']}）。地図の {d['n_names']} 銘柄。売買はしていない。**過去の動きであり、将来を保証しない。**",
         "決まりは `research/proposals/002-AIの進歩の影響の地図.md`。数字は、出来事の次の営業日の始値で買った場合の、地図の全銘柄の平均との差。"
         "予想の向きを掛けてあるので、予想どおりなら +。コストは引いていない（往復で約0.40%）。", "",
         "## 判定", "", f"**{res['verdict']}**", "",
         f"本番（次の営業日の9:00より前に記録）{res['n_live']} 件、参考（あとから記録）{res['n_late']} 件、まだ次の営業日が来ていない {res['n_pending']} 件。", ""]
    live = [e for e in res["events"] if e["on_time"]]
    late = [e for e in res["events"] if e["on_time"] is False]
    L += ["## 本番の出来事", ""]
    if live:
        L += _summary_table(res["live"]) + _event_lines(live)
    else:
        L += ["まだない。", ""]
    if late:
        L += ["## 参考：あとから記録した出来事", "",
              "**これは証拠として数えない。** 出来事を選んだのも、地図を作ったのも、その日より後。仕組みが動くことを確かめるために載せている。", ""]
        L += _summary_table(res["late"]) + _event_lines(late)
        L += ["経路ごとの内訳（20営業日。中心＝点が±2の銘柄、一部＝±1の銘柄）：", ""]
        for e in late:
            h = e["horizons"].get(str(MAIN_HORIZON))
            if not h:
                continue
            parts = [f"{ch} 中心 {_p(v['core']['mean'])}（{v['core']['n']}）／一部 {_p(v['related']['mean'])}（{v['related']['n']}）"
                     for ch, v in h["channels"].items()]
            L.append(f"- {e['date']} {e['title']}：" + "、".join(parts) + f"。全銘柄の平均は {_p(h['universe_mean'])}。")
        L.append("")
    L += ["## 地図の中身（点の付いた銘柄の数）", ""]
    for ch, name in CHANNELS.items():
        L.append(f"- {ch} {name}：" + "、".join(f"{'+' if int(v) > 0 else ''}{v} が {n}" for v, n in res["map"][ch].items()))
    L.append("")
    if d["missing"]:
        L += ["株価を取得できなかった銘柄：" + "、".join(d["missing"]) + "。", ""]
    if res["problems"]:
        L += ["## 形が正しくなくて採点しなかった記録", ""] + [f"- {p}" for p in res["problems"]] + [""]
    L += ["## 読み方と限界", "",
          "- 地図も、出来事を選ぶのも Claude の判断。すでに上がった銘柄に高い点を付けている可能性がある。",
          "- 出来事が少ないうちは、1件の偶然で数字が大きく動く。判定の欄が「まだ分からない」の間は、数字を根拠にしない。",
          "- 次の営業日の始値で買う前提なので、発表の当日の動きは入っていない。",
          "- 経路が4つ、日数が3つある。そのうち1つだけ良く見えても採らない。主に見るのは「20営業日・全部の経路」。"]
    return "\n".join(L) + "\n"


def write(res: dict, out_dir: str | Path = "reports") -> Path:
    d = Path(out_dir)
    d.mkdir(exist_ok=True)
    (d / "ai_map.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    path = d / "ai_map.md"
    path.write_text(to_markdown(res), encoding="utf-8")
    return path
