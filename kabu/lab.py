"""分析の実験室：実際の株価で、思いついた問いをすぐ確かめるための共通の部品。

Claude の作業場所からは株価を取りに行けないので、分析は GitHub の自動実行（`.github/workflows/lab.yml`）の中で動かす。
`research/` の下に分析のスクリプトを1つ書き、`tools/lab.sh スクリプト` で起動すると、結果のレポートがそのブランチに戻ってくる。
使い方と決まりは `research/lab/README.md`。口座にも日々の模擬売買にも触れない。

ここにあるもの：
- `fetch` / `load`：長い期間の株価（始値・高値・終値・出来高、指数、配当と分割）を用意して、行=日付・列=銘柄の表にそろえる。
  異常な値の扱いは研究用のほかのコードと同じ（値は作らない。切れ目より前は使わない）。
- `forward`：「その日の次の営業日の始値で買い、N営業日あとに売る」場合の手取り。その日より後の値を、その日の判断に混ぜない形になっている。
- `spaced` / `event_study` / `stats` / `by_period`：出来事のあとの値動きを、日を単位にまとめる。
- `Report`：レポートの型。データの日付、対象、コスト、取り分けた年を見たかどうか、限界を、毎回同じ形で書く。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, research

HOLDOUT_FROM = "2020-01-01"          # これ以降は「取り分けた年」。条件を選ぶのに使わない（AGENTS.md の決まり11）
DEFAULTS = {"cache_dir": "data_cache_lab", "start": "2000-01-01", "extra": ["^N225", "1305"], "dividends": True,
            "out_dir": "research/lab"}


def settings(cfg: dict) -> dict:
    return {**DEFAULTS, **cfg.get("lab", {})}


def _today() -> str:
    return pd.Timestamp.now(tz="Asia/Tokyo").strftime("%Y-%m-%d")


def session(now=None) -> str:
    """きょうの終値が確定する前（16時より前）か、あとか。株価を使い回してよいかの判定に使う。"""
    now = now or pd.Timestamp.now(tz="Asia/Tokyo")
    return "close" if now.hour >= 16 else "open"


# ---- 株価の用意 ----

def fetch(cfg: dict, root: str | Path = ".", refresh: bool = False) -> dict:
    """株価を取得して置く。その日のうちに取得済みなら、取り直さない（refresh=True で取り直す）。

    ただし、きょうの終値が確定する前（16時より前）に取ったものは、確定のあとには使わない。
    朝に取った株価を夕方に使い回すと、その日の終値が入っていないため。
    """
    s, root = settings(cfg), Path(root)
    cache = root / s["cache_dir"]
    meta_path = cache / "meta.json"
    if not refresh and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        fresh = meta.get("fetched_on") == _today() and meta.get("session", "open") == session()
        if fresh and (not s["dividends"] or (cache / "dividends.csv").exists()):
            return {**meta, "reused": True}
    uni = data.load_universe(root / cfg["data"]["universe_file"])
    codes = uni["code"].tolist()
    bench = cfg["data"]["benchmark"]
    extras = [c for c in [bench, *s["extra"]] if c not in codes]
    meta = research.fetch(codes + extras, s["start"], cache)
    if s["dividends"]:
        from . import factors
        factors.fetch_dividends(codes, s["start"], cache)
    meta = {**meta, "session": session()}
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return {**meta, "reused": False}


@dataclass
class Panel:
    """行=日付・列=銘柄にそろえた株価と、その付帯情報。"""
    opens: pd.DataFrame
    closes: pd.DataFrame
    highs: pd.DataFrame
    volumes: pd.DataFrame
    index_opens: pd.DataFrame            # 指数やETF（基準の1306、^N225、1305 など）
    index_closes: pd.DataFrame
    names: dict
    themes: dict
    original: list                        # もとからの対象（過去にさかのぼる検証は、これを主に見る）
    added: list                           # あとから足した銘柄（あと知恵になるので、過去の検証では除く）
    cost: float                           # 片道のコスト（手数料＋約定のずれ）
    meta: dict
    issues: dict
    dividends: pd.DataFrame | None = None
    splits: pd.DataFrame | None = None
    raw_closes: pd.DataFrame | None = None    # 配当を引いていない終値（分割だけを調整）。配当利回りの計算用
    touched: set = field(default_factory=set)  # このレポートで見た期間（"dev" / "holdout"）。Report が書き出す

    def codes(self, which: str = "original") -> list:
        pool = {"original": self.original, "added": self.added, "all": self.original + self.added}[which]
        return [c for c in pool if c in self.closes.columns]

    def cut(self, start=None, end=None) -> "Panel":
        """期間で切る。どの期間を見たかを記録する。"""
        def f(df):
            if df is None:
                return None
            out = df
            if start is not None:
                out = out[out.index >= pd.Timestamp(start)]
            if end is not None:
                out = out[out.index <= pd.Timestamp(end)]
            return out
        lo = pd.Timestamp(start) if start is not None else self.closes.index[0]
        hi = pd.Timestamp(end) if end is not None else self.closes.index[-1]
        if lo < pd.Timestamp(HOLDOUT_FROM):
            self.touched.add("dev")
        if hi >= pd.Timestamp(HOLDOUT_FROM):
            self.touched.add("holdout")
        return replace(self, opens=f(self.opens), closes=f(self.closes), highs=f(self.highs), volumes=f(self.volumes),
                       index_opens=f(self.index_opens), index_closes=f(self.index_closes), dividends=f(self.dividends),
                       splits=f(self.splits), raw_closes=f(self.raw_closes))

    def dev(self) -> "Panel":
        """条件を選んでよい期間（取り分けた年より前）。"""
        return self.cut(end=pd.Timestamp(HOLDOUT_FROM) - pd.Timedelta(days=1))

    def holdout(self) -> "Panel":
        """取り分けた年。決まりを固定したあとに、1回だけ見る。"""
        return self.cut(start=HOLDOUT_FROM)


def load(cfg: dict, root: str | Path = ".", cutoff=None) -> Panel:
    from . import trigger_study
    s, root = settings(cfg), Path(root)
    cache = root / s["cache_dir"]
    frames, meta = research.load(cache)
    opens, closes, volumes, issues = trigger_study.wide_frames(frames, cutoff, cfg["data"].get("max_daily_ratio", 1.6))
    uni = data.load_universe(root / cfg["data"]["universe_file"])
    codes = [c for c in uni["code"].tolist() if c in closes.columns]
    added = set(cfg.get("research", {}).get("added", []))
    others = [c for c in closes.columns if c not in set(uni["code"])]
    highs = frames["High"].reindex(index=closes.index, columns=codes).where(closes[codes].notna())
    costs = cfg["costs"]
    panel = Panel(opens=opens[codes], closes=closes[codes], highs=highs,
                  volumes=volumes[codes] if volumes is not None else pd.DataFrame(index=closes.index, columns=codes),
                  index_opens=opens[others], index_closes=closes[others],
                  names=dict(zip(uni["code"], uni["name"])), themes={c: t for c, t in zip(uni["code"], uni["theme"]) if t},
                  original=[c for c in codes if c not in added], added=[c for c in codes if c in added],
                  cost=(costs["commission_bps"] + costs["slippage_bps"]) / 10_000, meta=meta, issues=issues)
    if (cache / "dividends.csv").exists():
        from . import factors
        raw, div, spl = factors.load_dividends(cache)
        panel.raw_closes = raw.reindex(index=closes.index, columns=codes).where(closes[codes].notna())
        panel.dividends = div.reindex(index=closes.index, columns=codes).fillna(0.0)
        panel.splits = spl.reindex(index=closes.index, columns=codes).fillna(0.0)
    return panel


# ---- 出来事のあとの値動き ----

def forward(opens: pd.DataFrame, hold: int, cost: float = 0.0, closes: pd.DataFrame | None = None) -> pd.DataFrame:
    """行 t に、「t の次の営業日の始値で買い、hold 営業日あとに売る」場合の手取りを置く。

    closes を渡さなければ、t+1+hold の始値で売る。渡せば、t+hold の終値で売る（買った日を1日目と数える）。
    cost は片道。買値に (1 + cost)、売値に (1 − cost) を掛ける。
    行 t の値は t より後の株価だけで決まるので、t までの値で作った印と組み合わせても先読みにならない。
    """
    buy = opens.shift(-1)
    sell = opens.shift(-(hold + 1)) if closes is None else closes.shift(-hold)
    return (sell * (1 - cost) / (buy * (1 + cost)) - 1).replace([np.inf, -np.inf], np.nan)


def spaced(flags: pd.Series, gap: int) -> pd.Series:
    """True の日のうち、前に採った日から gap 営業日以上あいた日だけを残す（前から順に決める。先の日は見ない）。"""
    out, last = pd.Series(False, index=flags.index), None
    for i, on in enumerate(flags.to_numpy()):
        if on and (last is None or i - last >= gap):
            out.iloc[i] = True
            last = i
    return out


def stats(xs) -> dict:
    """平均、t値（平均 ÷ 標準誤差）、プラスの割合、最悪と最良。値どうしは独立とみなす。"""
    xs = np.asarray(pd.Series(xs).dropna(), dtype=float)
    if len(xs) == 0:
        return {"n": 0, "mean": None, "t": None, "win": None, "worst": None, "best": None}
    t = float(xs.mean() / xs.std(ddof=1) * np.sqrt(len(xs))) if len(xs) >= 3 and xs.std(ddof=1) > 0 else None
    return {"n": int(len(xs)), "mean": float(xs.mean()), "t": t, "win": float((xs > 0).mean()),
            "worst": float(xs.min()), "best": float(xs.max())}


def event_study(fwd: pd.DataFrame, mask: pd.DataFrame, min_names: int = 10) -> dict:
    """印の付いた銘柄の、その後の値動きを、同じ日の全銘柄の平均と比べる。日を単位にまとめる。

    fwd と mask は、行=日付・列=銘柄。mask が True の銘柄の平均（その日ごと）から、同じ日の全銘柄の平均を引く。
    同じ日の銘柄は一緒に動くので、t値は「日ごとの差」から計算する。件数（銘柄×日）のt値は出さない。
    """
    mask = mask.reindex(index=fwd.index, columns=fwd.columns).fillna(False).astype(bool) & fwd.notna()
    every = fwd.mean(axis=1).where(fwd.notna().sum(axis=1) >= min_names)
    picked = fwd.where(mask).mean(axis=1)
    days = pd.DataFrame({"picked": picked, "all": every, "n": mask.sum(axis=1)}).dropna()
    days = days[days["n"] > 0]
    days["diff"] = days["picked"] - days["all"]
    return {"days": days, "n_events": int(days["n"].sum()), "picked": stats(days["picked"]), "all": stats(days["all"]),
            "diff": stats(days["diff"])}


def by_period(series: pd.Series, bounds: list) -> dict:
    """bounds = [(名前, 開始, 終了), …]。期間ごとに stats を返す。"""
    out = {}
    for name, a, b in bounds:
        s = series
        if a:
            s = s[s.index >= pd.Timestamp(a)]
        if b:
            s = s[s.index <= pd.Timestamp(b)]
        out[name] = stats(s)
    return out


# ---- レポート ----

def pct(x, d: int = 2) -> str:
    return "–" if x is None or x != x else f"{x * 100:+.{d}f}%"


def num(x, d: int = 2) -> str:
    return "–" if x is None or x != x else f"{x:.{d}f}"


class Report:
    """分析のレポート。毎回同じ見出し（データ、対象、コスト、見た期間、限界）が付く。"""

    def __init__(self, name: str, title: str, panel: Panel, question: str, rules: list[str], author: str | None = None):
        if not question.strip() or not rules:
            raise ValueError("問い（question）と、結果を見る前に決めたこと（rules）を書いてください。")
        self.name, self.title, self.panel = name, title, panel
        self.question, self.rules = question, rules
        self.author = author or os.environ.get("LAB_AUTHOR", "Claude")
        self.body: list[str] = []
        self.limits: list[str] = []

    def h(self, text: str):
        self.body += [f"## {text}", ""]

    def p(self, text: str):
        self.body += [text, ""]

    def bullets(self, items: list[str]):
        self.body += [f"- {x}" for x in items] + [""]

    def table(self, headers: list[str], rows: list[list]):
        self.body += ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
        self.body += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]

    def stats_row(self, name: str, s: dict) -> list:
        return [name, s["n"], pct(s["mean"]), num(s["t"]), "–" if s["win"] is None else f"{s['win'] * 100:.0f}%", pct(s["worst"])]

    STATS_HEADERS = ["", "日数", "平均", "t値", "プラスの割合", "最悪の日"]

    def limit(self, text: str):
        self.limits.append(text)

    def markdown(self) -> str:
        p = self.panel
        seen = {"dev": f"{HOLDOUT_FROM[:4]}年より前", "holdout": f"取り分けた年（{HOLDOUT_FROM[:4]}年以降）"}
        looked = "、".join(seen[k] for k in ("dev", "holdout") if k in p.touched) or "期間で切っていない（全期間）"
        L = [f"# {self.title}", "",
             f"{self.author}、{_today()}。株価は Yahoo Finance（{p.meta.get('fetched_on', '–')} 取得、〜{p.closes.index[-1].date()}）。"
             "**過去の動きであり、将来を保証しない。売買はしていない。**", "",
             "## 問い", "", self.question, "",
             "## 結果を見る前に決めたこと", ""] + [f"- {r}" for r in self.rules] + ["",
             "## 条件", "",
             f"- 対象：もとからの {len(p.original)} 銘柄、あとから足した {len(p.added)} 銘柄（過去にさかのぼる検証では、あと知恵になるので除くのが基本）。",
             f"- コスト：片道 {p.cost * 100:.2f}%（`lab.forward` に cost を渡した場合）。税金は入っていない。",
             f"- 見た期間：{looked}。" + ("**取り分けた年を見ている。** この結果をもとに条件を選び直さない。" if "holdout" in p.touched or not p.touched else ""),
             ""] + self.body
        L += ["## 限界", "",
              "- 対象は現在の大型株が中心。過去に外れた銘柄や上場廃止の銘柄がない（生き残りの偏り）。",
              "- Yahoo Finance の調整済みの株価。" + (f"調整の切れ目より前を使わなかった銘柄が {len(p.issues.get('trimmed', {}))} ある。" if p.issues.get("trimmed") else "")]
        L += [f"- {x}" for x in self.limits]
        return "\n".join(L) + "\n"

    def save(self, root: str | Path = ".", out_dir: str = DEFAULTS["out_dir"]) -> Path:
        d = Path(root) / out_dir
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{_today()}-{self.name}.md"
        path.write_text(self.markdown(), encoding="utf-8")
        return path


# ---- スクリプトの起動 ----

def resolve_script(script: str, root: str | Path = ".") -> Path:
    """動かしてよいのは、このリポジトリの research/ の下にある .py だけ。"""
    root = Path(root).resolve()
    path = (root / script).resolve()
    allowed = (root / "research").resolve()
    if path.suffix != ".py" or allowed not in path.parents or not path.is_file():
        raise ValueError(f"動かせるのは research/ の下にある .py だけです：{script}")
    return path
