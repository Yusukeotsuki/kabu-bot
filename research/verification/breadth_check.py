"""提案003（Codex、市場全体が売られた日）の主条件を、別のコードと取り直したデータで確かめる。

Claude、2026-12-19。`python research/verification/breadth_check.py` で株価を取得し、`research/verification/2026-12-19-breadth.md` を書く。
口座にも日々の模擬売買にも触れない。

確かめること（結果を見る前に、ここに書いて固定した）：

1. **再計算**：Codex と同じ期間（2023-10-27〜2026-12-16）で、主条件の判定日・社数・全122社の平均・該当社の平均が一致するか。
2. **見ていない期間への延長**：同じ決まりを一切変えずに、2001年〜2023-10-26 に当てる。
   Codex は 2023〜2026年を繰り返し見て条件を選んだと書いている。それより前の期間は、この条件にとって見ていない期間。
   見るのは2つだけ：
   (a) 判定日のあとの全銘柄の平均は、ふつうの日のあとの平均より高いか（市場が広く売られたあとは反発しやすいか）
   (b) 同じ判定日の中で、売られた銘柄は全銘柄の平均より高いか（候補を絞ることに価値があるか）
   (c) 前向きの実験（提案003の第二段階）で「選ぶ力」を見分けるのに、判定日が何回要るか（2b。1回目の結果を見たあとに足した）
3. **1306 のデータ**：Codex が見つけた 2026-03-30・31 の単位のずれが、日々の模擬売買の「相場が弱い」の判定（200日平均）に入っていないか。

決まり（Codex の主条件のまま）：
- その日を含む25営業日の終値の平均の97%以下にある銘柄を数える。割合が 37/122 未満から 37/122 以上に移った日が判定日。
- 前の判定日から20営業日未満の日は採らない。
- 次の営業日の始値で買い、判定日の21営業日あとの始値で売る。コストは片道0.2%（(9990/10010)^2 を掛ける）。
- 銘柄は同額、日は同じ重み。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from kabu import data, research, trigger_study  # noqa: E402
from kabu.runner import load_config, settled_cutoff  # noqa: E402

THRESHOLD = 37 / 122
GAP, HOLD, MA, LEVEL = 20, 20, 25, 0.97
COST = (9990 / 10010) ** 2
MIN_NAMES = 60

# Codex の記録（research/proposals/evidence/breadth-20261219.md）。判定日、社数、全122社、該当社均等（%）
CODEX = [("2023-12-08", 40, 7.10, 9.23), ("2024-04-17", 51, 4.77, 4.62), ("2024-05-30", 37, 1.94, 1.03),
         ("2024-07-24", 43, -1.55, -2.02), ("2024-09-09", 42, 6.38, 10.40), ("2024-10-25", 47, 2.04, 0.62),
         ("2024-11-26", 44, 0.99, 1.74), ("2025-01-14", 46, 1.78, 0.37), ("2025-02-20", 40, 2.90, 4.37),
         ("2025-03-31", 47, -2.51, -2.86), ("2025-10-02", 42, 6.37, 2.15), ("2025-11-19", 37, 2.18, 0.50),
         ("2026-01-28", 39, 9.28, 3.44), ("2026-03-04", 61, -2.59, -3.68), ("2026-04-02", 42, 2.39, 12.00),
         ("2026-05-14", 42, 0.64, -0.81), ("2026-06-25", 37, 4.12, 8.21), ("2026-08-19", 38, 0.51, 1.33),
         ("2026-10-15", 41, -0.05, -7.07)]


def breadth(closes: pd.DataFrame):
    ma = closes.rolling(MA, min_periods=MA).mean()
    valid = closes.notna() & ma.notna()
    low = (closes <= LEVEL * ma) & valid
    return low, valid, low.sum(axis=1), valid.sum(axis=1)


def forward(opens: pd.DataFrame) -> pd.DataFrame:
    """判定日 t に対して、t+1 の始値で買い t+21 の始値で売った手取り。行 t に置く。"""
    return (COST * opens.shift(-(HOLD + 1)) / opens.shift(-1) - 1).replace([np.inf, -np.inf], np.nan)


def study(opens, closes, start, end) -> dict:
    """start〜end の判定日を拾う。売りの日がまだ来ていない判定日は、平均から除く（満了前）。"""
    low, valid, n, total = breadth(closes)
    fwd = forward(opens)
    days = closes.index
    frac = (n / total).where(total >= MIN_NAMES)
    lo, hi = days.searchsorted(pd.Timestamp(start)), days.searchsorted(pd.Timestamp(end), side="right")
    events, last = [], None
    for i in range(max(lo, 1), hi):
        if np.isnan(frac.iloc[i]) or np.isnan(frac.iloc[i - 1]):
            continue
        if frac.iloc[i - 1] < THRESHOLD <= frac.iloc[i] and (last is None or i - last >= GAP):
            events.append(i)
            last = i
    rows = []
    for i in events:
        r = fwd.iloc[i].dropna()
        if i + HOLD + 1 >= len(days) or len(r) < MIN_NAMES:
            rows.append({"day": days[i], "n": int(n.iloc[i]), "names": int(total.iloc[i]), "equal": None, "low": None})
            continue
        sel = low.iloc[i].reindex(r.index).fillna(False)
        rows.append({"day": days[i], "n": int(n.iloc[i]), "names": int(total.iloc[i]), "equal": float(r.mean()),
                     "low": float(r[sel].mean()) if sel.any() else None,
                     "spread": float(r[sel].std(ddof=1)) if sel.sum() >= 3 else None, "n_low": int(sel.sum())})
    base = fwd.iloc[max(lo, 1):hi]
    base = base.mean(axis=1).where(base.notna().sum(axis=1) >= MIN_NAMES).where(frac.iloc[max(lo, 1):hi].notna()).dropna()
    return {"events": rows, "base_mean": float(base.mean()) if len(base) else None, "base_days": int(len(base))}


def _t(xs) -> float | None:
    xs = np.asarray(xs, dtype=float)
    if len(xs) < 3 or xs.std(ddof=1) == 0:
        return None
    return float(xs.mean() / xs.std(ddof=1) * np.sqrt(len(xs)))


def summarize(res: dict) -> dict:
    done = [e for e in res["events"] if e["equal"] is not None]
    eq = np.array([e["equal"] for e in done])
    pair = np.array([e["low"] - e["equal"] for e in done if e["low"] is not None])
    out = {"n": len(done), "pending": len(res["events"]) - len(done), "base": res["base_mean"], "base_days": res["base_days"]}
    if len(done):
        out.update(mean=float(eq.mean()), win=int((eq > 0).sum()), worst=float(eq.min()),
                   diff=float(eq.mean() - res["base_mean"]), t_diff=_t(eq - res["base_mean"]),
                   low=float(np.mean([e["low"] for e in done if e["low"] is not None])) if len(pair) else None,
                   low_minus_equal=float(pair.mean()) if len(pair) else None, t_low=_t(pair),
                   low_better=int((pair > 0).sum()), n_pair=len(pair))
    return out


def p(x, d=2):
    return "–" if x is None else f"{x * 100:+.{d}f}%"


def f2(x):
    return "–" if x is None else f"{x:.2f}"


def check_1306(cfg) -> list[str]:
    """日々の模擬売買と同じ取り方で 1306 を取り、2026-03-30・31 の値と、200日平均への影響を見る。"""
    o, c, _ = data.fetch_yfinance(["1306"], cfg["data"]["start"])
    raw = c["1306"].dropna()
    L = ["| 日付 | 取得したままの終値 | 前日比 |", "|---|---|---|"]
    win = raw.loc["2026-03-25":"2026-04-03"]
    ratio = raw / raw.shift(1)
    for d, v in win.items():
        L.append(f"| {d.date()} | {v:.1f} | {ratio.loc[d]:.3f} 倍 |")
    _, cc, issues = data.quality_filter(o, c, max_ratio=cfg["data"].get("max_daily_ratio", 1.6))
    kept = cc["1306"].dropna() if "1306" in cc.columns else pd.Series(dtype=float)
    masked = sorted(set(raw.index) - set(kept.index))
    L += ["", f"- 前日比が1.6倍超または1/1.6未満の日（取得したまま）：{int(((ratio > 1.6) | (ratio < 1 / 1.6)).sum())} 日。",
          f"- 異常値の確認（`data.quality_filter`）で欠損にされた日：{len(masked)} 日" +
          ("（" + "、".join(str(d.date()) for d in masked[:8]) + "）" if masked else "") + "。",
          f"- 1306 が対象から外されたか：{'外された' if '1306' not in cc.columns or kept.empty else '外されていない'}。"]
    if len(raw) >= 200 and len(kept) >= 200:
        L.append(f"- 最新日（{raw.index[-1].date()}）の200日平均：取得したまま {raw.iloc[-200:].mean():.2f}、確認のあと {kept.iloc[-200:].mean():.2f}。"
                 f"終値は {raw.iloc[-1]:.2f}。")
    return L


def main():
    cfg = load_config(ROOT / "config.toml")
    added = set(cfg["research"]["added"])
    bench = cfg["data"]["benchmark"]
    codes = [c for c in data.load_universe(ROOT / cfg["data"]["universe_file"])["code"].tolist() if c not in added and c != bench]
    cache = ROOT / "data_cache_verify"
    meta = research.fetch(codes, "2000-01-01", cache)
    frames, _ = research.load(cache)
    opens, closes, _, issues = trigger_study.wide_frames(frames, settled_cutoff(), cfg["data"].get("max_daily_ratio", 1.6))
    opens, closes = opens[[c for c in codes if c in opens.columns]], closes[[c for c in codes if c in closes.columns]]

    # 1. 再計算（Codex と同じ終わりの日で切る）
    cut = closes.index <= pd.Timestamp("2026-12-16")
    rep = study(opens[cut], closes[cut], "2023-10-27", "2026-12-16")
    L = ["# 提案003の主条件を確かめた記録", "",
         f"Claude、{meta['fetched_on']}。コードは `research/verification/breadth_check.py`（Codex のコードは使っていない）。"
         f"株価は Yahoo Finance を取り直したもの（{meta['fetched_on']} 取得、〜{closes.index[-1].date()}）。当初の {closes.shape[1]} 銘柄。",
         "確かめることと決まりは、結果を見る前にコードの冒頭に書いた。**過去の動きであり、将来を保証しない。**", "",
         "## 1. 再計算：Codex と同じ期間（2023-10-27〜2026-12-16）", "",
         "| 判定日 | 社数（Claude / Codex） | 全銘柄の平均（Claude / Codex） | 該当社の平均（Claude / Codex） | 一致 |", "|---|---|---|---|---|"]
    mine = {str(e["day"].date()): e for e in rep["events"]}
    theirs = {d: (n, a, b) for d, n, a, b in CODEX}
    same = 0
    for d in sorted(set(mine) | set(theirs)):
        m, t = mine.get(d), theirs.get(d)
        if m and m["equal"] is None and not t:
            L.append(f"| {d} | {m['n']} / – | まだ満了していない | – | – |")
            continue
        ok = bool(m and t and m["n"] == t[0] and abs(m["equal"] * 100 - t[1]) < 0.05 and abs((m["low"] or 0) * 100 - t[2]) < 0.05)
        same += ok
        L.append(f"| {d} | {m['n'] if m else '–'} / {t[0] if t else '–'} | {p(m['equal']) if m else '–'} / {f'{t[1]:+.2f}%' if t else '–'} | "
                 f"{p(m['low']) if m else '–'} / {f'{t[2]:+.2f}%' if t else '–'} | {'○' if ok else '×'} |")
    s = summarize(rep)
    L += ["", f"- 一致した判定日：{same} / {len(theirs)}（社数が同じで、2つの平均の差が0.05ポイント未満）。",
          f"- Claude の集計：満了 {s['n']} 日、全銘柄の平均 {p(s.get('mean'))}（Codex は +2.46%）、該当社の平均 {p(s.get('low'))}（Codex は +2.29%）。"
          f"プラスの日 {s.get('win')}、最悪の日 {p(s.get('worst'))}。",
          f"- 同じ期間の、すべての日を開始日にした場合の平均：{p(s['base'])}（{s['base_days']} 日。Codex は +1.38%、743日）。", ""]

    # 2. 見ていない期間への延長
    L += ["## 2. 同じ決まりを、2001年〜2023-10-26 に当てた（この条件にとって、見ていない期間）", "",
          "決まりは一切変えていない。銘柄が122より少ない時期は、割合（37/122）で判定した。順位を付けられる銘柄が60に満たない日は使っていない。", "",
          "| 期間 | 判定日（満了） | 判定日のあとの全銘柄の平均 | ふつうの日のあとの平均 | 差 | 差のt値 | プラスの日 | 最悪の日 | "
          "該当社 − 全銘柄 | そのt値 | 該当社が上回った日 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    periods = [("2001〜2009年", "2001-01-04", "2009-12-31"), ("2010〜2019年", "2010-01-01", "2019-12-31"),
               ("2020年〜2023-10-26", "2020-01-01", "2023-10-26"), ("2001年〜2023-10-26（通し）", "2001-01-04", "2023-10-26"),
               ("2023-10-27〜2026-12-16（Codex が見た期間）", "2023-10-27", "2026-12-16")]
    detail = {}
    for name, a, b in periods:
        src_o, src_c = (opens[cut], closes[cut]) if a == "2023-10-27" else (opens, closes)
        r = study(src_o, src_c, a, b)
        s = summarize(r)
        detail[name] = r
        if not s["n"]:
            L.append(f"| {name} | 0 | – | {p(s['base'])} | – | – | – | – | – | – | – |")
            continue
        L.append(f"| {name} | {s['n']} | {p(s['mean'])} | {p(s['base'])} | {p(s['diff'])} | {f2(s['t_diff'])} | {s['win']} / {s['n']} | "
                 f"{p(s['worst'])} | {p(s['low_minus_equal'])} | {f2(s['t_low'])} | {s['low_better']} / {s['n_pair']} |")
    L += ["", "- 「差」は、判定日のあとの平均から、同じ期間のふつうの日のあとの平均を引いたもの。t値は、判定日ごとの値のばらつきから計算した（判定日どうしは20営業日以上離れている）。",
          "- 「該当社 − 全銘柄」は、同じ判定日の中で、25日平均の97%以下にあった銘柄の平均から、全銘柄の平均を引いたもの。", "",
          "年ごとの判定日の数と、判定日のあとの全銘柄の平均（2001年〜2023-10-26）：", ""]
    whole = [e for e in detail["2001年〜2023-10-26（通し）"]["events"] if e["equal"] is not None]
    by = {}
    for e in whole:
        by.setdefault(e["day"].year, []).append(e["equal"])
    L.append("、".join(f"{y}年 {len(v)}回 {p(float(np.mean(v)), 1)}" for y, v in sorted(by.items())) + "。")
    worst = sorted(whole, key=lambda e: e["equal"])[:5]
    L += ["", "悪かった判定日（下から5つ）：" + "、".join(f"{e['day'].date()} {p(e['equal'], 1)}（{e['n']} / {e['names']} 社）" for e in worst) + "。", ""]

    # 2b. 前向きの実験に必要な回数の目安
    L += ["## 2b. 前向きの実験で「選ぶ力」を見分けるのに要る判定日の数（目安）", "",
          "提案003の第二段階は、判定日ごとに「該当社の全部を買う」と「Claude が選んだものだけ買う」を比べる。"
          "選んだ銘柄が、該当社の平均を d ポイント上回る力があるとして、それを t値2で見分けるのに要る判定日の数を、過去の散らばりから見積もった。",
          "該当社の中から K 銘柄を選ぶとき、でたらめに選んでも平均との差は 1回あたり 散らばり × √((1 − K/N) / K) だけぶれる。"
          "要る回数は (2 × ぶれ ÷ d)² 。判定日どうしは独立とみなした（甘い見積もり）。", "",
          "| 期間 | 判定日の数 | 1年あたり | 該当社の数（平均） | 該当社の中の騰落の散らばり（平均） | K=5 で d=1 / 2 ポイント | K=8 で d=1 / 2 ポイント |",
          "|---|---|---|---|---|---|---|"]
    for name, a, b in periods[3:]:
        ev = [e for e in detail[name]["events"] if e.get("spread") is not None]
        years = (pd.Timestamp(b) - pd.Timestamp(a)).days / 365.25
        sd, nn = float(np.mean([e["spread"] for e in ev])), float(np.mean([e["n_low"] for e in ev]))
        cells = []
        for k in (5, 8):
            noise = sd * np.sqrt((1 - k / nn) / k)
            cells.append(" / ".join(f"{(2 * noise / d) ** 2:.0f}回（約{(2 * noise / d) ** 2 / (len(ev) / years):.0f}年）" for d in (0.01, 0.02)))
        L.append(f"| {name} | {len(ev)} | {len(ev) / years:.1f}回 | {nn:.0f} | {sd * 100:.1f}% | {cells[0]} | {cells[1]} |")
    L.append("")

    # 3. 1306 のデータ
    L += ["## 3. 1306 の 2026-03-30・31 のデータ（日々の模擬売買と同じ取り方）", ""] + check_1306(cfg) + [""]

    L += ["## データについて", "",
          f"- 古い株価に調整の切れ目があり、その日より前を使わなかった銘柄：{len(issues['trimmed'])}。",
          "- 対象は現在の大型株。過去に外れた銘柄や上場廃止の銘柄がない（生き残りの偏り）。下げのあとに戻らなかった会社が入っていないので、反発は良く出やすい。",
          "- 税金は入っていない。売買の単位、資金の上限、口座の停止は入れていない。"]
    out = ROOT / "research" / "verification" / "2026-12-19-breadth.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
