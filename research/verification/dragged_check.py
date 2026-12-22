"""「市場に引きずられた下げ」と「自社の過去より割安」は、買う土台になるか（過去の株価での確認）

書いた人：Claude、2026-12-19。持ち主の考え：日経平均やNYダウが下げたとき、引きずられて下げすぎる銘柄がある。
配当利回りやPBRが、その会社の過去より割安なときも、下げすぎ。その上で、AIは「本当にここで買ってよいか」、
買ってはいけない理由（自社の悪い材料）を探す役にする。ここでは、AIを足す前の「土台」の成績を確かめる。

## 問い
1. 土台1：市場が大きく下げた日に、市場との連動の強さ（ベータ）から見込まれる程度に下げた銘柄（引きずられた銘柄）は、その後、同じ日の全銘柄の平均より上がるか。
2. 土台2：配当利回りが、その会社の過去5年の中央値より3割以上高い銘柄（株価が、配当に比べて、いつもより安い）は、その後、同じ日の全銘柄の平均より上がるか。

## 結果を見る前に決めたこと
- 対象：もとからの122銘柄（あとから足した銘柄は除く）。株価は分析の実験室のもの（2000年〜）。
- 売買：印の日の次の営業日の始値で買い、20営業日あとの始値で売る。コスト片道0.2%。物差しは、同じ日に同じ売買をした全銘柄の平均。
- 市場が大きく下げた日：日経平均（^N225）の5営業日の騰落が −5% 以下、または、NYダウ（^DJI）の5営業日の騰落が −5% 以下。
  NYダウは、日本のその日の引けの時点で分かっている値（米国の日付が、その日より前の最後の終値）を使う。
  NYダウが取れなければ、取れなかったと書き、日経平均だけで判定する（ほかの指数で代えない）。
- 土台1の銘柄：その日の5営業日の騰落 r が −5% 以下で、かつ、自社の分 e = r − β × 日経平均の5営業日の騰落 が −3% 以上（市場で説明できない下げが小さい）。
  β は、その日の5営業日前までの250営業日の日々の騰落を、日経平均の日々の騰落に回帰した傾き（200日以上そろう銘柄だけ）。
  参考：自社の分が大きい銘柄（r ≤ −5% かつ e < −3%）。AIが「買ってはいけない理由」で外したい銘柄の、値動きだけでの近似。
- 土台2の銘柄：配当利回り（直近365日の配当の合計 ÷ 調整前の終値。配当の記録は63営業日遅らせて使う。分割の近くの配当は使わない。F-015・F-016）を、
  その銘柄の前日までの1250営業日の中央値（750日以上そろう銘柄だけ）で割った比が1.3以上。月の最後の営業日に判定する。
- 参考：土台1と、配当利回りの比が1.2以上の両方に当たる銘柄。
- 主に見る数字：土台1は市場が大きく下げた日、土台2は月の最後の営業日ごとに、「印の銘柄の平均 − 全銘柄の平均」を出し、
  前に採った日から20営業日以上あいた日だけでまとめた平均とt値。
- 土台として使ってよい条件：2019年までで、平均 +0.5ポイント以上・t値2以上。かつ、取り分けた年（2020年〜）でも同じ向き。
  満たさなければ、その土台にAIの判断を足しても救いにくい、として扱う。
- 試した組み合わせは全部書く。条件を選び直さない。2019年までと取り分けた年を、それぞれ1回だけ見る。

    tools/lab.sh research/verification/dragged_check.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from kabu import factors, lab, research
from kabu.runner import load_config, settled_cutoff

HOLD = 20
DROP = -0.05
OWN = -0.03
RATIO = 1.3
BOTH_RATIO = 1.2
MIN_DIFF, MIN_T = 0.005, 2.0
BOUNDS = [("2001〜2009", "2001-01-01", "2009-12-31"), ("2010〜2019", "2010-01-01", "2019-12-31"), ("2020〜", "2020-01-01", None)]


def dow_on_japan_days(calendar: pd.DatetimeIndex) -> tuple[pd.Series | None, str]:
    """日本の各営業日の引けの時点で分かっているNYダウの5営業日の騰落。取れなければ None と理由。"""
    try:
        research.fetch(["^DJI"], "2000-01-01", "data_cache_dji")
        frames, _ = research.load("data_cache_dji")
        dji = frames["Close"]["^DJI"].dropna()
        dji = dji[dji > 0]
    except Exception as exc:                                   # 取れなければ、作らずに止める（日経平均だけで判定する）
        return None, f"NYダウを取得できなかった（{type(exc).__name__}）"
    if len(dji) < 1000:
        return None, f"NYダウの値が少なすぎる（{len(dji)}日）"
    r5 = dji / dji.shift(5) - 1
    idx = r5.index.searchsorted(calendar, side="left") - 1    # その日より前の、最後の米国の日付
    vals = [r5.iloc[i] if i >= 0 else np.nan for i in idx]
    return pd.Series(vals, index=calendar), f"NYダウ：{dji.index[0].date()}〜{dji.index[-1].date()}、{len(dji)}日"


def betas(r: pd.DataFrame, m: pd.Series, days) -> pd.DataFrame:
    pos = {d: i for i, d in enumerate(r.index)}
    out = pd.DataFrame(np.nan, index=list(days), columns=r.columns)
    R, M = r.to_numpy(), m.to_numpy()
    for d in days:
        i = pos[d]
        lo, hi = i - 255, i - 5
        if lo < 0:
            continue
        y, x = R[lo:hi], M[lo:hi]
        for j in range(R.shape[1]):
            ok = ~np.isnan(y[:, j]) & ~np.isnan(x)
            if ok.sum() >= 200:
                xv, yv = x[ok], y[ok, j]
                vx = xv.var()
                if vx > 0:
                    out.iat[out.index.get_loc(d), j] = float(((xv - xv.mean()) * (yv - yv.mean())).mean() / vx)
    return out


def study(fwd: pd.DataFrame, mask: pd.DataFrame, days, period) -> dict:
    a, b = period
    keep = [d for d in days if (a is None or d >= pd.Timestamp(a)) and (b is None or d <= pd.Timestamp(b))]
    m = mask.reindex(index=fwd.index, columns=fwd.columns).fillna(False).astype(bool)
    m.loc[~m.index.isin(keep)] = False
    res = lab.event_study(fwd, m)
    d = res["days"]
    flags = pd.Series(fwd.index.isin(d.index), index=fwd.index)
    sp = lab.spaced(flags, HOLD)
    sp_days = d.loc[d.index.intersection(sp[sp].index)]
    res["spaced"] = lab.stats(sp_days["diff"])
    res["spaced_picked"] = lab.stats(sp_days["picked"])
    res["spaced_index"] = sp_days.index
    return res


def verdict(dev, hold) -> str:
    s, h = dev["spaced"], hold["spaced"]
    if s["mean"] is None or s["t"] is None:
        return "判定できない（日数が足りない）"
    if s["mean"] >= MIN_DIFF and s["t"] >= MIN_T and h["mean"] is not None and h["mean"] > 0:
        return "満たす"
    if s["mean"] < 0:
        return "満たさない（2019年までで、全銘柄の平均を下回った）"
    if not (s["mean"] >= MIN_DIFF and s["t"] >= MIN_T):
        return "満たさない（2019年までで、差か t値が足りない）"
    return "満たさない（取り分けた年で逆向き）"


def main():
    cfg = load_config()
    panel = lab.load(cfg, cutoff=settled_cutoff())
    codes = panel.codes("original")
    closes, opens = panel.closes[codes], panel.opens[codes]
    cal = closes.index
    nk = panel.index_closes["^N225"].reindex(cal)
    nk5 = nk / nk.shift(5) - 1
    dow5, dow_note = dow_on_japan_days(cal)
    drop_nk = nk5 <= DROP
    drop_dow = (dow5 <= DROP) if dow5 is not None else pd.Series(False, index=cal)
    drop = (drop_nk | drop_dow).fillna(False)
    drop_days = [d for d in cal[drop.to_numpy()] if d >= pd.Timestamp("2001-01-01")]

    r = closes.pct_change(fill_method=None)
    m = nk.pct_change(fill_method=None)
    b = betas(r, m, drop_days)
    r5 = (closes / closes.shift(5) - 1).loc[drop_days]
    e = r5 - b.mul(nk5.loc[drop_days], axis=0)
    dragged = (r5 <= DROP) & (e >= OWN) & b.notna()
    own = (r5 <= DROP) & (e < OWN) & b.notna()

    y = factors.dividend_yield(panel.raw_closes[codes], panel.dividends[codes], panel.splits[codes], lag=63)
    usual = y.shift(1).rolling(1250, min_periods=750).median()
    ratio = y / usual.where(usual > 0)
    month_end = pd.Series(cal, index=cal).groupby(cal.to_period("M")).max().tolist()
    month_end = [d for d in month_end if d >= pd.Timestamp("2001-01-01")]
    cheap = (ratio >= RATIO).loc[month_end]
    both = dragged & (ratio.loc[drop_days] >= BOTH_RATIO)

    fwd = lab.forward(opens, hold=HOLD, cost=panel.cost)
    dev, hold_ = (None, "2019-12-31"), ("2020-01-01", None)
    tests = {
        "土台1：引きずられた下げ（市場が下げた日）": (dragged, drop_days),
        "参考：自社の分が大きい下げ（市場が下げた日）": (own, drop_days),
        "参考：市場が下げた日の、下げた銘柄の全部（r ≤ −5%）": (r5 <= DROP, drop_days),
        "土台2：配当利回りが自社の過去より3割以上高い（月末）": (cheap, month_end),
        "参考：土台1かつ配当利回りの比が1.2以上": (both, drop_days),
    }
    res = {name: {"dev": study(fwd, mk, ds, dev), "hold": study(fwd, mk, ds, hold_)} for name, (mk, ds) in tests.items()}
    whole = {name: study(fwd, mk, ds, (None, None)) for name, (mk, ds) in tests.items()}

    rep = lab.Report("dragged", "市場に引きずられた下げと、自社の過去より割安：買う土台になるか", panel,
                     question="市場が大きく下げた日に、市場との連動から見込まれる程度に下げた銘柄、および、配当利回りが自社の過去5年の中央値より3割以上高い銘柄は、その後20営業日に、同じ日の全銘柄の平均より上がるか。",
                     rules=["市場が大きく下げた日：日経平均の5営業日の騰落 −5% 以下、または、NYダウ（その日の引けの時点で分かっている値）の5営業日の騰落 −5% 以下。",
                            "土台1：5営業日の騰落 −5% 以下、かつ、自社の分（騰落 − β × 日経平均の騰落）が −3% 以上。β は5営業日前までの250営業日。",
                            "土台2：配当利回り（配当は63営業日遅らせる）÷ 前日までの1250営業日の中央値 が1.3以上。月の最後の営業日に判定。",
                            "次の営業日の始値で買い、20営業日あとの始値で売る。コスト片道0.2%。物差しは同じ日の全銘柄の平均。",
                            "主に見る数字：20営業日以上あいた日だけでまとめた「印の銘柄 − 全銘柄」の平均とt値。",
                            "土台として使ってよい条件：2019年までで平均 +0.5ポイント以上・t値2以上、かつ取り分けた年でも同じ向き。",
                            "試した5つを全部書く。条件を選び直さない。"])
    rep.h("判定（土台として使ってよいか）")
    rows = []
    for name in tests:
        d, h = res[name]["dev"], res[name]["hold"]
        main_ = name.startswith("土台")
        rows.append([name, d["spaced"]["n"], lab.pct(d["spaced"]["mean"]), lab.num(d["spaced"]["t"]),
                     h["spaced"]["n"], lab.pct(h["spaced"]["mean"]), lab.num(h["spaced"]["t"]),
                     verdict(d, h) if main_ else "（参考）"])
    rep.table(["印", "日数（〜2019、あけた日）", "全銘柄との差（〜2019）", "t値（〜2019）", "日数（2020〜）", "全銘柄との差（2020〜）", "t値（2020〜）", "判定"], rows)
    rep.p("「あけた日」は、前に採った日から20営業日以上あいた日だけ。保有期間が重ならないので、t値をそのまま読める。")

    rep.h("すべての日を使った場合（参考。保有期間が重なるのでt値は大きく出る）")
    rows = []
    for name in tests:
        d, h = res[name]["dev"], res[name]["hold"]
        rows.append([name, d["n_events"], lab.pct(d["diff"]["mean"]), lab.num(d["diff"]["t"]), h["n_events"], lab.pct(h["diff"]["mean"]), lab.num(h["diff"]["t"])])
    rep.table(["印", "件数（〜2019、銘柄×日）", "差（〜2019）", "t値", "件数（2020〜）", "差（2020〜）", "t値"], rows)

    rep.h("時期ごと（あけた日、全銘柄との差）")
    rows = []
    for name in tests:
        w = whole[name]
        sp_diff = w["days"].loc[w["spaced_index"], "diff"]
        per = lab.by_period(sp_diff, BOUNDS)
        rows.append([name] + [f"{lab.pct(per[bn]['mean'])}（t {lab.num(per[bn]['t'])}、{per[bn]['n']}）" for bn, _, _ in BOUNDS])
    rep.table(["印"] + [bn for bn, _, _ in BOUNDS], rows)

    rep.h("市場の下げのあとの、印の銘柄そのものの騰落（あけた日。全銘柄の平均を引かない）")
    rows = []
    for name in list(tests)[:3] + [list(tests)[4]]:
        w = whole[name]
        rows.append([name, lab.pct(w["spaced_picked"]["mean"]), lab.num(w["spaced_picked"]["t"]),
                     lab.pct(w["spaced_picked"]["worst"]), "–" if w["spaced_picked"]["win"] is None else f"{w['spaced_picked']['win'] * 100:.0f}%"])
    rep.table(["印", "平均（20営業日）", "t値", "最悪", "プラスの割合"], rows)
    every = fwd.mean(axis=1).where(fwd.notna().sum(axis=1) >= 10)
    rep.p(f"比べる値：全期間の、すべての日の全銘柄の平均（20営業日）は {lab.pct(every[every.index >= pd.Timestamp('2001-01-01')].mean())}。")

    rep.h("件数")
    n_nk = int(drop_nk[drop_nk.index >= pd.Timestamp('2001-01-01')].sum())
    n_dow = int(drop_dow[drop_dow.index >= pd.Timestamp('2001-01-01')].sum())
    rep.bullets([dow_note,
                 f"市場が大きく下げた日（2001年〜）：{len(drop_days)}日（日経平均で {n_nk}、NYダウで {n_dow}。重なりあり）。",
                 f"土台1の銘柄の数（市場が下げた日の平均）：{dragged.sum(axis=1).mean():.1f}。自社の分が大きい銘柄：{own.sum(axis=1).mean():.1f}。",
                 f"土台2の銘柄の数（月末の平均）：{cheap.sum(axis=1).mean():.1f}。配当利回りの比が出せた銘柄（月末の平均）：{ratio.loc[month_end].notna().sum(axis=1).mean():.1f}。"])
    rep.limit("対象は現在の大型株（生き残りの偏り）。下げたまま上場廃止になった銘柄は入っていない。下げた銘柄を買う検証では、成績を良く見せる向きに効く。")
    rep.limit("PBR は、過去の純資産の数字が取れないので、試していない。配当利回りは、Yahoo Finance の配当の記録による（F-015・F-016の扱い）。")
    rep.limit("「自社の分が大きい下げ」は、AIが外したい銘柄の、値動きだけでの近似。実際にAIが開示やニュースで外せるかは、ここでは分からない。")
    rep.limit("市場の下げの日は、続けて起きる（2008年など）。あけた日だけでまとめているが、独立な出来事の数は、日数より少ない。")
    path = rep.save(out_dir="research/verification")
    print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
