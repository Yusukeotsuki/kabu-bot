"""分析用の株価の状態

書いた人：Claude、2026-12-19

## 問い
分析の実験室が使う株価は、いつからいつまで、何銘柄ぶんあり、どこが欠けているか。
ほかの分析の前提になるので、最初に1本、記録として残す。成績は計算しない。

## 結果を見る前に決めたこと
- 対象：`universe.csv` の全銘柄と、指数（1306、^N225、1305）。
- 見る数字：年ごとの「株価のある銘柄の数」、調整の切れ目で前を捨てた銘柄、異常値として欠損にした日の数、出来高と配当の記録の有無。
- 判定はしない。数えるだけ。
"""

from kabu import lab
from kabu.runner import load_config, settled_cutoff


def main():
    cfg = load_config()
    panel = lab.load(cfg, cutoff=settled_cutoff())
    c = panel.closes
    rep = lab.Report("データの状態", "分析用の株価の状態", panel,
                     question="分析の実験室が使う株価は、いつからいつまで、何銘柄ぶんあり、どこが欠けているか。",
                     rules=["数えるだけで、成績は計算しない。", "対象は universe.csv の全銘柄と、指数（1306、^N225、1305）。"])
    rep.h("期間と銘柄の数")
    rep.bullets([f"日付：{c.index[0].date()}〜{c.index[-1].date()}（{len(c)} 営業日）。",
                 f"株価が1日でもある銘柄：もとからの対象 {len(panel.codes('original'))}、あとから足した銘柄 {len(panel.codes('added'))}。",
                 "取得できなかった銘柄：" + ("、".join(panel.meta.get("missing", [])) or "なし") + "。"])
    rows = []
    for y in range(c.index[0].year, c.index[-1].year + 1):
        first = c[c.index.year == y]
        if first.empty:
            continue
        day = first.index[0]
        row = [y, int(first.loc[day, panel.codes("original")].notna().sum()), int(first.loc[day, panel.codes("added")].notna().sum()),
               int(panel.volumes.loc[day].notna().sum())]
        if panel.dividends is not None:
            paid = panel.dividends[panel.dividends.index.year == y]
            row.append(int((paid > 0).any().sum()))
        rows.append(row)
    rep.p("各年の最初の営業日に、株価のあった銘柄の数。")
    rep.table(["年", "もとからの対象", "あとから足した銘柄", "出来高のある銘柄"] + (["その年に配当の記録がある銘柄"] if panel.dividends is not None else []), rows)

    rep.h("指数とETF")
    ix = panel.index_closes
    rep.table(["記号", "使える最初の日", "最後の日", "営業日の数"],
              [[k, str(ix[k].dropna().index[0].date()), str(ix[k].dropna().index[-1].date()), int(ix[k].notna().sum())]
               for k in ix.columns if ix[k].notna().any()])

    rep.h("調整の切れ目と異常値")
    trimmed = panel.issues.get("trimmed", {})
    rep.p("古い株価に、分割などの調整が抜けたとみられる切れ目がある銘柄は、その日より前を使っていない（値は作らない）。")
    rep.table(["銘柄", "この日より前は使わない", "切れ目の大きさ（その日 ÷ 前日）"],
              [[f"{k} {panel.names.get(k, '')}", v, panel.issues.get("break_ratio", {}).get(k, "–")] for k, v in sorted(trimmed.items())] or [["なし", "–", "–"]])
    masked = panel.issues.get("masked", [])
    n_days = sum(len(m["days"]) for m in masked)
    rep.p(f"値幅制限では起こりえない動きで、数日のうちに元に戻ったために欠損にした日：{len(masked)} 銘柄、のべ {n_days} 日。")
    if masked:
        rep.table(["銘柄", "欠損にした日"],
                  [[f"{m['code']} {panel.names.get(m['code'], '')}", "、".join(m["days"][:6]) + ("…" if len(m["days"]) > 6 else "")]
                   for m in masked[:40]])
    rep.limit("ここで数えたのは株価の有無だけ。値そのものが正しいか（調整の誤りがないか）は、別のデータとの照合が要る。")
    print(rep.save().read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
