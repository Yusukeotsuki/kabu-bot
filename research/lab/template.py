"""（ここに題名）

書いた人：Claude、YYYY-MM-DD

## 問い
（1〜2文で。何が分かれば、次の行動が変わるか）

## 結果を見る前に決めたこと
- 対象：
- 決まり（いつ買い、いつ売るか。数字はここで固定する）：
- 物差し（何と比べるか）：
- 見る数字（主に見るものを1つ。ほかは参考）：
- どうなったら採らないか：
- 見る期間（条件を選ぶなら 2019年まで。取り分けた年は、決まりを固定したあとに1回だけ）：

このファイルをコミットして push してから、`tools/lab.sh research/lab/このファイル.py` で動かす。
結果を見たあとで決まりを変えたくなったら、変える前の結果を残して、「結果を見たあとに足した」と書いて足す。
"""

from kabu import lab
from kabu.runner import load_config, settled_cutoff


def main():
    cfg = load_config()
    panel = lab.load(cfg, cutoff=settled_cutoff())
    dev = panel.dev()                                   # 条件を選んでよい期間
    codes = dev.codes("original")                       # あとから足した銘柄は、過去の検証では除く
    opens, closes = dev.opens[codes], dev.closes[codes]

    # 例：前の日から5%以上下げた銘柄の、その後20営業日
    fwd = lab.forward(opens, hold=20, cost=panel.cost)  # 次の営業日の始値で買い、20営業日あとの始値で売る。コスト込み
    mask = closes / closes.shift(1) - 1 <= -0.05        # その日までの値だけで決まる印
    res = lab.event_study(fwd, mask)                    # 同じ日の全銘柄の平均と比べる。日を単位にまとめる

    rep = lab.Report("template", "（題名）", panel,
                     question="（問い）",
                     rules=["（結果を見る前に決めたことを、ここにも書く）"])
    rep.h("結果")
    rep.table(rep.STATS_HEADERS, [rep.stats_row("印の付いた銘柄", res["picked"]), rep.stats_row("同じ日の全銘柄", res["all"]),
                                  rep.stats_row("差", res["diff"])])
    rep.limit("（この分析に固有の限界）")
    print(rep.save().read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
