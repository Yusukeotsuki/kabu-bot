# Claude Code で行う日本株のテクニカル分析

このフォルダは研究専用です。Claude Code がシェルを利用できる環境で、問いに応じて計算を呼び出せます。プログラムはローカルCSVを読み、JSONを標準出力に返します。外部通信、APIキー、口座、発注、日々の判断ファイルは使いません。既存の日次運用には組み込まれていません。

## 最初に

1. リポジトリのルートで Python 3.11 以降と requirements.txt の依存関係を用意し、`python -m unittest -v research.technical.test_technical research.verification.test_breadth_audit` で確認します。テストでは合成データだけを使います。
2. 既存の調整済みCSV（`python -m kabu fetch` の保存形式）を `data_cache/` から読みます。別の保存先は `--cache ディレクトリ` で指定します。価格の取得は別作業です。入力の調整済みフラグや確定時刻は検証できないため、確定済みの取引日を指定してください。株価・認証情報は同梱しません。
3. 調整済みの close.csv、study では open.csv も必要です。先頭列は日本の取引日 YYYY-MM-DD、ほかの列は 6501 のような証券コードです。volume.csv は任意です。日付は昇順で一意、全営業日の行がそろったデータを用意します。指定日の行がなければ停止します。

## Claude に渡す依頼例

> 日立 6501 を指定日引け時点で調査してください。最初に snapshot を使い、必要に応じて series で過去の推移を確認してください。仮説と、それを否定する条件を先に記録してから study で過去の事例を調べてください。コマンド、指定日、母数、未満了件数、最悪例、欠測した資料を添え、調べた条件をすべて列挙してください。推定と事実を区別し、企業価値への影響は公表時点が明確な別資料で確認してください。既存口座や decisions/ を変更しないでください。

### 1　今どこにいるか

```bash
python -m research.technical.technical snapshot 6501 --asof 2026-12-16
```

5・25・75・200日単純移動平均と任意の主期間（既定200日）。gap_pct は終値の平均線からの乖離率、ma_change20_pct は平均線自体の20営業日前比。cross_up は前日平均以下から当日平均超へ、cross_down はその逆方向の下抜け。prior20_close_low/high は前日までの20終値の範囲で、支持線・抵抗線の候補です。volume_ratio20 は当日出来高÷前20日平均。null は取得不能・不足でありゼロと解釈しません。

任意で `--nikkei nik.csv --nasdaq nas.csv` を追加できます。各ファイルは見出し付き、日付・終値の2列で、休場日を除いた取引日ごとのデータを使います。米国は前回と今回の日本の寄りより前の直近米国終値どうしを比較します。同一の米国日なら変化率は null。指数は別途用意が必要で、標準の data_cache には含まれません。表示するのは指数の変化で、連れ安の因果推定は行いません。

### 2　最近の動きを遡る

```bash
python -m research.technical.technical series 6501 --asof 2026-12-16 --ma 25 --rows 30 --benchmark 1306
```

比較対象は表示行とその直前20営業日を点検します。主期間を変えてクロスの前後を確認できます。vs_benchmark20_pt は同一20営業日の騰落率差（ポイント）。日付を変えるときも目的の時点を必ず明示します。

### 3　過去に同じ局面はあったか

```bash
python -m research.technical.technical study 6501 --asof 2026-12-16 --start 2023-10-27 --ma 200 --signal near --band 2 --horizon 20
```

- near は乖離の絶対値が前日の帯域外から当日±2%以内に入った日。上からと下からを含みます。up / down は終値による上抜け／下抜け。start より前に少なくとも ma 日のデータが必要です。
- 翌始値から指定営業日後の始値まで。保有期間の重複を除き、期限が基準日より後なら pending に記録します。1件平均で、複利収益・AI成績ではありません。手数料と約定のずれは片道各10bp。手取りは (売却始値 / 購入始値) × ((10000 − bps)/(10000 + bps))² − 1。税金、単元、流動性、口座制約は含みません。
- `--benchmark 1306` は同じ日の費用後比較。`--delay 1` は入口と出口を1営業日遅らせ、`--bps 20` は費用倍。比較先を省略した場合は銘柄単独の記述で、優位性を示しません。全銘柄等額との比較は別途必要です。
- 価格に疑わしい40%以上の変化がある場合は停止します。正当な急変でも止まる保守的な点検です。自動修正はしません。データ源の分割・調整を調べてください。特に1306で2026年3月末を含む study は、[単位の問題](../verification/2026-12-19-breadth.md)で止まる場合があります。過去の補正を別の取得分に流用しないでください。
- 基準日より後の価格は計算に含めません。CSV自体が後日改訂された可能性や、欠けた営業日、モデルの既知情報までは排除できません。過去の条件探索と将来の評価を分け、結果を見た後の変更を記録してください。

### 追加の仮説

Python から `technical.read(ファイルパス, pd.Timestamp(基準日))`、`technical.price(価格表, コード, 価格表.index)`、`technical.indicators(終値Series, 期間)` を組み合わせて任意の集計を行えます。例は直近の上抜けのうち200日線自体が20営業日前より上向きだった日を抽出します。

```python
import pandas as pd
from pathlib import Path
from research.technical.technical import read, price, indicators

c = read(Path("data_cache/close.csv"), pd.Timestamp("2026-12-16"))
p = price(c, "6501", c.index)
x = indicators(p, 200)
print(x.loc[x.cross_up & (x.ma_change20_pct > 0)].tail(5))
```

[議論004](../threads/004-提案003への意見と質問.md) で提案した日々の判断の採点とは出口が異なります。study は始値どうしの比較です。

この例はリポジトリのルートから実行します。任意のPythonを実行する場合、シェル自体には読み取り専用の強制力はありません。検証用の入力だけを別フォルダに用意し、既存口座への書き込みと分離してください。

## トレンドライン（Claude が足した部品、2026-12-19）

`trend.py` は、この道具と同じ作法（手元のCSVを読むだけ、基準日より後を使わない、欠損や40%以上の変化で停止）で、トレンドラインを決まりで引きます。`read` と `price` は `technical.py` のものを使います。

```bash
python -m research.technical.trend lines 6501 --asof 2026-12-18 --cache data_cache_lab
python -m research.technical.trend chart 6501 --asof 2026-12-18 --cache data_cache_lab --out lab_charts/6501.png
python -m research.technical.trend lines 6501 --asof 2026-12-18 --k 8 --window 180 --tol 1.5    # 1つの長さだけを試す
```

- 目立つ安値・高値：前後 k 営業日の中で最も低い（高い）終値の日。基準日から k 営業日以内の日は未確定として使いません。
- 支持線：切り上がる（か、tol% 以内でほぼ同じ）安値を2つ結び、その後の終値が tol% を超えて下回っていない線のうち、触れた安値が最も多いもの。抵抗線は、切り下がる高値で同様。対数の値段の上の直線です。
- 既定は3つの長さ（短期 k=3・60日・1.0%、中期 k=5・120日・1.5%、長期 k=10・250日・2.0%）を常に全部返します。
- `support_break_today` / `resistance_break_today` は、前営業日までの値で引いた線を、基準日の終値が抜けたかどうか。線を引く際に基準日の値は使いません。
- 過去の検証（[結果](../verification/2026-12-19-trendline.md)、F-025）では、線の割り込み・上抜け・線の近くのいずれも、その後の値動き（全銘柄平均との差）を示しませんでした。状態の記述であり、売買の根拠ではありません。
- テスト：`python -m pytest -q research/technical/test_trend.py`（合成データのみ。先の値を変えても答えが変わらないこと、検証用の一括計算が日ごとの計算と一致することを含む）。
