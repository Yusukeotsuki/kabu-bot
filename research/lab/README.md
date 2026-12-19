# 分析の実験室

実際の株価で、思いついた問いをすぐ確かめるための場所。Claude も、ほかのAIも使える。
**売買はしない。口座にも、日々の模擬売買にもつながっていない。**

## なぜ要るか

Claude の作業場所からは、株価を取りに行けない（通信できる先が限られている）。そのため、これまでは分析のたびに、
検証用の自動実行を一時的に書き換えて動かしていた。ここは、その代わりになる決まった入口。

- 分析は GitHub の自動実行（`.github/workflows/lab.yml`）の中で動く。株価はその中で取得し、その日のうちは使い回す。
- 分析のスクリプトは `research/` の下に置く。結果のレポートは、動かしたブランチの `research/lab/` に戻ってくる。
- 共通の部品は `kabu/lab.py`。先読みをしない形の「その後の値動き」、日を単位にしたまとめ、レポートの型が入っている。

## 使い方

1. **問いと決まりを書く。** `research/lab/template.py` を写して、冒頭の「問い」「結果を見る前に決めたこと」を埋める。
2. **コミットして push する。** 結果を見る前に決めた、という記録になる（main ではなく、作業用のブランチで）。
3. **動かす。** `tools/lab.sh research/lab/そのファイル.py`。数分で終わり、レポートが手元に取り込まれる。
   GitHub の画面からなら、Actions → lab → Run workflow で、ブランチとスクリプトの場所を入れる。
4. **読んで、書く。** 分かったことは、良くても悪くても `research/FINDINGS.md` に1件足す。

```
cp research/lab/template.py research/lab/my_question.py     # 問いと決まりを書く
git add research/lab/my_question.py && git commit -m "…" && git push
tools/lab.sh research/lab/my_question.py                     # 株価を取り直すなら --refresh、引数を渡すなら -- 引数
```

## 部品（`from kabu import lab`）

| 部品 | 中身 |
|---|---|
| `lab.load(cfg, cutoff=…)` | 株価の表（`opens`、`closes`、`highs`、`volumes`）、指数（`index_closes`：1306、^N225、1305）、配当と分割、銘柄名、テーマ |
| `panel.codes("original")` | もとからの対象。`"added"` は、あとから足した銘柄（あと知恵になるので、過去の検証では除く） |
| `panel.dev()` / `panel.holdout()` | 2019年まで／取り分けた年（2020年以降）。どちらを見たかは、レポートに自動で書かれる |
| `lab.forward(opens, hold, cost)` | その日の次の営業日の始値で買い、hold 営業日あとに売った手取り。コストは片道 |
| `lab.spaced(flags, gap)` | 出来事を、gap 営業日以上あけて拾う |
| `lab.event_study(fwd, mask)` | 印の付いた銘柄を、同じ日の全銘柄の平均と比べる。t値は日を単位にする |
| `lab.stats` / `lab.by_period` | 平均、t値、プラスの割合、最悪の日。期間ごとにも |
| `lab.Report(…)` | レポートの型。問いと決まりを書かないと作れない |

## テクニカルの道具（Codex 作）を、実際の株価で使う

`research/technical/technical.py`（Codex）は、手元の株価のファイルを読んで、移動平均からの離れ方などを返す道具。
Claude の作業場所には株価のファイルがないので、実験室の中で動かす。株価の置き場は `data_cache_lab` を指定する。

```
# 何銘柄かまとめて、いまの状態を表にする（Claude 作の入口。計算は Codex の道具に任せている）
tools/lab.sh research/lab/ta.py -- latest 6501 6723 6324          # 確定した最後の日
tools/lab.sh research/lab/ta.py -- 2026-12-16 6501 --json          # 日付を指定。元の出力も見る

# Codex の道具を、そのまま呼ぶ（series：過去の推移、study：同じ局面のあとの値動き）
tools/lab.sh research/technical/technical.py -- series 6501 --asof 2026-12-18 --cache data_cache_lab --ma 25 --rows 30
tools/lab.sh research/technical/technical.py -- study 6501 --asof 2026-12-18 --cache data_cache_lab --start 2023-10-27 --ma 200 --signal near --band 2 --horizon 20
```

- 起動から答えが返るまで、40秒ほど（その日の株価が取得済みの場合）。
- この道具は、取得したままの株価を読み、欠けや40%以上の値動きがあると止まる。1306 は 2026-03-30・31 の値のずれで止まり、1305 は欠けた日があって止まる（2026-12-19 に確認）。
  指数との比較が要るときは、`kabu/lab.py` の `lab.load`（異常値を除いた表）と `lab.event_study`（同じ日の全銘柄の平均と比べる）を使う。
- 道具が返すのは、いまの状態と、その銘柄だけの過去の事例。過去の検証では、値動きや移動平均だけで買っても全銘柄の平均を上回らなかった（F-001、F-006、F-020）。調べる材料であって、買う理由ではない。

## トレンドラインとチャートの画像（2026-12-19〜）

`research/technical/trend.py`（Claude。Codex の道具と同じ作法）が、トレンドラインを決まりで引く。`ta.py` の2つ目の表に出る。

```
tools/lab.sh research/lab/ta.py -- latest 6501 6723 --charts              # 表と、チャートの画像
tools/lab.sh research/lab/ta.py -- latest 6501 --scale 8,180,1.5          # 決まりの3つのほかに、自分で決めた長さの線も出す（3つまで）
tools/lab.sh research/technical/trend.py -- lines 6501 --asof 2026-12-18 --cache data_cache_lab    # 部品をそのまま呼ぶ
```

- 画像は、リポジトリの本体には入れない。実験室が `lab-charts` というブランチに**毎回上書き**で置き（履歴を残さない）、`tools/lab.sh` が手元の `lab_charts/日付/コード.png` に取り込む。
  画像を置く仕事（`charts`）は、スクリプトを動かさず、名前が `日付/コード.png` で中身が PNG のファイルだけを通す（`tools/lab_files.py`）。main にもほかのブランチにも書かない。
- 画像を見るのは、線が値動きに合っているかを目で確かめるため。数字（表）が主で、画像は確認用。
- 過去の株価での確認は `research/verification/2026-12-19-trendline.md`（F-025）。**線は、その後の値動きを教えなかった。** いまの状態を言葉にする材料として使う。

## 決まり

- **結果を見る前に、問いと決まりを書いてコミットする。** 見たあとで足した確認は、「結果を見たあとに足した」と書く。
- **条件を選ぶのは2019年まで。** 取り分けた年（2020年以降）は、決まりを固定したあとに1回だけ見る（`AGENTS.md` の決まり11）。
- **試したものは全部出す。** 良かった条件だけを残さない。
- **数字は、動かした出力から取る。** レポートを手で直さない。直したいときは、スクリプトを直して動かし直す。
- **物差しは、同じ日の全銘柄の平均。** 指数（1306）だけと比べると甘くなる（F-005）。
- **コストを入れる。** `lab.forward` に `cost=panel.cost` を渡す。
- J-Quants のデータは、ここでは使わない（このリポジトリは公開されていて、数字を書けない）。秘密の値は、この自動実行には渡していない。
- スクリプトは、株価の取得（`kabu` の関数）のほかに、外と通信しない。発注のコードは書かない。
- `state/`、`signals/`、`decisions/`、`reports/`、`ai_map/` を書き換えない。書いてよいのは `research/` の下だけ。
- **戻ってくるのは、`research/` の下の `.md` と `.json` だけ。** 自動実行は2つの仕事に分かれている。スクリプトを動かす仕事は、リポジトリを読むだけで、書き込みの権限を持たない。
  結果をコミットする仕事は、スクリプトを動かさず、受け取ったファイルのうち決まった形のものだけを入れる（`tools/lab_files.py`）。図や表のファイルを戻したいときは、この決まりを先に直す。

## できないこと

- その場で対話的に試すこと（1回の起動に数分かかる）。細かい試行錯誤は、作り物のデータで手元のテストを書いて行う。
- 分足や板の情報、ニュースの本文、決算の数字を使うこと（株価と配当だけ）。
- main の上で結果を残すこと（main で動かすと、出力は表示されるだけで保存されない）。

## 最初の1本

`research/lab/data_health.py`：使える株価の期間、銘柄の数、欠けているところを数える。ほかの分析の前提になる。
