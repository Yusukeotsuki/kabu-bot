# kabu-bot：日本株の模擬売買

[戦略一覧と採否](research/STRATEGIES.md) ｜ [日次の判断の採点](reports/decisions.md) ｜ [決算研究の使い方](research/earnings/README.md)

実際の発注は一切しません。株価データを取得し、決めたルールで売買したつもりの成績を計算します。

## できること

- **過去データでの検証**：2019年以降の株価で、各戦略がどうなっていたかをすぐ確認できます。
- **日々の模擬売買**：今日から毎営業日1回進めて、これからの成績を積み上げます。
- **レポート**：資産の推移と成績表を1枚のHTMLにまとめます。

## 最初の準備（Macのターミナルで1回だけ）

```
cd kabu-bot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 使い方

```
source .venv/bin/activate        # ターミナルを開き直したとき
python -m kabu fetch             # 株価を取得（数分）
python -m kabu backtest          # 過去データで検証
open reports/backtest.html       # レポートを開く

python -m kabu paper             # 日々の模擬売買を1回進める（株価の取得も行う）
open reports/paper.html
```

`paper` は平日の16時以降に1日1回実行します。実行し忘れた日があっても、次に実行したときにまとめて進みます。同じ日に何度実行しても結果は変わりません。

`python -m kabu research` は、仮想通貨（crypto-bot）で検証した「勢い」のルールを、2000年以降の株価で確かめます。結果は `reports/research_timing.md`。口座や日々の模擬売買には触れません。

`python -m kabu screen` は、決算の数字（JPX公式の J-Quants）で銘柄に点数を付け、その後の値動きと関係があるかを確かめます。結果は `reports/research_screen.md`。J-Quants のAPIキーが必要で、環境変数 `JQUANTS_API_KEY` から読みます（ファイルには書きません）。J-Quants の規約でデータの配布は禁止されているため、取得したデータそのものや銘柄ごとの数字は、Git にもレポートにも入れません。

動作確認だけなら `python -m kabu demo`（乱数で作った株価を使うので、成績としては読めません）。

## 入っている戦略

| 名前 | 中身 | 入れ替え |
|---|---|---|
| モメンタム | 過去約6か月で上がった銘柄を買う | 月1回 |
| 短期リバーサル | 直近5日で大きく下げた銘柄を買う | 週1回 |
| 低ボラティリティ | 値動きの小さい銘柄を買う | 月1回 |
| トレンド確認つきモメンタム | 相場全体が弱い間は現金で待つモメンタム | 月1回 |

このほかに、Claude の判断やきっかけで動く口座が4つあります。きっかけは、その日の騰落がふだんの荒さの3倍以上、または出来高が20日平均の3倍以上になった銘柄です（`kabu/signals.py`）。

| 名前 | 中身 |
|---|---|
| きっかけに機械的に従う | きっかけが出て、その日に上がった銘柄を、次の営業日の始値で買い、20営業日持つ |
| Claude が選ぶ | きっかけが出た銘柄と、その日の開示・ニュースを Claude が調べ、買う理由と「崩れる条件」を書けた銘柄だけを買う。手順は `PLAYBOOK.md`、判断は `decisions/`、採点は `reports/decisions.md` |
| テクニカルの候補から Claude が選ぶ | テクニカルの条件に当たった銘柄から選ぶ。判断は `decisions_tech/`、採点は `reports/decisions_tech.md` |
| 急落リバウンド | 5営業日で15%以上下げ、原因が会社の外にある銘柄を、Claude が「買ってはいけない理由」を見つけなければ買い、急落前の値段に戻ったら売る（60営業日まで）。判断は `decisions_rebound/`、採点は `reports/decisions_rebound.md` |

比較の基準は、TOPIX連動ETF（1306）を買って持ち続けた場合です。

どれも教科書的な基本形で、仕組みが正しく動くかを確かめるためのものです。

## 計算のルール

- 元手300万円（2026-12-18 に150万円から変更）、100株単位。目標額で100株買えない銘柄は飛ばして次の候補に進みます。
- 注文は、決めた日の翌営業日の始値で約定します。
- 手数料0.10%と約定のずれ0.10%を、買いと売りのそれぞれで差し引きます。
- 資産が最高値から25%減ったら全て売って停止します。再開するには `state/` の該当ファイルを消します。
- 数字はすべて `config.toml` で変えられます。

## 既知の限界

- 銘柄リスト（`universe.csv`）は現在の大型株と、関心のあるテーマ（theme の列）の銘柄です。過去に外れた銘柄が入っていないので、過去の成績は良く出やすくなります。
- 株価は分割と配当を調整した値です。昔の日付では実際の株価より低くなるため、当時は高くて100株を買えなかった銘柄を、買えたものとして計算している場合があります。
- 税金は入っていません。配当は、株価の調整を通じておおむね反映されています。
- データはYahoo Financeの非公式な取得です。止まることがあります。精度を上げるならJ-Quants（JPX公式）に切り替えます。

## ファイル

| 場所 | 中身 |
|---|---|
| `config.toml` | 元手、コスト、損失上限、戦略の設定 |
| `universe.csv` | 対象銘柄 |
| `kabu/sim.py` | 売買シミュレーター |
| `kabu/strategies.py` | 戦略 |
| `kabu/data.py` | 株価の取得と保存 |
| `kabu/runner.py` | 検証と日々の模擬売買の進行 |
| `kabu/signals.py`、`kabu/accounts.py`、`kabu/decisions.py` | きっかけの検出、きっかけで動く2つの口座、Claude の判断の確認と採点 |
| `kabu/rebound.py` | 急落リバウンドの口座（候補、売買、採点）。急落の計算は `research/verification/rebound.py` を使う |
| `PLAYBOOK.md`、`decisions/`、`signals/` | Claude の毎営業日の手順、Claude が書いた判断、その日のきっかけ（コードが書く） |
| `kabu/jquants.py`、`kabu/fundamentals.py`、`kabu/screen.py` | 研究用：決算の数字の取得、点数の付け方、その検証 |
| `kabu/timing.py`、`kabu/research.py` | 研究用：仮想通貨で検証した「勢い」のルールを株に当てはめる計算 |
| `kabu/report.py` | レポート |
| `tests/` | 自動テスト（`python -m pytest`） |
| `AGENTS.md`、`research/` | 複数のAIが作業するときの共通の決まりと、気づきを伝え合う場所（`research/FINDINGS.md` が気づきの記録） |
| `kabu/tsmom.py` | 研究用：時系列モメンタムを論文の形で、東証のETF10本で確かめる検証（`reports/research_tsmom.md`） |
| `kabu/lab.py`、`research/lab/`、`tools/lab.sh` | 分析の実験室：実際の株価で、問いをすぐ確かめるための共通の部品と入口（`.github/workflows/lab.yml`、使い方は `research/lab/README.md`） |
| `ai_map/`、`kabu/ai_map.py` | 研究用：AIの進歩で得をする会社・損をする会社の地図と、出来事のたびの採点（`reports/ai_map.md`、決まりは `research/proposals/002-…`） |
| `kabu/factors.py` | 研究用：論文にもとづく銘柄選びの候補（配当利回りなど9つ）を、株価と配当で確かめる検証（`reports/research_factors.md`、決まりは `research/proposals/001-…`） |
| `kabu/trigger_study.py` | 研究用：きっかけのあとに株価の動きが続くかの検証（`reports/research_triggers.md`） |

## GitHubで自動実行する（Macを使わない方法）

`.github/workflows/` に4つの自動実行を入れてあります。実行はGitHub側のサーバーで行われます。

| 名前 | いつ動くか | やること |
|---|---|---|
| backtest | GitHubの「Actions」画面から手動で実行 | 株価を取得して過去データで検証し、`reports/backtest.html` を保存 |
| paper | 平日16:37（日本時間）に自動。手動でも可 | 模擬売買を1回進め、`state/` と `reports/paper.html` を保存 |
| screen | GitHubの「Actions」画面から手動で実行 | 決算の数字を取得して点数の付け方を検証し、`reports/research_screen.md` を保存 |
| research | GitHubの「Actions」画面から手動で実行 | 長い期間の株価を取得して「勢い」のルールを検証し、`reports/research_timing.md` を保存 |

- 取引時間中に実行しても、その日の途中の株価は使いません。終値が確定した日（16時以降なら当日、それより前なら前日）までを処理します。
- 祝日など市場が休みの日は、新しい株価がないので何も進みません。
- 結果はリポジトリに自動で保存されます。

## 売買の流れと、各工程の担当

| 工程 | このツールでの担当 | 今後入れる候補 |
|---|---|---|
| 相場の監視 | `kabu/data.py`（日足を1日1回取得） | J-Quants（JPX公式データ） |
| シグナルの生成 | `kabu/strategies.py` | TA-Lib（指標の計算） |
| バックテストで選別 | `python -m kabu backtest` | vectorbt（多数の候補を高速に比較） |
| ポジション計算とリスク管理 | `kabu/sim.py` と `config.toml` の `[risk]` | skfolio（配分の最適化） |
| 注文の執行 | 模擬のみ（翌営業日の始値で約定したことにする） | 証券会社のAPI（検証が済んでから） |
| データの保存 | `state/`（JSON）と `reports/` | DuckDB（データが増えたら） |
| 成績の分析と改善 | `kabu/report.py` | QuantStats（詳細な成績表） |
| 自動実行 | GitHub Actions（`paper`） | 変更の予定なし |
