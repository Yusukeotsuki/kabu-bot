# テクニカルの候補から Claude が選ぶ口座の判断

Claude が毎営業日の夕方に書く（`PLAYBOOK.md` の手順11）。一度 push したファイルは書き直さない。

- 候補は、毎日の実行が `signals_tech/日付.json` に出す（対象の全銘柄を、テクニカルの条件でふるいにかけたもの。決まりは `research/replay/screen.py`）。
- 形は `decisions/` と同じに、`rank`（候補の全部を、上がりそうな順に並べたもの）を足す。確かめ方：`python -m kabu check-decisions 日付 --account claude_tech`。
- 口座は 2026-12-21 の判断から（持ち主の指示。F-027・F-028）。採点は `reports/decisions_tech.md`。

## 判断の材料の変更の記録

| いつの判断から | 変更 | 理由 |
|---|---|---|
