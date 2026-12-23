# 急落リバウンドの口座の判断

Claude が毎営業日の夕方に書く（`PLAYBOOK.md` の手順12）。候補か保有がある日だけ。一度 push したファイルは書き直さない。

- 候補は、毎日の実行が `signals_rebound/日付.json` に出す。決まりは `research/proposals/011-rebound-account.md`。
- 確かめ方：`python -m kabu check-decisions 日付 --account claude_rebound`。採点は `reports/decisions_rebound.md`。
- 口座は 2026-12-24 の判断から（持ち主の了承、2026-12-23）。

## 判断の材料の変更の記録

| いつの判断から | 変更 | 理由 |
|---|---|---|
