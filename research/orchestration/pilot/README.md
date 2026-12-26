# 最初の受け渡し試験 disclosure-001

2026-12-23 JST。F-032のうちIR資料を取得できた後の処理だけを対象とする。上場会社の[英語財務報告書](https://www.subaru.co.jp/en/ir/library/pdf/frpt/frpt_2026.pdf) PDF 54ページ。公表時刻と半期別の帰属は未確認。既に調べた資料で動作確認したため、新しい投資仮説の検証には数えない。

- 00で受け付け、ChatGPTが01で調査範囲を確定。標準設定の次担当はClaude。
- 01のまま chatgpt_build を指定し、ChatGPTに交代。実際にこのチャットで順に調査、実装、照合した記録が02〜04。Claudeは未実行。04の次は同構成ならClaudeの独立検証、標準設定に戻すと人の確認待ち。手動試験用に04のまま残す。レビュー未了。
- 入力は公式資料をWeb閲覧した際の54ページのテキスト。本文は保存しない。注記23の費用の戻入は−38,978、注記24の損失は120,574、2項目の差引費用は81,596百万円。両者は別科目で、差引はここでの計算。5種類の入力破損（片方の数字を除く2通り、単位、年、括弧付きの値を消す）で停止を確認した。

```sh
cd research/orchestration
python router.py plan pilot/01.json
python router.py --profile chatgpt_build plan pilot/01.json
python router.py --profile chatgpt_build plan pilot/04.json
python router.py --profile chatgpt_only plan pilot/04.json
python pilot/check_notes.py /tmp/subaru-page54.txt
```

最後のコマンドは当該ページの抽出文が必要。英語の行名、ダッシュ、括弧、列の並びに依存し、別のPDF抽出器の出力では一致しない場合がある。他社用の汎用抽出器やTDnet自動取得は含まない。
