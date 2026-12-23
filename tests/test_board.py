"""研究ボードの読み書き（tools/board.py）。架空の本文だけを使う。"""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("board", Path(__file__).parents[1] / "tools" / "board.py")
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)


def body(ranks=("H03", "H05", "未指定"), steps=("未着手", "調査・検証"), who=("—", "—", "—")):
    top = "\n".join(f"| {i} · x | {h} | {' | '.join(who)} |" for i, h in enumerate(ranks, 1))
    low = "\n".join(f"| {h} | {s} | — | — | — |" for h, s in zip(("H03", "H05"), steps))
    return ("前文\n\n### 🎯 研究の優先順位 ｜ オーナー決定欄\n\n| 順位 | 仮説ID | 立案 | 調査・検証 | 独立レビュー |\n|---|---|---|---|---|\n" + top +
            "\n\n### 進捗表 ｜ AIが更新する欄\n\n| 仮説ID | 次工程 | 日付・担当 | 分かったこと・根拠 | 次の一手・再開条件 |\n|---|---|---|---|---|\n" + low +
            "\n\n### ほかの表\n\n| H03 | ここは別の表 |\n|---|---|\n| H03 | 変えない |\n")


def test_nothing_starts_without_an_order():
    assert b.choose(body(ranks=("未指定",) * 3))[0] is None


def test_top_item_of_my_turn_is_chosen():
    assert b.choose(body())[0]["id"] == "H03" and b.choose(body())[0]["step"] == "立案"
    for step in ("独立レビュー", "待機", "判断待ち", "完了"):                 # 相手の番、結果待ちは飛ばす
        assert b.choose(body(steps=(step, "調査・検証")))[0]["id"] == "H05"
    assert b.choose(body(steps=("独立レビュー", "完了")), "ChatGPT")[0]["id"] == "H03"
    assert b.choose(body(who=("ChatGPT", "—", "Claude"), steps=("未着手", "完了")))[0] is None


def test_broken_board_stops():
    for bad in (body(ranks=("H03", "H03", "未指定")), body(who=("Gemini", "—", "—")), body(steps=("作業中", "完了")), body(ranks=("H99", "未指定", "未指定"))):
        with pytest.raises(ValueError):
            b.choose(bad)


def test_only_one_row_changes():
    old = body()
    new = b.replace(old, "H03", ["H03", "独立レビュー", "2026-12-24 Claude", "a|b\n改行", "次"])
    diff = [(x, y) for x, y in zip(old.splitlines(), new.splitlines()) if x != y]
    assert len(old.splitlines()) == len(new.splitlines()) and len(diff) == 1
    assert b.progress(new)["H03"][3] == "a\\|b 改行" and "| H03 | 変えない |" in new
    with pytest.raises(ValueError):
        b.replace(old, "H07", ["H07", "立案", "x", "x", "x"])
