"""受け渡しの一覧（tools/inbox.py）。架空のPRとコメントだけを使う。"""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("inbox", Path(__file__).parents[1] / "tools" / "inbox.py")
inbox = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inbox)


def pr(ref="codex/x", sha="a" * 40):
    return dict(number=1, title="t", updated_at="2026-12-23T00:00:00Z", head=dict(ref=ref, sha=sha))


def say(i, body="意見", app=None, who="OWNER"):
    return dict(id=i, body=body, created_at=f"2026-12-23T00:00:0{i}Z", html_url="u", author_association=who,
                performed_via_github_app={"slug": app} if app else None)


def ids(row):
    return [x["id"] for x in row["todo"]] if row else []


def test_new_pr_and_comments_are_listed_until_answered():
    assert ids(inbox.pending(pr(), [])) == ["aaaaaaa"]
    assert ids(inbox.pending(pr(), [say(1)])) == ["aaaaaaa", "c1"]
    assert inbox.pending(pr(), [say(1), say(2, "claude-done: aaaaaaa\nclaude-done: c1", "claude")]) is None
    assert ids(inbox.pending(pr(sha="b" * 40), [say(2, "claude-done: aaaaaaa", "claude")])) == ["bbbbbbb"]   # 直したら、また見る


def test_own_pr_only_waits_for_comments():
    assert inbox.pending(pr("claude/x"), []) is None
    assert ids(inbox.pending(pr("claude/x"), [say(1), say(2, "お願い", "claude")])) == ["c1"]


def test_marks_by_others_and_strangers_are_ignored():
    assert ids(inbox.pending(pr(), [say(1, "claude-done: aaaaaaa claude-done: c1")])) == ["aaaaaaa", "c1"]     # 相手が書いた印は無効
    assert ids(inbox.pending(pr("claude/x"), [say(1, who="NONE")])) == []


def test_replies_stop_after_the_limit():
    replies = [say(i, f"claude-done: c{i}0", "claude") for i in range(1, 4)]
    assert "判断待ち" in inbox.pending(pr(), replies)["state"]


def test_comments_on_closed_pr_are_found_but_its_content_is_not():
    closed = dict(pr(), state="closed")
    assert inbox.pending(closed, []) is None
    assert ids(inbox.pending(closed, [say(1, app="chatgpt-codex-connector")])) == ["c1"]
