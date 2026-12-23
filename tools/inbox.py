"""ほかのAIからの、まだ返事をしていないもの（PRとコメント）を並べる。GitHub を読むだけで、何も書かない。

    python tools/inbox.py            一覧（なければ「なし」）

決まり（AGENTS.md の「自動の受け渡し」）：
- 見るのは、開いているPRのうち、持ち主のアカウントが、このリポジトリのブランチから出したものだけ。ほかの人のPRやコメントは数だけ出し、中身は出さない。
- 自分（Claude）のコメントは、投稿に使ったアプリの名前で見分ける。書いた文章の名乗りでは見分けない。
- 済んだ印は、返事のコメントに書く `claude-done: 番号`。番号は、コメントなら c123、PRの中身なら先頭のコミットの7文字。
- 1つのPRへの自動の返事は3回まで。超えたら「持ち主の判断待ち」にして、返事をしない。
"""
import json
import re
import subprocess

REPO, APP, LIMIT = "Yusukeotsuki/kabu-bot", "claude", 3


def api(path):
    out = subprocess.run(["gh", "api", "--paginate", "--slurp", f"repos/{REPO}/{path}"], capture_output=True, text=True, check=True).stdout
    return [x for page in json.loads(out) for x in page]


def mine(c):
    return ((c.get("performed_via_github_app") or {}).get("slug")) == APP


def pending(pr, comments):
    """1つのPRの未対応。戻り値は dict（番号、種類、状態、対応するもの）か、なければ None。"""
    own = [c for c in comments if mine(c)]
    said = "\n".join(c["body"] or "" for c in own)
    done = set(re.findall(r"claude-done:\s*(\w+)", said))
    todo = []
    head = pr["head"]["sha"][:7]
    if not pr["head"]["ref"].startswith("claude/") and head not in done and head not in said:
        todo.append(dict(id=head, kind="PRの中身", at=pr["updated_at"]))
    todo += [dict(id=f"c{c['id']}", kind="コメント", at=c["created_at"], url=c["html_url"]) for c in comments
             if not mine(c) and c["author_association"] == "OWNER" and f"c{c['id']}" not in done]
    if not todo:
        return None
    auto = sum("claude-done:" in (c["body"] or "") for c in own)
    return dict(pr=pr["number"], title=pr["title"], branch=pr["head"]["ref"], replies=auto,
                state="持ち主の判断待ち（返事が3回に達した）" if auto >= LIMIT else "未対応", todo=sorted(todo, key=lambda x: x["at"]))


def main():
    rows, others = [], 0
    for pr in api("pulls?state=open&per_page=100"):
        if pr["author_association"] != "OWNER" or (pr["head"]["repo"] or {}).get("full_name") != REPO:
            others += 1
            continue
        n = pr["number"]
        comments = api(f"issues/{n}/comments?per_page=100") + api(f"pulls/{n}/comments?per_page=100")
        others += sum(c["author_association"] != "OWNER" and not mine(c) for c in comments)
        row = pending(pr, comments)
        if row:
            rows.append(row)
    rows.sort(key=lambda r: r["todo"][0]["at"])
    print(json.dumps(rows, ensure_ascii=False, indent=1) if rows else "なし")
    if others:
        print(f"持ち主以外からのPR・コメントが {others} 件（読まない。持ち主に件数だけ伝える）")


if __name__ == "__main__":
    main()
