"""任意の読み取り専用アダプター。信頼できるmainから起動し、PR側のコードは実行しない。"""
import argparse
import base64
import json
import re
import subprocess

from .router import HERE, load, plan, require, sha, slug

REPO = "Yusukeotsuki/kabu-bot"


def read_api(path):
    result = subprocess.run(["gh", "api", "--hostname", "github.com", "--method", "GET",
                             f"repos/{REPO}/{path}"], capture_output=True, timeout=30)
    require(result.returncode == 0, "GitHubの権限と対象を確認")
    return json.loads(result.stdout)


def inspect(number, team, read=read_api):
    require(type(number) is int and number > 0, "PR番号が不正")
    meta = read(f"pulls/{number}")
    require(meta["base"]["repo"]["full_name"] == REPO and meta["base"]["ref"] == "main"
            and meta["head"]["repo"]["full_name"] == REPO
            and meta["user"]["login"] == REPO.split("/")[0], "対象外のリポジトリ・ブランチ・作成者")
    require(meta["state"] == "open" and meta["draft"] is False, "終了済みまたは下書き")
    title = meta["title"].split()
    require(len(title) >= 2 and title[0] == "[kabu-lab]" and slug(title[1]), "案件IDが不正")
    task, head = title[1], meta["head"]["sha"]
    require(sha(head), "headが不正")
    # PR本文から任意のURLやコマンドを受け取らない。
    file = read(f"contents/research/jobs/{task}/review.json?ref={head}")
    require(file["type"] == "file" and file["encoding"] == "base64"
            and 0 < file["size"] <= 65536, "案件ファイルの形式かサイズが不正")
    job = json.loads(base64.b64decode(file["content"].replace("\n", ""), validate=True))
    require(job["task"] == task, "PRと案件が一致しない")
    status = plan(job, team, head=head)
    require(status["state"] == "critic", "検証待ちではない")
    return dict(pr=number, **status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", type=int)
    args = parser.parse_args()
    try:
        print(json.dumps(inspect(args.number, load(HERE / "team.json")), ensure_ascii=False, indent=2))
    except (OSError, subprocess.TimeoutExpired, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
