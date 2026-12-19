#!/usr/bin/env bash
# 分析の実験室を起動して、結果を手元に取り込む。
#   tools/lab.sh research/lab/data_health.py            いまのブランチで動かす
#   tools/lab.sh research/lab/foo.py --refresh          株価を取り直してから動かす
#   tools/lab.sh research/lab/foo.py -- 引数1 引数2      スクリプトに引数を渡す
# 先に、スクリプトをコミットして push しておくこと（GitHub の上で動くので、push していない変更は使われない）。
set -euo pipefail
script="${1:?動かすスクリプト（research/ の下の .py）を指定してください}"; shift || true
refresh=false; args=""
while [ $# -gt 0 ]; do
  case "$1" in
    --refresh) refresh=true ;;
    --) shift; args="$*"; break ;;
    *) echo "分からない指定：$1" >&2; exit 2 ;;
  esac
  shift
done
branch="$(git branch --show-current)"
if [ -n "$(git status --porcelain -- "$script")" ]; then
  echo "スクリプトに、コミットしていない変更があります。先にコミットして push してください。" >&2; exit 2
fi
remote="$(git ls-remote origin "refs/heads/$branch" | cut -f1)"
if [ "$remote" != "$(git rev-parse HEAD)" ]; then
  echo "手元と GitHub の中身が違います（ブランチ $branch）。push するか、pull してから動かしてください。" >&2; exit 2
fi
workflow="${LAB_WORKFLOW:-lab.yml}"
before="$(gh run list --workflow "$workflow" --branch "$branch" --limit 1 --json databaseId --jq '.[0].databaseId // 0')"
gh workflow run "$workflow" --ref "$branch" -f script="$script" -f args="$args" -f refresh="$refresh" >/dev/null
id="$before"
for _ in $(seq 1 30); do
  sleep 3
  id="$(gh run list --workflow "$workflow" --branch "$branch" --limit 1 --json databaseId --jq '.[0].databaseId // 0')"
  [ "$id" != "$before" ] && break
done
[ "$id" = "$before" ] && { echo "起動した実行が見つかりません。" >&2; exit 1; }
echo "実行 $id を待っています…"
if gh run watch "$id" --exit-status >/dev/null 2>&1; then
  git pull -q --rebase origin "$branch"
  # スクリプトが画面に出した内容（「分析を動かす」の出力）を表示する
  gh run view "$id" --log 2>/dev/null | awk -F'\t' '$2 == "分析を動かす" { sub(/^[^ ]+ /, "", $3); print $3 }' \
    | sed -e '1,/^##\[endgroup\]/d' || true
  # チャートの画像があれば、手元の lab_charts/ に取り込む（リポジトリには入れない）
  if gh api "repos/{owner}/{repo}/actions/runs/$id/artifacts" --jq '.artifacts[].name' 2>/dev/null | grep -qx lab-charts; then
    if gh run download "$id" -n lab-charts -D lab_charts >/dev/null 2>&1; then
      echo "チャートの画像を lab_charts/ に取り込みました："; find lab_charts -name '*.png' -newermt '-10 minutes' | sort
    else
      echo "チャートの画像を取り込めませんでした（表の数字は上のとおり使えます）。" >&2
    fi
  fi
  echo "終わりました（実行 $id）。レポートを書くスクリプトなら、結果は research/ の下にあります。"
else
  echo "失敗しました。出力の最後の部分：" >&2
  gh run view "$id" --log-failed 2>/dev/null | sed 's/^[^Z]*Z //' | tail -30 >&2
  exit 1
fi
