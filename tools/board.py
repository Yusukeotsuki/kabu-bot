"""研究ボード（Issue #28）の表を読み、自分の番の案件を1つ選ぶ。進捗表は、1行だけを書きかえる。

    python tools/board.py next                          自分（Claude）の番の案件（なければ「なし」と理由）
    python tools/board.py set H03 --step 独立レビュー --who "Claude" --found "…" --next "…"      何が変わるかを表示するだけ
    python tools/board.py set H03 …（同じ） --write      実際に書く

- 順位と担当（オーナー決定欄）は読むだけ。書きかえる機能を持たない。
- 書く直前にもう一度読み、その行のほかが1文字も変わらないことを確かめてから書く。書いたあとに読み直す。
- 表の形が決まりと違うとき、同じIDが2回あるときは、直さずに止まる。
"""
import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone

REPO, ISSUE, ME = "Yusukeotsuki/kabu-bot", 28, "Claude"
STEPS = ("未着手", "立案", "調査・検証", "独立レビュー", "判断待ち", "待機", "完了")
DEFAULT = {"立案": "Claude", "調査・検証": "Claude", "独立レビュー": "ChatGPT"}
EMPTY = ("", "—", "-", "–", "未指定")


def table(body, heading):
    """見出しの下の最初の表の行（セルの並び）。"""
    parts = re.split(r"(?m)^### ", body)
    hit = [p for p in parts if heading in p.split("\n", 1)[0]]
    if len(hit) != 1:
        raise ValueError(f"「{heading}」の見出しが {len(hit)} 個あります")
    rows = []
    for line in hit[0].splitlines()[1:]:
        if line.startswith("|"):
            rows.append([c.strip() for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]])
        elif rows:
            break
    return rows[2:]


def unique(ids, what):
    if len(ids) != len(set(ids)):
        raise ValueError(f"{what}に、同じ仮説IDが2回あります")


def order(body):
    """オーナー決定欄。[(仮説ID, {役割: 担当})]。未指定は飛ばす。"""
    out = []
    for r in table(body, "研究の優先順位"):
        if len(r) != 5:
            raise ValueError("オーナー決定欄の列の数が違います")
        m = re.match(r"\**(H\d{2})\b", r[1])
        if r[1] in EMPTY:
            continue
        who = {k: DEFAULT[k] if v in EMPTY else v for k, v in zip(DEFAULT, r[2:])}
        if not m or set(who.values()) - {"Claude", "ChatGPT"}:
            raise ValueError(f"オーナー決定欄を読めません：{r}")
        out.append((m[1], who))
    unique([x[0] for x in out], "オーナー決定欄")
    return out


def progress(body):
    rows = table(body, "進捗表")
    unique([r[0] for r in rows], "進捗表")
    if any(len(r) != 5 or r[1] not in STEPS for r in rows):
        raise ValueError("進捗表の列の数か、次工程の名前が違います")
    return {r[0]: r for r in rows}


def choose(body, me=ME):
    """(案件, 理由)。自分の担当の最上位を1つ。待機・完了・判断待ちは飛ばす。"""
    ranks, now, why = order(body), progress(body), []
    if not ranks:
        return None, ["優先順位が、すべて未指定"]
    for i, (h, who) in enumerate(ranks, 1):
        if h not in now:
            raise ValueError(f"{h} が進捗表にありません")
        step = "立案" if now[h][1] == "未着手" else now[h][1]
        if who.get(step) == me:
            return dict(id=h, step=step, who=who, row=now[h]), why
        why.append(f"{i}位 {h}：{step}" + (f"（担当は {who[step]}）" if step in who else ""))
    return None, why


def replace(body, h, cells):
    """進捗表の h の行だけを差しかえた本文。"""
    progress(body)
    start = body.index("### 進捗表")
    end = body.find("\n### ", start)
    part = body[start:end if end > 0 else len(body)]
    line = re.findall(rf"(?m)^\| *{h} *\|.*$", part)
    if len(line) != 1 or len(cells) != 5 or cells[1] not in STEPS:
        raise ValueError("書きかえる行を1つに決められません")
    clean = [re.sub(r"\s+", " ", c).replace("|", "\\|").strip() or "—" for c in cells]
    new = body[:start] + part.replace(line[0], "| " + " | ".join(clean) + " |") + body[start + len(part):]
    if order(new) != order(body) or {k: v for k, v in progress(new).items() if k != h} != {k: v for k, v in progress(body).items() if k != h}:
        raise ValueError("ほかの行が変わってしまうので、やめます")
    return new


def get():
    x = json.loads(subprocess.run(["gh", "api", f"repos/{REPO}/issues/{ISSUE}"], capture_output=True, text=True, check=True).stdout)
    if x["state"] != "open" or x["author_association"] != "OWNER":
        sys.exit("研究ボードが閉じているか、持ち主のものではありません。何もしません。")
    return x["body"].replace("\r\n", "\n")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("next")
    s = sub.add_parser("set")
    s.add_argument("id")
    for k in ("step", "who", "found", "next"):
        s.add_argument(f"--{k}", required=True)
    s.add_argument("--write", action="store_true")
    a = p.parse_args()
    body = get()
    if a.cmd == "next":
        item, why = choose(body)
        print("いまの順位：" + ("、".join(f"{i}位 {h}" for i, (h, _) in enumerate(order(body), 1)) or "未指定"))
        print(json.dumps(item, ensure_ascii=False, indent=1) if item else "なし：" + "、".join(why))
        return
    if a.id not in [h for h, _ in order(body)]:
        sys.exit(f"{a.id} は、いまの優先順位に入っていません。書きません。")
    day = datetime.now(timezone(timedelta(hours=9))).date()
    new = replace(body, a.id, [a.id, a.step, f"{day} {a.who}", a.found, a.next])
    print("前：", " | ".join(progress(body)[a.id]), "\n後：", " | ".join(progress(new)[a.id]))
    if not a.write:
        print("（表示だけ。書くには --write）")
        return
    if get() != body:
        sys.exit("読んだあとに本文が変わりました。書きません。もう一度やり直してください。")
    subprocess.run(["gh", "api", "-X", "PATCH", f"repos/{REPO}/issues/{ISSUE}", "--input", "-"], input=json.dumps({"body": new}), text=True, capture_output=True, check=True)
    print("書けました" if get() == new else "書いたあとの本文が、予定と違います。確かめてください。")


if __name__ == "__main__":
    main()
