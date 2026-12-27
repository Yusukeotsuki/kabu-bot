"""Gitで受け渡す研究タスク。外部通信、モデル呼出し、発注は行わない。"""
import argparse
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROLES = ("leader", "researcher", "engineer", "analyst", "critic")
MAKERS = set(ROLES[1:4])
NEXT = dict(zip(ROLES, ROLES[1:]))
REVIEW = {"pass": "owner_review", "reject": "rejected", "hold": "on_hold",
          "revise": "engineer"}
BRIEFS = {
    "leader": "問いを1つ選び、対象、期限、担当、終了条件を指定する。仮説や結論は作らない。",
    "researcher": "原典と公表日時、仮説、反証、対象、比較、費用、期間、主指標、採否を結果の前に固定する。",
    "engineer": "固定した仕様で収集と計算を実装する。出典・取得時刻・除外件数・再現手順とテストを残す。",
    "analyst": "仕様を変えずに実行。全試行、母数、比較、失敗を記録。不足なら数値を作らず停止する。",
    "critic": "独立に再計算し、先読み、費用、比較対象、選択の偏りを点検。未再現ならpassにしない。",
}


def require(test, message):
    if not test:
        raise ValueError(message)


def clean(value, limit=1000):
    return isinstance(value, str) and 0 < len(value.strip()) <= limit and value.isprintable()


def slug(value):
    return isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", value)


def sha(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{40}", value)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def route(team, profile=None):
    families = team["families"]
    require(all(slug(k) and slug(v) and "human" not in (k, v)
                for k, v in families.items()), "担当IDまたは系統が不正")
    actors = {**families, "human": "human"}
    selected = profile or team["active"]
    require(selected in team["profiles"], "未知の構成")
    roles = {**team["profiles"][selected], **team["overrides"]}
    require(set(roles) == set(ROLES) and all(x in actors for x in roles.values()),
            "役割の過不足または未知の担当")
    return roles, actors


def history(job):
    require(set(job) == {"task", "question", "events"} and slug(job["task"])
            and clean(job["question"]) and isinstance(job["events"], list), "案件を確認")
    role, makers, revisions, reviewed = "leader", set(), 0, set()
    for i, event in enumerate(job["events"]):
        require(role in ROLES and event["role"] == role and event["seq"] == i,
                "履歴の順序が不正")
        actor, family = event["actor"], event["family"]
        require(slug(actor) and slug(family) and (actor == "human") == (family == "human")
                and clean(event["evidence"]), "担当または根拠が不正")
        if role in MAKERS:
            makers.add(family)
        if role == "critic":
            head, result = event["head"], event["result"]
            require(family not in makers, "自己検証は禁止")
            require(sha(head) and head not in reviewed and result in REVIEW, "対象または判定が不正")
            reviewed.add(head)
            role = REVIEW[result]
            if result == "revise":
                revisions += 1
                if revisions > 2:
                    role = "on_hold"
        else:
            require(event["result"] == "done" and event["head"] is None, "作業履歴が不正")
            role = NEXT[role]
    return role, makers, revisions, reviewed


def plan(job, team, profile=None, head=None):
    roles, families = route(team, profile)
    role, makers, revisions, reviewed = history(job)
    output = dict(task=job["task"], state=role, seq=len(job["events"]),
                  revisions_left=max(0, 2-revisions))
    for e in job["events"]:
        # プロファイル変更で過去の担当者の所属を変えてはならない。
        require(families.get(e["actor"]) == e["family"], "過去の担当IDが未登録か系統が変更された")
    if role not in ROLES:
        if head is not None and head != job["events"][-1]["head"]:
            output["state"] = "stale_review"
        return output
    actor = roles[role]
    if role == "critic":
        if families[actor] in makers:
            actor = "human"
            output["reason"] = "作成側と同系統。別系統または独立した人の確認が必要"
        if families[actor] in makers:
            output["state"] = "on_hold"
            return output
        if head is None:
            return dict(output, state="awaiting_head", actor=actor)
        require(sha(head) and head not in reviewed, "未検証のPRの完全なhead SHAが必要")
    else:
        require(head is None, "headは検証時のみ")
    stamp = json.dumps([job, actor, families[actor], head], sort_keys=True).encode()
    return dict(output, actor=actor, family=families[actor], head=head,
                ticket=hashlib.sha256(stamp).hexdigest()[:20], brief=BRIEFS[role])


def step(job, team, actor, ticket, evidence, result="done", profile=None, head=None):
    p = plan(job, team, profile, head)
    require(p.get("ticket") and ticket == p["ticket"] and actor == p["actor"],
            "担当違い、終了済み、または期限切れの引継ぎ")
    event = dict(seq=p["seq"], role=p["state"], actor=actor, family=p["family"],
                 head=head, result=result, evidence=evidence)
    updated = dict(job, events=job["events"]+[event])
    history(updated)
    return updated


def save(path, job):
    # 上書きしない。各手番を新しいファイルとして保管する。
    with path.open("x", encoding="utf-8") as f:
        json.dump(job, f, ensure_ascii=False, indent=2)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team", type=Path, default=HERE / "team.json")
    parser.add_argument("--profile")
    sub = parser.add_subparsers(dest="command", required=True)
    new = sub.add_parser("new")
    new.add_argument("task")
    new.add_argument("question")
    new.add_argument("output", type=Path)
    for name in ("plan", "step"):
        cmd = sub.add_parser(name)
        cmd.add_argument("file", type=Path)
        cmd.add_argument("--head")
        if name == "step":
            cmd.add_argument("output", type=Path)
            for field in ("actor", "ticket", "evidence"):
                cmd.add_argument("--"+field, required=True)
            cmd.add_argument("--result", default="done", choices=["done", *REVIEW])
    args = parser.parse_args()
    try:
        team = load(args.team)
        if args.command == "new":
            job = dict(task=args.task, question=args.question, events=[])
        else:
            job = load(args.file)
        if args.command == "step":
            job = step(job, team, args.actor, args.ticket, args.evidence, args.result,
                       args.profile, args.head)
        status = plan(job, team, args.profile, args.head if args.command == "plan" else None)
        if args.command != "plan":
            save(args.output, job)
        print(json.dumps(status, ensure_ascii=False, indent=2))
    except (KeyError, TypeError, ValueError, OSError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
