"""同じ課題を解いた2担当の比較。設定変更、モデルの起動、採点はしない。"""
import argparse
import hashlib
import json
from math import comb
from pathlib import Path

from .router import HERE, clean, plan, require, route, sha, slug

METRICS = {
    "scope_quality": "leader",
    "note_accuracy": "researcher",
    "hypothesis_quality": "researcher",
    "unseen_result": "researcher",
    "data_integrity": "engineer",
    "reproduction": "analyst",
    "critical_findings": "critic",
}
MIN_CASES = 12


def unique_pairs(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs), "JSONのキーが重複")
    return data


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_pairs)


def stamp(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def validate(protocol, team):
    _, families = route(team)
    require(set(protocol) == {"id", "mode", "metric", "actors", "grader", "rubric", "cases"}
            and slug(protocol["id"]) and protocol["mode"] in ("pilot", "fixed")
            and protocol["metric"] in METRICS and clean(protocol["rubric"]), "試験の定義を確認")
    actors, grader, cases = protocol["actors"], protocol["grader"], protocol["cases"]
    require(isinstance(actors, list) and len(actors) == 2 and len(set(actors)) == 2
            and all(a in team["families"] for a in actors), "比較するAIを2つ指定")
    require(grader in families and families[grader] not in {families[a] for a in actors},
            "採点担当は双方から独立した系統に限定")
    require(isinstance(cases, dict) and 1 <= len(cases) <= 1000
            and all(slug(k) and clean(v) for k, v in cases.items()), "設問を確認")
    return actors, cases


def evaluate(protocol, log, team):
    actors, cases = validate(protocol, team)
    require(set(log) == {"protocol_digest", "protocol_commit", "answers", "grades"}
            and log["protocol_digest"] == stamp(protocol) and sha(log["protocol_commit"]),
            "設問、対象、採点条件の変更または事前登録の欠落")
    answers, grades = log["answers"], log["grades"]
    require(isinstance(answers, dict) and isinstance(grades, dict)
            and answers.keys() <= cases.keys() and grades.keys() <= cases.keys(),
            "未登録の設問")
    stats = {a: dict(submitted=0, passed=0, failed=0, wins=0) for a in actors}
    waiting, blocked, tied = [], [], 0
    for case in cases:
        pair = answers.get(case, {})
        require(isinstance(pair, dict) and pair.keys() <= set(actors), "担当を確認")
        for actor, answer in pair.items():
            require(set(answer) == {"commit", "evidence"} and sha(answer["commit"])
                    and clean(answer["evidence"]), "初回答のコミットと根拠が必要")
            stats[actor]["submitted"] += 1
        if case not in grades:
            waiting.append(case)
            continue
        grade = grades[case]
        require(set(grade) == {"grader", "answers_digest", "evidence", "results"}
                and grade["grader"] == protocol["grader"] and clean(grade["evidence"])
                and grade["answers_digest"] == stamp(pair), "採点担当、根拠、初回答の変更を確認")
        results = grade["results"]
        if results == "blocked":
            blocked.append(case)
            continue
        require(isinstance(results, dict) and set(results) == set(pair) == set(actors)
                and all(v in ("pass", "fail") for v in results.values()), "両者の回答と採点が必要")
        for a, result in results.items():
            stats[a]["passed" if result == "pass" else "failed"] += 1
        if len(set(results.values())) == 1:
            tied += 1
        else:
            stats[next(a for a in actors if results[a] == "pass")]["wins"] += 1

    wins = [stats[a]["wins"] for a in actors]
    n = sum(wins)
    summary = dict(study=protocol["id"], metric=protocol["metric"], role=METRICS[protocol["metric"]],
                   total=len(cases), paired=n+tied, tied=tied, stats=stats, waiting=waiting,
                   blocked=blocked, suggested=None, p_two_sided=None,
                   ready_digests={k: stamp(v) for k, v in answers.items()
                                  if k in waiting and set(v) == set(actors)},
                   incomplete_digests={k: stamp(answers.get(k, {})) for k in waiting
                                       if set(answers.get(k, {})) != set(actors)})
    if protocol["mode"] == "pilot":
        summary["reason"] = "試行のため担当を維持"
    elif waiting or blocked:
        summary["reason"] = "未採点または比較不能の課題あり"
    elif len(cases) < MIN_CASES:
        summary["reason"] = "件数不足"
    else:
        # 不一致ペアだけで両側の正確二項検定。同一研究の7指標に対する保守的な基準。
        p = min(1.0, 2 * sum(comb(n, k) for k in range(min(wins)+1)) / (2**n))
        summary["p_two_sided"] = p
        if p <= 0.05 / len(METRICS):
            summary.update(suggested=actors[wins.index(max(wins))], reason="当該指標の候補。要確認")
        else:
            summary["reason"] = "差を判断する根拠不足"
    return summary


def advise(summary, job, team, profile=None, head=None):
    current = plan(job, team, profile, head)
    candidate = summary["suggested"]
    result = dict(state=current["state"], current=current.get("actor"), proposed=None)
    role = summary["role"]
    if not candidate or current["state"] != role or role in team["overrides"] or current["actor"] == "human":
        return result
    trial = dict(team, overrides={**team["overrides"], role: candidate})
    if plan(job, trial, profile, head).get("actor") == candidate:
        result["proposed"] = candidate
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--team", type=Path, default=HERE / "team.json")
    cli.add_argument("--job", type=Path)
    cli.add_argument("--profile")
    cli.add_argument("--head")
    cli.add_argument("--digest", action="store_true", help="設問の照合値だけを表示")
    args = cli.parse_args()
    try:
        team = read(args.team)
        protocol = read(args.folder / "protocol.json")
        validate(protocol, team)
        if args.digest:
            print(stamp(protocol))
            return
        summary = evaluate(protocol, read(args.folder / "log.json"), team)
        if args.job:
            summary["next"] = advise(summary, read(args.job), team, args.profile, args.head)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    except (KeyError, TypeError, ValueError, OSError, AttributeError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
