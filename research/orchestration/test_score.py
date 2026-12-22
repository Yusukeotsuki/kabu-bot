"""採点処理専用の合成データ。実際のAIの能力や投資成績を示さない。"""
import unittest

from .router import HERE
from .score import advise, evaluate, read, stamp, unique_pairs


class ScoreTest(unittest.TestCase):
    def setUp(self):
        self.team = read(HERE / "team.json")
        self.team.update(active="claude_build", overrides={})
        self.p = dict(id="demo", mode="fixed", metric="note_accuracy",
                      actors=["chatgpt", "claude"], grader="human", rubric="合成テスト",
                      cases={"x"+str(i): "設問"+str(i) for i in range(12)})
        self.log = dict(protocol_commit="a"*40, protocol_digest=stamp(self.p),
                        answers={}, grades={})
        for case in self.p["cases"]:
            pair = {a: dict(commit="b"*40, evidence=a+case) for a in self.p["actors"]}
            self.log["answers"][case] = pair
            self.log["grades"][case] = dict(
                grader="human", answers_digest=stamp(pair), evidence="確認した根拠",
                results=dict(chatgpt="pass", claude="fail"))

    def report(self):
        return evaluate(self.p, self.log, self.team)

    def test_paired_difference(self):
        result = self.report()
        self.assertEqual(result["p_two_sided"], 2/4096)
        self.assertEqual(result["suggested"], "chatgpt")
        self.assertEqual(result["stats"]["chatgpt"]["wins"], 12)
        job = read(HERE / "pilot/01.json")
        self.assertEqual(advise(result, job, self.team)["proposed"], "chatgpt")
        self.assertEqual(self.team["overrides"], {})
        self.team["overrides"]["researcher"] = "claude"
        self.assertIsNone(advise(result, job, self.team)["proposed"])

    def test_ties_and_small_difference(self):
        for g in self.log["grades"].values():
            g["results"]["claude"] = "pass"
        self.assertEqual(self.report()["tied"], 12)
        self.assertIsNone(self.report()["suggested"])
        for i in range(7):
            self.log["grades"]["x"+str(i)]["results"]["claude"] = "fail"
        self.assertEqual(self.report()["p_two_sided"], 2/128)
        self.assertIsNone(self.report()["suggested"])

    def test_do_not_discard_blocked(self):
        self.log["grades"]["x0"]["results"] = "blocked"
        self.assertIsNone(self.report()["suggested"])
        del self.log["grades"]["x0"]
        self.assertIn("x0", self.report()["ready_digests"])
        self.assertIsNone(self.report()["suggested"])

    def test_no_submission_blocked(self):
        del self.log["answers"]["x1"]
        grade = self.log["grades"].pop("x1")
        digest = self.report()["incomplete_digests"]["x1"]
        self.log["grades"]["x1"] = dict(grade, results="blocked", answers_digest=digest)
        self.assertEqual(self.report()["blocked"], ["x1"])
        self.assertIsNone(self.report()["suggested"])

    def test_short_series(self):
        for table in (self.p["cases"], self.log["answers"], self.log["grades"]):
            del table["x0"]
        self.log["protocol_digest"] = stamp(self.p)
        self.assertIsNone(self.report()["suggested"])

    def test_pilot_never_selects(self):
        self.p["mode"] = "pilot"
        self.log["protocol_digest"] = stamp(self.p)
        self.assertIsNone(self.report()["suggested"])

    def test_real_protocol_and_log(self):
        folder = HERE / "evaluations/notes-001"
        self.assertIsNone(evaluate(read(folder / "protocol.json"),
                                   read(folder / "log.json"), self.team)["suggested"])

    def test_independence(self):
        for grader in ("codex", "claude", "unknown"):
            self.p["grader"] = grader
            self.log["protocol_digest"] = stamp(self.p)
            for row in self.log["grades"].values():
                row["grader"] = grader
            with self.assertRaises(ValueError):
                self.report()

    def test_forged_grade(self):
        self.log["grades"]["x0"]["grader"] = "chatgpt"
        with self.assertRaises(ValueError):
            self.report()

    def test_changed_answer(self):
        self.log["answers"]["x1"]["claude"]["commit"] = "e"*40
        with self.assertRaises(ValueError):
            self.report()

    def test_changed_rubric(self):
        self.p["rubric"] = "新条件"
        with self.assertRaises(ValueError):
            self.report()

    def test_missing_answer(self):
        del self.log["answers"]["x0"]["chatgpt"]
        with self.assertRaises(ValueError):
            self.report()

    def test_unknown_case_and_duplicates(self):
        self.log["answers"]["extra"] = {}
        with self.assertRaises(ValueError):
            self.report()
        with self.assertRaises(ValueError):
            unique_pairs([("a", 1), ("a", 2)])

    def test_no_self_review_even_for_winner(self):
        self.p["metric"] = "critical_findings"
        self.log["protocol_digest"] = stamp(self.p)
        result = self.report()
        job = read(HERE / "pilot/04.json")
        for profile in ("chatgpt_build", "claude_build", "chatgpt_only"):
            pick = advise(result, job, self.team, profile, "d"*40)
            self.assertIsNone(pick["proposed"])
        self.assertIsNone(advise(result, read(HERE / "pilot/01.json"), self.team)["proposed"])
