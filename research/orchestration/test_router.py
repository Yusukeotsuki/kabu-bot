import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .router import HERE, history, load, plan, route, save, step


class RouterTest(unittest.TestCase):
    def setUp(self):
        self.conf = load(HERE / "team.json")
        self.conf.update(active="claude_build", overrides={})
        self.job = {"task": "demo", "question": "照合", "events": []}

    def next(self, profile=None, head=None, result="done"):
        p = plan(self.job, self.conf, profile, head)
        self.job = step(self.job, self.conf, p["actor"], p["ticket"], "実験記録", result, profile, head)

    def build(self, profile=None):
        for _ in range(4):
            self.next(profile)

    def test_live_team(self):
        route(load(HERE / "team.json"))

    def test_unregistered_history(self):
        self.build()
        self.job["events"][1].update(actor="obsolete", family="other")
        with self.assertRaises(ValueError):
            plan(self.job, self.conf)

    def test_roles(self):
        for profile, reviewer in [("claude_build", "chatgpt"), ("chatgpt_build", "claude"),
                                  ("chatgpt_only", "human"), ("claude_only", "human")]:
            with self.subTest(profile=profile):
                self.job["events"] = []
                self.build(profile)
                self.assertEqual(plan(self.job, self.conf, profile)["actor"], reviewer)

    def test_expired_or_wrong_actor(self):
        p = plan(self.job, self.conf)
        with self.assertRaises(ValueError):
            step(self.job, self.conf, "claude", p["ticket"], "x")
        self.next()
        with self.assertRaises(ValueError):
            step(self.job, self.conf, "chatgpt", p["ticket"], "x")

    def test_mixed_makers(self):
        self.next()
        self.next()
        old = plan(self.job, self.conf)
        self.conf["overrides"]["engineer"] = "codex"
        self.assertNotEqual(old["ticket"], plan(self.job, self.conf)["ticket"])
        self.next()
        self.next()
        self.assertEqual(plan(self.job, self.conf)["actor"], "human")

    def test_alias_cannot_self_review(self):
        self.build("chatgpt_build")
        self.conf["overrides"]["critic"] = "codex"
        self.assertEqual(plan(self.job, self.conf)["actor"], "human")
        self.conf["families"]["chatgpt"] = "other"
        with self.assertRaises(ValueError):
            plan(self.job, self.conf)

    def test_external_profile(self):
        self.conf["families"]["third"] = "independent"
        self.conf["overrides"]["critic"] = "third"
        self.build()
        self.assertEqual(plan(self.job, self.conf)["actor"], "third")

    def test_bad_settings(self):
        for key, value in [("research", "claude"), ("critic", "unknown")]:
            with self.assertRaises(ValueError):
                route(dict(self.conf, overrides={key:value}))

    def test_no_head_no_review(self):
        self.build()
        self.assertNotIn("ticket", plan(self.job, self.conf))
        with self.assertRaises(ValueError):
            plan(self.job, self.conf, head="abcdef")

    def test_head_rotation(self):
        self.build()
        old = plan(self.job, self.conf, head="a"*40)
        with self.assertRaises(ValueError):
            step(self.job, self.conf, "chatgpt", old["ticket"], "e", "pass", head="b"*40)
        self.next(head="a"*40, result="pass")
        self.assertEqual(plan(self.job, self.conf, head="a"*40)["state"], "owner_review")
        self.assertEqual(plan(self.job, self.conf, head="b"*40)["state"], "stale_review")

    def test_retry_limit(self):
        self.build()
        for i, char in enumerate("abc"):
            self.next(head=char*40, result="revise")
            if i < 2:
                self.next()
                self.next()
                with self.assertRaises(ValueError):
                    plan(self.job, self.conf, head=char*40)
        self.assertEqual(plan(self.job, self.conf)["state"], "on_hold")

    def test_missing_evidence(self):
        p = plan(self.job, self.conf)
        with self.assertRaises(ValueError):
            step(self.job, self.conf, p["actor"], p["ticket"], "   ")

    def test_malformed_history(self):
        self.build()
        self.next(head="a"*40, result="pass")
        self.job["events"][-1].update(actor="claude", family="anthropic")
        with self.assertRaises(ValueError):
            history(self.job)

    def test_snapshots(self):
        prev = None
        for seq in range(5):
            job = load(HERE / "pilot" / f"{seq:02d}.json")
            if prev:
                self.assertEqual(job["events"][:-1], prev["events"])
            self.assertEqual(plan(job, self.conf)["seq"], seq)
            prev = job
        self.assertEqual(plan(job, self.conf, "chatgpt_build")["actor"], "claude")

    def test_no_overwrite(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "next.json"
            save(path, self.job)
            with self.assertRaises(FileExistsError):
                save(path, self.job)
            self.assertEqual(json.loads(path.read_text()), self.job)
