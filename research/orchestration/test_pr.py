import base64
import json
import unittest

from .pr import REPO, inspect
from .router import load, HERE


class PRTest(unittest.TestCase):
    def setUp(self):
        self.team = load(HERE / "team.json")
        self.team["overrides"] = {}
        self.meta = dict(base=dict(repo=dict(full_name=REPO), ref="main"),
                         head=dict(repo=dict(full_name=REPO), sha="e"*40),
                         user=dict(login="Yusukeotsuki"), draft=False, state="open",
                         title="[kabu-lab] disclosure-001 検証")
        self.job = load(HERE / "pilot/04.json")

    def read(self, path):
        if path == "pulls/12":
            return self.meta
        self.assertEqual(path, "contents/research/jobs/disclosure-001/review.json?ref="+"e"*40)
        raw = json.dumps(self.job).encode()
        return dict(type="file", encoding="base64", size=len(raw), content=base64.b64encode(raw).decode())

    def test_same_input_as_app(self):
        self.team["active"] = "chatgpt_build"
        self.assertEqual(inspect(12, self.team, self.read)["actor"], "claude")

    def test_skip(self):
        for k, value in [("draft", True), ("state", "closed"), ("title", "[kabu-lab] ../x"),
                         ("user", {"login":"stranger"})]:
            with self.assertRaises(ValueError):
                inspect(12, self.team, lambda _: dict(self.meta, **{k:value}))
        self.meta["head"]["repo"]["full_name"] = "other/fork"
        with self.assertRaises(ValueError):
            inspect(12, self.team, self.read)

    def test_mismatch(self):
        self.job["task"] = "other"
        with self.assertRaises(ValueError):
            inspect(12, self.team, self.read)
