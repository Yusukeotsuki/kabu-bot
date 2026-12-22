import unittest
from contextlib import redirect_stdout
from io import StringIO
from research.earnings import half_watch as w


class HalfWatchTest(unittest.TestCase):
    def test_forecasts(self):
        for code, (prev, now) in w.inputs().items():
            self.assertNotIn("op_actual", now)
            self.assertNotIn("sales_actual", now)
            self.assertEqual(w.forecasts()[code]["company"], now["op_plan"])

    def test_bridge(self):
        data = w.inputs()
        base = w.forecasts()
        prev, curr = data["7267"]
        _, _, ev = w.ev_scenario(prev, curr)
        self.assertEqual(round(ev), 1426063)
        self.assertEqual(round(base["7267"]["seasonal"]), -138449)
        sub = w.subaru_scenarios(*data["7270"])
        self.assertGreater(sub["loss_only"], base["7270"]["company"])
        self.assertLess(sub["loss_and_reversal"], base["7270"]["company"])
        self.assertEqual(w.forecasts(), base)

    def test_score(self):
        with self.assertRaises(ValueError):
            w.score({})
        # テスト専用。全件が会社予想と同額なら会社の誤差は0。
        out = StringIO()
        with redirect_stdout(out):
            w.score({k: p["company"] for k, p in w.forecasts().items()})
        self.assertIn("company median_error_bp 0.0", out.getvalue())
