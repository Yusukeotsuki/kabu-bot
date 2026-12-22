import unittest

from research.earnings.q4_auto import CODES, YEARS, evaluate, forecast, read, stats, verdict


class MarginTest(unittest.TestCase):
    def test_no_lookahead(self):
        data = read()
        for c in CODES:
            for y in YEARS:
                prev, now = data[c, y-1], data[c, y]
                limited = {k: now[k] for k in ("sales9", "op9", "sales_plan", "op_plan", "standard")}
                self.assertEqual(forecast(prev, now), forecast(prev, limited))

    def test_signed_margin(self):
        prev = dict(standard="JGAAP", sales9=300, op9=30, sales_actual=400, op_actual=20)
        now = dict(standard="JGAAP", sales9=300, op9=15, sales_plan=400, op_plan=10)
        p = forecast(prev, now)
        self.assertAlmostEqual(float(p["rate"]), -.15)
        self.assertEqual(p["seasonal"], 0)
        self.assertIsNone(forecast(prev, dict(now, sales_plan=300)))
        self.assertIsNone(forecast(prev, dict(now, standard="IFRS")))

    def test_one_class(self):
        result = [dict(company=10, actual=10, seasonal=10, size=100)]
        self.assertIsNone(stats(result, "seasonal")["ba"])
        self.assertEqual(verdict(result), "insufficient")

    def test_scope(self):
        rows, excluded = evaluate(read())
        self.assertEqual(excluded, [("7269", 2025)])
        self.assertEqual(len(rows), 19)
        self.assertEqual(sum(r["actual"] < 0 for r in rows), 1)
