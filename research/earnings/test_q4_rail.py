import unittest
from research.earnings import q4_rail, q4_auto
from research.earnings.q4_sensitivity import sensitivity


class ReplicationTest(unittest.TestCase):
    def test_exclusions(self):
        rows, excluded = q4_rail.evaluate(q4_rail.read())
        self.assertEqual(excluded, [("9021", 2022)])
        self.assertEqual(len(rows), 14)
        self.assertEqual(q4_auto.verdict(rows), "insufficient")
        self.assertIn(("9021", 2023), [(x["code"], x["year"]) for x in rows])

    def test_reconciliation(self):
        for module in (q4_rail, q4_auto):
            data = module.read()
            for row in module.evaluate(data)[0]:
                effects = q4_rail.bridge(row, data[row["code"], row["year"]])
                self.assertEqual(sum(effects), row["actual"]-row["company"])

    def test_threshold_without_result(self):
        data = q4_auto.read()
        for row in q4_auto.evaluate(data)[0]:
            code, year = row["code"], row["year"]
            prev = data[code, year-1]
            known = dict(data[code, year], sales_actual=None, op_actual=None)
            zero = sensitivity(prev, known, 0)
            self.assertEqual(zero["original"], zero["adjusted"])
            rebalanced = sensitivity(prev, known, zero["break_even"])
            self.assertEqual(rebalanced["adjusted"], row["company"])
