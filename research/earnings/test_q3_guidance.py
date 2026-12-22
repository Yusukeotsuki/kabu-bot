"""研究006の入力・先読み・同値除外テスト。"""
import unittest
from research.earnings.q3_guidance import evaluate, predict, read, summarize


class TestGuidance(unittest.TestCase):
    def test_no_future(self):
        for data in read().values():
            for year in range(2020, 2027):
                # 当期の通期実績を変更し、次期以降を丸ごと除く。
                masked = {y: v for y, v in data.items() if y < year}
                masked[year] = (*data[year][:2], None)
                self.assertEqual(predict(data, year), predict(masked, year))

    def test_synthetic(self):
        years = {1: (50, 100, 80), 2: (50, 100, 101), 3: (60, 100, 120),
                 4: (70, 200, None)}
        self.assertEqual(predict(years, 4), dict(company=200, bias3=202, naive=140, prior=120))

    def test_ties(self):
        rows = [("a", i, dict(company=100, bias3=b), a)
                for i, (b, a) in enumerate([(110, 100), (100, 99), (95, 90)])]
        s = summarize(rows)["bias3"]
        self.assertEqual((s["n"], s["hits"], s["wins"], s["ties"]), (1, 1, 1, 1))

    def test_scope(self):
        rows = evaluate(read())
        self.assertEqual(len(rows), 14)
        self.assertEqual({y for _, y, _, _ in rows}, set(range(2020, 2027)))
