"""トレンドラインの部品のテスト。合成データだけを使う（実際の株価ではない）。"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from research.technical import trend

try:
    import matplotlib  # noqa: F401
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


def zigzag(n=200, slope=0.002, amp=0.04, period=20, start=100.0):
    """右上がりの線の上を、三角の波で上下する値動き（安値は必ず同じ線の上に並ぶ）。"""
    t = np.arange(n)
    phase = (t % period) / period
    tri = np.where(phase < 0.5, phase * 2, 2 - phase * 2)          # 0→1→0
    return start * np.exp(slope * t + amp * tri)


class TestPivots(unittest.TestCase):
    def test_finds_extremes_and_skips_edges(self):
        v = np.array([5, 4, 3, 2, 3, 4, 5, 6, 7, 6, 5, 4, 3], dtype=float)
        lows, highs = trend.pivots(v, 2)
        self.assertEqual(list(lows), [3])
        self.assertEqual(list(highs), [8])

    def test_last_k_days_are_never_pivots(self):
        v = np.r_[np.linspace(10, 20, 30), 1.0]                    # 最後の日がいちばん安い
        lows, _ = trend.pivots(v, 3)
        self.assertNotIn(len(v) - 1, list(lows))

    def test_too_short(self):
        lows, highs = trend.pivots(np.array([1.0, 2.0]), 3)
        self.assertEqual((len(lows), len(highs)), (0, 0))


class TestLines(unittest.TestCase):
    def setUp(self):
        self.days = pd.bdate_range("2021-01-04", periods=200)
        self.p = pd.Series(zigzag(), index=self.days)

    def test_support_follows_the_lows(self):
        r = trend.analyze(self.p.iloc[-127:], k=5, window=120, tol=1.5)
        s = r["support"]
        self.assertEqual(s["status"], "intact")
        self.assertGreaterEqual(s["touches"], 4)
        expected = 100 * np.expm1(20 * 0.002)                      # 安値を結んだ線の傾き（20営業日あたり）
        self.assertAlmostEqual(s["slope_pct_per_20d"], expected, places=6)
        self.assertEqual(r["direction"], "上昇")
        self.assertFalse(r["support_break_today"])
        self.assertGreater(r["regression"]["slope_pct_per_20d"], 0)

    def test_no_falling_resistance_in_a_rising_market(self):
        """高値が切り上がっているときは、下降の抵抗線は引かない（右上がりの抵抗線は引かない決まり）。"""
        r = trend.analyze(self.p.iloc[-127:], k=5, window=120, tol=1.5)
        self.assertEqual(r["resistance"]["status"], "none")

    def test_resistance_follows_falling_highs(self):
        down = pd.Series(zigzag(slope=-0.002), index=self.days)
        r = trend.analyze(down.iloc[-127:], k=5, window=120, tol=1.5)
        self.assertEqual(r["resistance"]["status"], "intact")
        self.assertAlmostEqual(r["resistance"]["slope_pct_per_20d"], 100 * np.expm1(20 * -0.002), places=6)
        self.assertEqual(r["support"]["status"], "none")
        self.assertEqual(r["direction"], "下降")

    def test_breakout_above_falling_resistance(self):
        down = pd.Series(zigzag(slope=-0.002), index=self.days)
        down.iloc[-1] = down.iloc[-1] * 1.12
        r = trend.analyze(down.iloc[-127:], k=5, window=120, tol=1.5)
        self.assertTrue(r["resistance_break_today"])
        self.assertFalse(r["support_break_today"])

    def test_break_is_flagged_on_the_day_and_only_once(self):
        p = self.p.copy()
        p.iloc[-1] = p.iloc[-1] * 0.90                             # 最後の日に10%下げる
        r = trend.analyze(p.iloc[-127:], k=5, window=120, tol=1.5)
        self.assertTrue(r["support_break_today"])
        self.assertEqual(r["support"]["status"], "broken")
        self.assertEqual(r["support"]["broken_on"], self.days[-1].date().isoformat())
        self.assertEqual(r["support"]["days_since_break"], 0)
        p2 = pd.concat([p, pd.Series([p.iloc[-1] * 0.99], index=[self.days[-1] + pd.offsets.BDay(1)])])
        r2 = trend.analyze(p2.iloc[-127:], k=5, window=120, tol=1.5)
        self.assertFalse(r2["support_break_today"])                # 割り込んだ次の日は、もう「きょう割り込んだ」ではない
        self.assertEqual(r2["support"]["days_since_break"], 1)

    def test_future_prices_do_not_change_the_answer(self):
        """基準日より後の値を変えても、基準日の答えは同じ（先の値を見ていない）。"""
        cut = 170
        base = trend.analyze(self.p.iloc[cut - 126:cut + 1], k=5, window=120, tol=1.5)
        changed = self.p.copy()
        changed.iloc[cut + 1:] = changed.iloc[cut + 1:] * 3.0
        again = trend.analyze(changed.iloc[cut - 126:cut + 1], k=5, window=120, tol=1.5)
        self.assertEqual(json.dumps(base, sort_keys=True), json.dumps(again, sort_keys=True))

    def test_pivot_near_asof_is_not_used(self):
        """基準日の直前にできた安値は、後ろの k 日がたつまで線に使わない。"""
        p = self.p.copy()
        p.iloc[-3] = p.iloc[-3] * 0.97                             # 3日前に新しい安値（k=5 では、まだ確定しない）
        r = trend.analyze(p.iloc[-127:], k=5, window=120, tol=1.5)
        days = [x["day"] for x in r["swing_lows"]]
        self.assertNotIn(self.days[-3].date().isoformat(), days)

    def test_flat_series_has_no_direction_error(self):
        flat = pd.Series(100.0, index=self.days)
        r = trend.analyze(flat.iloc[-127:], k=5, window=120, tol=1.5)
        self.assertIn(r["direction"], ("もみ合い", "判定できない", "下降", "上昇"))
        self.assertIsNone(r["regression"]["r2"])

    def test_not_enough_days(self):
        with self.assertRaises(ValueError):
            trend.analyze(self.p.iloc[-50:], k=5, window=120, tol=1.5)


class TestHistoryFlags(unittest.TestCase):
    def test_same_answer_as_calling_analyze_every_day(self):
        """検証用の速い計算が、analyze を毎日呼んだ答えと一致する（合成の値動きで確かめる）。"""
        rng = np.random.default_rng(7)
        days = pd.bdate_range("2019-01-01", periods=330)
        p = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.015, len(days)))), index=days)
        for k, window, tol in ((3, 60, 1.0), (5, 120, 1.5)):
            flags = trend.history_flags(p, k, window, tol)
            need = window + k + 2
            hits = 0
            for i in range(need - 1, len(p)):
                r = trend.analyze(p.iloc[i - need + 1:i + 1], k=k, window=window, tol=tol)
                self.assertEqual(bool(flags["support_break"].iloc[i]), r["support_break_today"], (k, i))
                self.assertEqual(bool(flags["resistance_break"].iloc[i]), r["resistance_break_today"], (k, i))
                self.assertEqual(bool(flags["has_support"].iloc[i]), r["support"]["status"] == "intact", (k, i))
                near = r["support"]["status"] == "intact" and 0 <= r["support"]["gap_pct"] <= 3.0 + 1e-9
                self.assertEqual(bool(flags["near_support"].iloc[i]), near, (k, i))
                hits += r["support_break_today"] + r["resistance_break_today"]
            self.assertGreater(hits, 3)                              # 印が実際に出ている（空の一致ではない）
            self.assertFalse(flags.iloc[:need - 1].to_numpy().any())  # 日数が足りない間は、印を出さない


class TestQueryAndChart(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.days = pd.bdate_range("2020-01-06", periods=400)
        pd.DataFrame({"A": zigzag(400)}, index=self.days).to_csv(self.path / "close.csv")

    def test_query_returns_three_scales(self):
        q = trend.query("A", self.days[-1].date(), self.path)
        json.dumps(q, allow_nan=False)
        self.assertEqual(set(q["scales"]), {"短期", "中期", "長期"})
        self.assertTrue(q["research_only"])

    def test_asof_must_be_a_trading_day_in_cache(self):
        with self.assertRaises(ValueError):
            trend.query("A", (self.days[-1] + pd.Timedelta(days=30)).date(), self.path)

    def test_stops_on_suspicious_price(self):
        bad = pd.DataFrame({"A": zigzag(400)}, index=self.days)
        bad.iloc[-30, 0] *= 0.1                                    # 単位の崩れ（Codex の道具と同じ点検で止まる）
        bad.to_csv(self.path / "close.csv")
        with self.assertRaises(ValueError):
            trend.query("A", self.days[-1].date(), self.path)

    @unittest.skipUnless(HAS_MPL, "matplotlib がない環境では飛ばす（分析の実験室には入っている）")
    def test_chart_writes_png(self):
        out = trend.chart("A", self.days[-1].date(), self.path, self.path / "charts" / "A.png")
        self.assertTrue(out.exists())
        self.assertEqual(out.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_cli_rejects_partial_custom_scale(self):
        self.assertEqual(trend.main(["lines", "A", "--asof", str(self.days[-1].date()), "--cache", str(self.path), "--k", "5"]), 2)


if __name__ == "__main__":
    unittest.main()
