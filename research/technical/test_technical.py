"""Synthetic fixtures for offline unit tests only."""
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import numpy as np
from research.technical.technical import query, parser, indicators, history


class TestResearch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.days = pd.bdate_range("2020-01-01", periods=280)
        self.p = pd.DataFrame({"A": 100., "M": 80.}, index=self.days)
        self.p.loc[self.days[240]:, "A"] = 103.
        self.p.to_csv(self.path/"close.csv")
        self.o = self.p.copy()
        self.o.loc[self.days[241], "A"] = 105.
        self.o.loc[self.days[261], "A"] = 110.
        self.o.to_csv(self.path/"open.csv")

    def run_query(self, mode, t, *extras):
        options = parser().parse_args([mode, "A", "--cache", str(self.path),
                  "--asof", str(self.days[t].date()), *extras])
        return json.loads(json.dumps(query(options), allow_nan=False))

    def study(self, t, *extra):
        return self.run_query("study", t, "--start", str(self.days[225].date()),
                              "--signal", "up", "--benchmark", "M", *extra)

    def test_ma_cross_prior_only(self):
        q = self.run_query("snapshot", 240)["observations"][0]
        self.assertTrue(q["cross_up"])
        self.assertAlmostEqual(q["ma"], 100+3/200)
        self.assertEqual(q["prior20_close_high"], 100)
        self.assertIsNone(q["volume_ratio20"])
        self.assertFalse(self.run_query("snapshot", 241)["observations"][0]["cross_up"])
        self.assertTrue(indicators(pd.Series([5.,5.,4.]), 2).cross_down.iloc[-1])

    def test_volume(self):
        v = self.p*0+1
        v.loc[self.days[240],"A"] = 4.
        v.to_csv(self.path/"volume.csv")
        self.assertEqual(self.run_query("snapshot",240)["observations"][0]["volume_ratio20"],4.)

    def test_pending_fees_and_entry(self):
        r = self.study(260)
        self.assertEqual(len(r["pending"]),1)
        self.assertIsNone(r["summary"])
        r = self.study(261)
        self.assertEqual(r["matured"], 1)
        self.assertAlmostEqual(r["summary"]["mean_pct"],100*((110/105)*(9990/10010)**2-1))
        self.assertLess(r["summary"]["benchmark_mean_pct"],0)
        self.assertEqual(self.study(261,"--delay","1")["matured"],0)
        with self.assertRaises(ValueError):
            self.study(261,"--bps","0")

    def test_future_is_ignored(self):
        before = [self.study(263), self.run_query("series",263)]
        for f in ("open","close"):
            altered = self.p.copy() if f=="close" else self.o.copy()
            altered.iloc[264:] = 999999
            altered.to_csv(self.path/(f+".csv"))
        self.assertEqual(before,[self.study(263),self.run_query("series",263)])

    def test_near_means_entry_into_band(self):
        self.p.loc[self.days[242]:, "A"] = 100.
        self.p.loc[self.days[243], "A"] = 103.
        self.p.to_csv(self.path/"close.csv")
        q = self.run_query("study",270,"--start",str(self.days[225].date()),"--signal","near")
        self.assertEqual(q["matured"],1)
        self.assertEqual(q["events"][0]["day"],str(self.days[242].date()))
        self.assertEqual(q["overlaps_skipped"],1)

    def test_us_never_uses_same_day(self):
        file = self.path/"us.csv"
        us = self.p[["A"]].copy()
        us.iloc[240] = 999.
        us.to_csv(file)
        res = self.run_query("snapshot",240,"--nasdaq",str(file))
        self.assertEqual(res["nasdaq"]["to_day"],str(self.days[239].date()))
        self.assertEqual(res["nasdaq"]["pct"],0.)
        us.drop(self.days[239]).to_csv(file)
        self.assertIsNone(self.run_query("snapshot",240,"--nasdaq",str(file))["nasdaq"]["pct"])

    def test_missing_or_suspect_prices(self):
        with self.assertRaises(ValueError):
            self.run_query("snapshot",20)
        broken = self.p.copy()
        broken.iloc[236,0] *= 10
        broken.to_csv(self.path/"close.csv")
        with self.assertRaises(ValueError):
            self.run_query("snapshot",240)
        self.p.drop(self.days[240]).to_csv(self.path/"close.csv")
        with self.assertRaises(ValueError):
            self.run_query("snapshot",240)
        self.p.iloc[230,0] = np.nan
        self.p.to_csv(self.path/"close.csv")
        with self.assertRaises(ValueError):
            self.run_query("snapshot",240)

    def test_band_boundary_and_overlap(self):
        frame = pd.DataFrame({"gap_pct": [3., 2.000000000000002, 3., -2., 3., 2., 3.],
                              "cross_up": False, "cross_down": False}, index=self.days[:7])
        res = history(frame, self.o.A, None, "near", 2, 2, 0, 10, self.days[0])
        self.assertEqual(res["matured"], 2)
        self.assertEqual(res["events"][0]["exit"], res["events"][1]["entry"])
        self.assertEqual(res["pending"], [str(self.days[5].date())])

    def test_benchmark_only_in_required_window(self):
        self.p.loc[self.days[70], "M"] = np.nan
        self.p.to_csv(self.path/"close.csv")
        row = self.run_query("snapshot", 240, "--benchmark", "M")["observations"][0]
        self.assertAlmostEqual(row["vs_benchmark20_pt"], 3.)
        self.p.loc[self.days[220], "M"] = np.nan
        self.p.to_csv(self.path/"close.csv")
        with self.assertRaises(ValueError):
            self.run_query("snapshot", 240, "--benchmark", "M")

    def test_bad_dates_and_40_percent_jump(self):
        broken = self.p.copy()
        broken.index = [pd.NaT, *self.days[1:]]
        broken.to_csv(self.path/"close.csv")
        with self.assertRaises(ValueError):
            self.run_query("snapshot", 240)
        self.p.loc[self.days[100], "A"] = 140.
        self.p.to_csv(self.path/"close.csv")
        with self.assertRaises(ValueError):
            self.run_query("snapshot", 240)
