"""Synthetic cases for the signal, evaluation cutoff and historical denominator."""
import unittest

import numpy as np
import pandas as pd

from research.verification.breadth_audit import audit


class TestAudit(unittest.TestCase):
    def setUp(self):
        self.d = pd.bdate_range("2010-01-01", periods=80)
        self.c = pd.DataFrame(100., index=self.d, columns=range(122))
        self.o = self.c.copy()
        self.c.iloc[25, :37] = 95.
        self.c.iloc[30, :37] = 95.
        self.c.iloc[45, :37] = 95.
        self.o.iloc[46, :37] = 110.

    def test_alignment_cost_and_spacing(self):
        r = audit(self.o, self.c, self.d[25], self.d[45])
        self.assertEqual(r['matured'], 2)
        x, y = r['events']
        self.assertEqual(x['entry'], str(self.d[26].date()))
        self.assertEqual(x['exit'], y['entry'])
        self.assertAlmostEqual(x['low'], 100 * (1.1 * (9990 / 10010)**2 - 1))
        self.assertEqual(r['base_days'], 21)

    def test_censor_and_future(self):
        r = audit(self.o.iloc[:46], self.c.iloc[:46], self.d[25], self.d[25])
        self.assertEqual(r['pending'], [str(self.d[25].date())])
        self.assertIsNone(r['equal_pct'])
        r = audit(self.o, self.c, self.d[25], self.d[25])
        self.c.iloc[26:] = 99.
        self.o.iloc[47:] = 70.
        self.assertEqual(r, audit(self.o, self.c, self.d[25], self.d[25]))
        self.assertEqual(audit(self.o.iloc[:47], self.c.iloc[:47], self.d[25],
                               self.d[25], delay=1)['matured'], 0)

    def test_valid_names_and_unobserved_return(self):
        self.c.iloc[:25, -1] = np.nan
        normal = audit(self.o, self.c, self.d[25], self.d[25])
        strict = audit(self.o, self.c, self.d[25], self.d[25], strict=True)
        self.assertEqual(normal['events'][0]['equal_count'], 122)
        self.assertEqual(strict['events'][0]['equal_count'], 121)
        self.o.iloc[46, 0] = np.nan
        strict = audit(self.o, self.c, self.d[25], self.d[25], strict=True)
        self.assertEqual(strict['missing'], [str(self.d[25].date())])
        self.assertFalse(strict['pending'])

    def test_fraction_and_missing_history(self):
        self.c.iloc[:, 90:] = np.nan
        self.c.iloc[25, 27:90] = 100.
        self.assertEqual(audit(self.o, self.c, self.d[25], self.d[25])['matured'], 0)
        self.c.iloc[25, 27] = 95.
        self.assertEqual(audit(self.o, self.c, self.d[25], self.d[25])['matured'], 1)
        with self.assertRaises(ValueError):
            audit(self.o, self.c, self.d[24], self.d[25])
