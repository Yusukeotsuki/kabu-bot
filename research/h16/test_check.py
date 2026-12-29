import unittest
from copy import deepcopy

from research.h16.check import signal, hold


class Check(unittest.TestCase):
    def setUp(self):
        self.s = {"e": {str(y): 10 for y in range(2015,2021)},
                  "p": {str(y): [100,100] for y in range(2015,2023)}}
        self.s["p"]["2020"][1] = 140

    def test_future(self):
        prev = signal(self.s,2020)
        self.assertTrue(prev["AB"])
        self.s["p"].pop("2022")
        self.s["e"]["2021"] = 500
        self.assertEqual(signal(self.s,2020),prev)
        self.assertIsNone(hold(self.s,2020,1))

    def test_split(self):
        s = deepcopy(self.s)
        s["e"] = {y:v/3 for y,v in s["e"].items()}
        for pair in s["p"].values():
            pair[:] = [x/3 for x in pair]
        self.assertEqual(signal(s,2020)["AB"],signal(self.s,2020)["AB"])
        self.assertEqual(hold(s,2020,1),0)

    def test_loss(self):
        self.s["e"]["2017"] = -10
        self.assertIsNone(signal(self.s,2020))

    def test_filters(self):
        self.s["p"]["2019"][1] = 180
        self.s["e"]["2018"] = 8
        self.assertTrue(signal(self.s,2020)["D"])
        self.assertTrue(signal(self.s,2020)["E"])

    def test_next_open(self):
        self.s["p"]["2022"][0] = 115
        self.assertAlmostEqual(hold(self.s,2020,1),15)
