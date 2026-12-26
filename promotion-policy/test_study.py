import unittest
import numpy as np
import pandas as pd
from study import allocate, pseudo, effect, ROOT, X


class StudyTests(unittest.TestCase):
    def test_cap_and_floor(self):
        p = np.array([.05,.01,.02,.04])
        np.testing.assert_array_equal(allocate(p,.5), [1,0,0,1])
        np.testing.assert_array_equal(allocate(p,.75,.04), [1,0,0,0])
        self.assertFalse(allocate(p,0).any())

    def test_no_label_leakage(self):
        self.assertEqual(set(X), {"V1","V2","V3","V4","V5","V6","V7"})

    def test_unequal_arms(self):
        d = pd.DataFrame(dict(t=[1,1,1,0,0], purchase=[1,1,0,1,0]))
        self.assertAlmostEqual(effect(d)["lift_pp"],100/6)

    def test_balanced_randomization(self):
        t = np.array([1,1,0,0])
        y = np.array([1,1,1,0])
        self.assertAlmostEqual(pseudo(t,y,.2,.4).mean(),.5)

    def test_holdout(self):
        r = pd.read_csv(ROOT/"results/policies.csv").set_index("policy")
        self.assertEqual(r.loc["Response","contacts"],10412)
        self.assertEqual(r.loc["Uplift","contacts"],10412)
        self.assertEqual(r.loc["No send","net_per_1000"],0)
        self.assertLess(r.loc["All","high"],0)
        curve = pd.read_csv(ROOT/"results/curve.csv")
        for value in curve.loc[curve.cap==1,"net_per_1000"]:
            self.assertAlmostEqual(value,r.loc["All","net_per_1000"])

    def test_paired(self):
        r = pd.read_csv(ROOT/"results/policies.csv").set_index("policy")
        pair = pd.read_csv(ROOT/"results/paired.csv").iloc[0]
        self.assertAlmostEqual(pair.net_per_1000,
            r.loc["Uplift","net_per_1000"]-r.loc["Response","net_per_1000"], places=5)
