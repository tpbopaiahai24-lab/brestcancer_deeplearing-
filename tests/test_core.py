import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wdbc.data import load_wdbc, load_original
from wdbc.evaluate import fold_metrics, corrected_ttest, corrected_ci, holm_adjust, spearman_rho
from wdbc import studies


class TestData(unittest.TestCase):
    def test_wdbc_shape_and_labels(self):
        ds = load_wdbc()
        self.assertEqual(ds.X.shape, (569, 30))
        self.assertEqual(int(ds.y.sum()), 212)            # malignant = 1

    def test_original_shape_groups_missing(self):
        ds = load_original()
        self.assertEqual(ds.X.shape, (699, 9))
        self.assertEqual(int(ds.y.sum()), 241)
        self.assertEqual(len(np.unique(ds.groups)), 645)
        self.assertEqual(int(np.isnan(ds.X).sum()), 16)

    def test_splits_are_partitions_and_grouped(self):
        for ds in (load_wdbc(), load_original()):
            splits = ds.outer_splits(n_repeats=2)
            self.assertEqual(len(splits), 10)
            for r in range(2):                              # each repeat covers every sample exactly once
                te = np.concatenate([splits[r * 5 + k][1] for k in range(5)])
                self.assertEqual(sorted(te.tolist()), list(range(ds.n_samples)))
            if ds.grouped:
                for tr, te in splits:
                    self.assertFalse(set(ds.groups[tr]) & set(ds.groups[te]))

    def test_splits_deterministic(self):
        ds = load_original()
        a, b = ds.outer_splits(1), ds.outer_splits(1)
        for (t1, e1), (t2, e2) in zip(a, b):
            self.assertTrue(np.array_equal(e1, e2))


class TestStats(unittest.TestCase):
    def test_fold_metrics_hand_computed(self):
        y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
        p = np.array([.9, .8, .2, .1, .6, .3, .2, .1])      # TP=2 FN=1 FP=1 TN=4
        m = fold_metrics(y, p)
        self.assertAlmostEqual(m["acc"], 6 / 8); self.assertAlmostEqual(m["sens"], 2 / 3)
        self.assertAlmostEqual(m["spec"], 4 / 5); self.assertAlmostEqual(m["f1"], 4 / 6)

    def test_corrected_ttest_matches_formula(self):
        a = np.array([.97, .96, .98, .95, .97]); b = np.array([.96, .96, .97, .95, .95])
        dm, t, p = corrected_ttest(a, b, 0.25)
        d = a - b
        self.assertAlmostEqual(t, d.mean() / np.sqrt((1 / 5 + .25) * d.var(ddof=1)), places=10)
        self.assertGreater(p, 0.0); self.assertLess(p, 1.0)

    def test_corrected_test_is_more_conservative_than_naive(self):
        rng = np.random.default_rng(0); d = rng.normal(0.01, 0.01, 15)
        _, t_c, _ = corrected_ttest(d, np.zeros(15), 0.25)
        t_naive = d.mean() / (d.std(ddof=1) / np.sqrt(15))
        self.assertLess(abs(t_c), abs(t_naive))

    def test_identical_inputs(self):
        self.assertEqual(corrected_ttest([1, 2, 3], [1, 2, 3])[2], 1.0)

    def test_holm(self):
        adj = holm_adjust([0.01, 0.04, 0.03])
        self.assertTrue(np.allclose(adj, [0.03, 0.06, 0.06]))

    def test_ci_contains_mean(self):
        lo, hi = corrected_ci([.9, .92, .95, .93, .94]); self.assertTrue(lo < .928 < hi)

    def test_spearman(self):
        r = {"a": 1, "b": 2, "c": 3}
        self.assertAlmostEqual(spearman_rho(r, r), 1.0)


class TestStudies(unittest.TestCase):
    def test_learning_curve_resume_equals_single_run(self):
        ds = load_original()
        full = studies.learning_curves(ds, repeats=2)
        part = studies.learning_curves(ds, repeats=2, time_budget=-1)       # stops immediately
        self.assertEqual(part["done"], 0)
        part = studies.learning_curves(ds, repeats=1)
        part = studies.learning_curves(ds, repeats=2, state=part)
        self.assertEqual(part["done"], 2)
        self.assertEqual(part["acc"]["LR"]["full"], full["acc"]["LR"]["full"])


if __name__ == "__main__":
    unittest.main()
