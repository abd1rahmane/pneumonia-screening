import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.metrics import binary_metrics, bootstrap_ci, select_threshold_for_sensitivity  # noqa: E402


class TestMetrics(unittest.TestCase):
    def test_confusion_counts(self):
        y = [1, 1, 0, 0]
        s = [0.9, 0.4, 0.3, 0.8]
        m = binary_metrics(y, s, 0.5)
        self.assertEqual((m["tp"], m["fn"], m["tn"], m["fp"]), (1, 1, 1, 1))
        self.assertAlmostEqual(m["sensitivity_pneumonia"], 0.5)
        self.assertAlmostEqual(m["specificity_normal"], 0.5)

    def test_perfect_separation(self):
        y = [1, 1, 0, 0]
        s = [0.99, 0.8, 0.1, 0.2]
        m = binary_metrics(y, s, 0.5)
        self.assertEqual(m["sensitivity_pneumonia"], 1.0)
        self.assertEqual(m["specificity_normal"], 1.0)

    def test_select_threshold_reaches_target_sensitivity(self):
        y = [1, 1, 0, 0, 1, 0]
        s = np.array([0.1, 0.2, 0.7, 0.9, 0.55, 0.4])
        t = select_threshold_for_sensitivity(y, s, target=0.66)
        self.assertGreaterEqual(binary_metrics(y, s, t)["sensitivity_pneumonia"], 0.66)
        self.assertEqual(t, 0.2)  # highest threshold still covering 2/3 positives

    def test_bootstrap_ci_bounds(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 200)
        s = np.clip(rng.normal(0.6, 0.2, 200) + 0.2 * y, 0, 1)
        lo, hi = bootstrap_ci(y, s, 0.5, lambda m: m["sensitivity_pneumonia"], n=200, seed=0)
        self.assertLessEqual(lo, hi)
        self.assertGreaterEqual(lo, 0.0)
        self.assertLessEqual(hi, 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
