import unittest

import numpy as np

from evaluate_bot import summarize, unseen_mask
from shared.schema import N_CLASSES
from tools.prepare_full import keys


class ExternalTests(unittest.TestCase):
    def test_theft_counts_as_attack_only(self):
        cm = np.zeros((N_CLASSES+1, N_CLASSES), dtype=np.int64)
        cm[0, 1] = 1
        cm[0, 0] = 3
        cm[2, 1] = 2
        cm[-1, 1] = 1
        cm[-1, 0] = 3
        metrics = summarize(cm)
        self.assertEqual(metrics["flows"], 10)
        self.assertEqual(metrics["mapped_classes"]["n"], 6)
        self.assertEqual(metrics["mapped_classes"]["per_class_recall"]["Recon"], 0)
        self.assertEqual(metrics["detection"], 0.5)
        self.assertEqual(metrics["fpr"], 0.25)
        self.assertEqual(metrics["theft_alerts"], 1)

    def test_empty_subset(self):
        metrics = summarize(np.zeros((N_CLASSES+1, N_CLASSES), dtype=np.int64))
        for key in ("detection", "fpr", "mapped_classes"):
            self.assertIsNone(metrics[key])

    def test_overlap_ignores_signed_zero_and_labels(self):
        prior = np.sort(keys(np.array([[0., 1.], [2., 3.]], dtype="f4")))
        data = np.array([[-0., 1.], [1., 0.], [2., 3.], [1., 0.]], dtype="f4")
        np.testing.assert_array_equal(unseen_mask(data, prior), [False, True, False, True])
