import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from evaluate_csv import compare, targets
from shared.schema import FEATURES


class CsvEvaluationTests(unittest.TestCase):
    def test_multichunk_comparison(self):
        ref = Mock(classes=np.array([0, 2]))
        ref.logits.side_effect = [(np.eye(2)[[0, 1]], np.eye(10)[[1, 0]]),
                                  (np.eye(2)[[0]], np.eye(10)[[2]])]
        chunks = [pd.DataFrame(dict.fromkeys(FEATURES, 0), index=range(len(labels)))
                  .assign(Attack=labels) for labels in (["Benign", "scan"], ["Recon"])]
        scaler = dict(features=FEATURES, mean=[0]*39, scale=[1]*39)
        result = compare(chunks, ref, dict(guarded=[], offsets=[0, 0]), scaler)
        self.assertEqual(result["fedavg"]["false_alarms"], 1)
        self.assertEqual(result["refined"]["false_alarms"], 0)
        self.assertEqual(result["refined"]["missed_attacks"], 1)
        self.assertEqual(result["refined"]["attack_detection_rate"], 0.5)
        self.assertNotIn("loss", result["refined"])

    def test_reject_unmapped_or_missing_labels(self):
        for data in ({"ATTACK": ["unknown"]}, {"Label": [1]}, {"ATTACK": [None]}):
            with self.assertRaises(ValueError):
                targets(pd.DataFrame(data))
