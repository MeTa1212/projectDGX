import unittest
import numpy as np
from experiments.select_full import histograms, sweep, quality


class SelectionTests(unittest.TestCase):
    def test_histogram_matches_argmax_including_ties(self):
        margins = np.array([-2.,-.5,0.,0.,.5,1.,3.,3.])
        y = np.array([0, 0, 8, 0, 1, 2, 3, 9], dtype=np.uint8)
        attack = np.array([2, 3, 1, 5, 1, 4, 2, 9])
        offsets = np.array([-2.,-.5,0.,.25,3.])
        hist = histograms(y,margins,attack,offsets)
        for offset, actual in zip(offsets, sweep(hist)):
            expected = np.zeros((10,10), dtype=np.int64)
            np.add.at(expected,(y, np.where(margins > offset, attack, 0)),1)
            np.testing.assert_array_equal(actual,expected)

    def test_tie_prefers_lower_false_alarm_rate(self):
        m = dict(macro_f1=.5,attack_detection_rate=.75,offset=0)
        self.assertGreater(quality(dict(m,fpr=.001)), quality(dict(m,fpr=.01)))
