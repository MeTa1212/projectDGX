import tempfile
import unittest
from pathlib import Path
import numpy as np
from shared.config import NODES
from shared.protected import provision, tag, authenticate, mask, combine
from shared.fedavg import weighted_average
from experiments.research import screen


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        provision(self.root, [(3,)], 1)
        self.groups, self.replies, self.raw = [], [], []
        for i, node in enumerate(NODES, 1):
            x = [np.array([.3214, -.732, .81], dtype=np.float32) * i]
            count = i * 19
            self.raw.append((x, count))
            hidden = mask(self.root, node, 1, x, count)
            self.groups.append(hidden)
            metrics = dict(node=node)
            key = (self.root / node / "auth.key").read_bytes()
            metrics["tag"] = tag(key, "fit", 1, count, metrics, hidden)
            self.replies.append((count, metrics, hidden, None))

    def test_weighted_sum(self):
        authenticate(self.root, "fit", 1, self.replies)
        total = sum(n for _, n in self.raw)
        np.testing.assert_allclose(combine(self.groups, total)[0],
                                   weighted_average(self.raw)[0], atol=1e-7)

    def test_tamper(self):
        self.groups[0][0][1] ^= np.uint64(1)
        with self.assertRaises(ValueError):
            authenticate(self.root, "fit", 1, self.replies)

    def test_replay(self):
        with self.assertRaises(ValueError):
            authenticate(self.root, "fit", 2, self.replies)
        with self.assertRaises(FileNotFoundError):
            mask(self.root, "bank", 1, *self.raw[0])

    def test_missing_or_duplicate(self):
        with self.assertRaises(ValueError):
            combine(self.groups[:2], 57)
        with self.assertRaises(ValueError):
            authenticate(self.root, "fit", 1, [self.replies[0]] * 3)

    def test_filter(self):
        updates = dict(zip(NODES, self.raw))
        updates["iot"] = ([np.array([100., 0., 0.])], 57)
        checks = screen([np.zeros(3)], updates)
        self.assertEqual([n for n in checks if checks[n]["rejected"]], ["iot"])


if __name__ == "__main__":
    unittest.main()
