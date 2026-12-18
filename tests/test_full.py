import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from shared.metrics import evaluate_mapped, metrics_from_predictions
from shared.model import MLP
from shared.training import fit_local, class_weights
from tools.scan_full import groups


class FullTests(unittest.TestCase):
    def test_group_consistency(self):
        X = np.random.default_rng(0).random((110, 39), dtype=np.float32)
        np.testing.assert_array_equal(groups(X), groups(np.vstack([X, X]))[110:])

    def test_streamed_metrics(self):
        rng = np.random.default_rng(15)
        X = rng.normal(size=(105, 39)).astype("f4")
        y = rng.choice([0, 1, 2, 8], len(X)).astype("u1")
        model = MLP(39, 10).eval()
        m = evaluate_mapped(model, X, y, "cpu", batch_size=17)
        with torch.no_grad():
            pred = model(torch.from_numpy(X)).argmax(1).numpy()
        ref = metrics_from_predictions(y, pred)
        for k, v in ref.items():
            if isinstance(v, dict):
                self.assertEqual(v, m[k])
            else:
                self.assertAlmostEqual(v, m[k])

    def test_each_example_seen(self):
        with tempfile.TemporaryDirectory() as tmp:
            X = np.memmap(Path(tmp)/"X", dtype="f4", mode="w+", shape=(143,39))
            X[:] = 0
            X[:,0] = np.arange(len(X))
            y = np.arange(len(X), dtype="u1") % 10
            model = torch.nn.Linear(39, 10)
            seen = []
            model.register_forward_pre_hook(lambda _, args: seen.extend(args[0][:,0].tolist()))
            fit_local(model, X, y, epochs=2, batch_size=13, lr=.001, weight_decay=0,
                      class_w=class_weights(y), seed=3, device="cpu")
            self.assertEqual(sorted(seen), sorted(list(range(len(X))) * 2))
            del X
