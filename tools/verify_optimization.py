"""Check training counts, selection rules, checkpoint contents and held-out sample counts."""
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.select_full import CONFIG, STRATEGIES, MAX_FPR, OFFSETS, quality
from shared.config import NODES, load_config, shared_dir
from shared.model import load_checkpoint


def read(path):
    return json.loads(path.read_text())


def verify():
    cfg = load_config(CONFIG)
    root = shared_dir(cfg)
    base = root / "optimization"
    sel = base / "selected"
    decision = read(sel / "decisions.json")
    assert decision["max_validation_fpr"] == MAX_FPR
    sizes = read(root / "data_report.json")
    scores = read(base / "test.json")
    count = 0
    for strategy, mu in STRATEGIES.items():
        history = read(base / strategy / "history.json")
        rounds = cfg["federated"]["rounds"]
        assert [e["round"] for e in history] == ([rounds] if strategy == "fedavg" else list(range(1,rounds+1)))
        for event in history:
            assert event["mu"] == mu
            weights = [1 if strategy == "equal" else sizes[n]["splits"]["train"]["rows"] for n in NODES]
            assert event["weights"] == [w / sum(weights) for w in weights]
            for n in NODES:
                assert event["fit"][n]["device"].startswith("cuda")
                assert event["fit"][n]["n_train"] == sizes[n]["splits"]["train"]["rows"]
                assert event["validation"][n]["n"] == sizes[n]["splits"]["val"]["rows"]
                count += 1
    print("Checked",count,"local updates including the FedAvg replay.")
    for node in NODES:
        curve = read(sel / f"{node}_curve.json")
        assert len(curve) == len(OFFSETS)*2*len(STRATEGIES)
        winner = max((v for v in curve if v["fpr"] <= MAX_FPR), key=quality)
        assert winner == decision["nodes"][node]["choice"]
        assert decision["nodes"][node]["validation"]["fpr"] <= MAX_FPR
        original, _ = load_checkpoint(base / winner["source"], cfg)
        chosen, _ = load_checkpoint(sel / f"{node}.pt", cfg)
        with torch.no_grad():
            original.net[-1].bias[0].add_(winner["offset"])
        for a,b in zip(original.parameters(),chosen.parameters(),strict=True):
            assert torch.equal(a,b)
        assert len(scores[node]) == 8
        for metrics in scores[node].values():
            assert metrics["n"] == sizes[node]["splits"]["test"]["rows"]
            assert metrics["n"] == sum(map(sum, metrics["confusion"]["matrix"]))
        print(node, "selection and test counts verified")


if __name__ == "__main__":
    verify()
