"""Evaluate the frozen validation choices and all prespecified comparison arms."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.optimize_full import CONFIG, STRATEGIES
from shared.config import NODES, load_config, shared_dir
from shared.data import load_split
from shared.metrics import evaluate_arrays
from shared.model import load_checkpoint


def evaluate(cfg):
    root = shared_dir(cfg)
    base = root / "optimization"
    choices = json.loads((base / "selected/decisions.json").read_text())
    for n in NODES:
        choice = choices["nodes"][n]["choice"]
        _, saved = load_checkpoint(base / f"selected/{n}.pt", cfg)
        if (saved["node"],saved["source"],saved["applied_benign_offset"]) != (n,choice["source"],choice["offset"]):
            raise ValueError("checkpoint differs from frozen decision")
    results = {}
    for node in NODES:
        X, y = load_split(cfg, node, "test")
        paths = {"standalone":root / f"standalone/{node}.pt"}
        for method in STRATEGIES:
            paths[method] = base / method / "global.pt"
            paths[method + "_local"] = base / method / f"{node}.pt"
        paths["selected"] = base / f"selected/{node}.pt"
        results[node] = {}
        for name, path in paths.items():
            model, _ = load_checkpoint(path, cfg)
            m = evaluate_arrays(model, X, y, cfg["device"])
            results[node][name] = m
            print(node, name, *(round(m[k],5) for k in ("attack_detection_rate","fpr","macro_f1")), flush=True)
        del X, y
    (base/"test.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    reference = json.loads((root/"results/eval_matrix.json").read_text())["own_test"]
    for n in NODES:
        for key, ref in (("fedavg","global"),("standalone","standalone")):
            if results[n][key]["confusion"] != reference[ref][n]["confusion"]:
                raise ValueError("Baseline mismatch")


if __name__ == "__main__":
    evaluate(load_config(CONFIG))
