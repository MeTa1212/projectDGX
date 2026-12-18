"""Standalone baselines: each node trains ALONE on its own data (no federation).

    python experiments/run_standalone.py [--config federated_config.yaml] [--rounds N]

Fair comparison with federated training: same model, same initial weights, same shared (global) input
scaling, same optimizer settings, and the same total number of local epochs (rounds x local_epochs).
Saves federated_artifacts/standalone/<node>.pt and results/standalone.json.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from federated_clients.client_core import NodeRuntime
from shared.config import NODES, load_config, sub_dir
from shared.model import get_parameters, initial_model, save_checkpoint


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="federated_config.yaml")
    p.add_argument("--rounds", type=int, default=None, help="use the same number as your federated run")
    a = p.parse_args()
    cfg = load_config(a.config)
    fed = cfg["federated"]
    rounds = a.rounds or int(fed["rounds"])
    epochs = rounds * int(fed["local_epochs"])
    out_dir, res_dir = sub_dir(cfg, "standalone"), sub_dir(cfg, "results")
    init = get_parameters(initial_model(cfg))
    results = {"total_epochs": epochs, "nodes": {}}
    for node in NODES:
        rt = NodeRuntime(cfg, node)
        params, n, m = rt.fit_local(init, {"server_round": 1, "local_epochs": epochs, "batch_size": fed["batch_size"],
                                           "lr": fed["lr"], "weight_decay": fed["weight_decay"]})
        _, _, val = rt.evaluate_local(params, "val")
        _, _, test = rt.evaluate_local(params, "test")
        save_checkpoint(out_dir / f"{node}.pt", params, cfg, extra={"round": 0, "aggregation": f"standalone {node}"})
        results["nodes"][node] = {"device": m["device"], "n_train": n, "train_loss": m["train_loss"], "val": val, "test": test}
        print(f"[standalone:{node}] {epochs} epochs  val macro-F1 {val['macro_f1']:.4f}  test macro-F1 {test['macro_f1']:.4f}", flush=True)
    (res_dir / "standalone.json").write_text(json.dumps(results, indent=2))
    print(f"saved {res_dir / 'standalone.json'}")


if __name__ == "__main__":
    main()
