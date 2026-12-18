"""FedAvg inside ONE process, no Flower and no networking.

    python experiments/run_fedavg_inprocess.py [--config federated_config.yaml] [--rounds N]

Why it exists: (1) fast debugging of the federated logic, (2) a reference to cross-check the Flower run.
It uses the same NodeRuntime, the same seeds and the same weighted_average as the real system, so with the
same config it should reproduce the Flower global model (up to tiny floating point differences).
Saves federated_artifacts/inprocess/global_round_NNN.pt and results/fedavg_inprocess.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from federated_clients.client_core import NodeRuntime
from shared.config import NODES, load_config, sub_dir
from shared.fedavg import aggregation_weights, weighted_average
from shared.model import get_parameters, initial_model, save_checkpoint


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="federated_config.yaml")
    p.add_argument("--rounds", type=int, default=None)
    a = p.parse_args()
    cfg = load_config(a.config)
    fed = cfg["federated"]
    rounds = a.rounds or int(fed["rounds"])
    out_dir, res_dir = sub_dir(cfg, "inprocess"), sub_dir(cfg, "results")
    runtimes = {n: NodeRuntime(cfg, n) for n in NODES}
    global_params = get_parameters(initial_model(cfg))
    save_checkpoint(out_dir / "global_round_000.pt", global_params, cfg, extra={"round": 0})
    history = []
    for r in range(1, rounds + 1):
        t0 = time.time()
        round_cfg = {"server_round": r, "local_epochs": fed["local_epochs"], "batch_size": fed["batch_size"],
                     "lr": fed["lr"], "weight_decay": fed["weight_decay"]}
        updates = []
        for n in NODES:
            params, count, m = runtimes[n].fit_local(global_params, round_cfg)
            updates.append((params, count))
        global_params = weighted_average(updates)
        weights = aggregation_weights([c for _, c in updates])
        save_checkpoint(out_dir / f"global_round_{r:03d}.pt", global_params, cfg, extra={"round": r})
        save_checkpoint(out_dir / "global_latest.pt", global_params, cfg, extra={"round": r})
        evals = {}
        for n in NODES:
            _, _, m = runtimes[n].evaluate_local(global_params, fed["eval_split"])
            evals[n] = {k: m[k] for k in ("accuracy", "macro_f1", "weighted_f1", "fpr")}
        history.append({"round": r, "weights": dict(zip(NODES, weights)), "eval": evals, "seconds": time.time() - t0})
        print(f"[round {r:2d}] " + "  ".join(f"{n}: F1 {evals[n]['macro_f1']:.3f}" for n in NODES)
              + f"   ({time.time() - t0:.1f}s)", flush=True)
    (res_dir / "fedavg_inprocess.json").write_text(json.dumps({"rounds": rounds, "history": history}, indent=2))
    print(f"saved {res_dir / 'fedavg_inprocess.json'} and checkpoints in {out_dir}")


if __name__ == "__main__":
    main()
