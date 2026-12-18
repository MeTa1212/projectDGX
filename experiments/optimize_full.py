"""Full-data strategy comparisons. Training reads training and validation splits only."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from federated_clients.client_core import NodeRuntime
from shared.config import NODES, load_config, shared_dir
from shared.fedavg import weighted_average
from shared.model import get_parameters, initial_model, load_checkpoint, save_checkpoint

CONFIG = "federated_artifacts/full/config.yaml"
STRATEGIES = {"fedavg": 0., "equal": 0., "fedprox": .01}


def train(cfg, clients, strategy, mu, out):
    root = shared_dir(cfg)
    folder = out / strategy
    folder.mkdir(parents=True, exist_ok=True)
    fed = cfg["federated"]
    rounds = int(fed["rounds"])
    if strategy == "fedavg":
        # Replay only the last round, retaining the original Flower global checkpoint.
        start = rounds
        params = get_parameters(load_checkpoint(root / "checkpoints" / f"global_round_{rounds-1:03}.pt", cfg)[0])
    else:
        start = 1
        params = get_parameters(initial_model(cfg))
    history = []
    for r in range(start, rounds + 1):
        updates, metrics = [], {}
        for node, rt in clients.items():
            p, count, m = rt.fit_local(params, dict(fed, server_round=r, mu=mu))
            if not m["device"].startswith("cuda"):
                raise RuntimeError("GPU training required")
            metrics[node] = m
            updates.append((p, 1 if strategy == "equal" else count))
            if r == rounds:
                save_checkpoint(folder / (node + ".pt"), p, cfg,
                                dict(node=node, strategy=strategy, round=r, mu=mu, personalized=True))
        merged = weighted_average(updates)
        if strategy == "fedavg":
            params = get_parameters(load_checkpoint(root / "checkpoints/global_latest.pt", cfg)[0])
            diff = max(float(abs(a-b).max()) for a,b in zip(params, merged))
            print("FedAvg replay max difference", diff, flush=True)
        else:
            params = merged
        val = {n: rt.evaluate_local(params, "val")[2] for n, rt in clients.items()}
        print(strategy, r, "validation detection", [round(m["attack_detection_rate"],4) for m in val.values()], flush=True)
        history.append(dict(round=r, fit=metrics, validation=val, mu=mu,
                            weights=[c/sum(z for _,z in updates) for _,c in updates]))
        (folder / "history.json").write_text(json.dumps(history, indent=2))
        save_checkpoint(folder / f"round_{r:02}.pt", params, cfg, dict(strategy=strategy, round=r, mu=mu))
    save_checkpoint(folder / "global.pt", params, cfg, dict(strategy=strategy, round=rounds, mu=mu))


def main():
    cfg = load_config(CONFIG)
    out = shared_dir(cfg) / "optimization"
    clients = {n: NodeRuntime(cfg, n) for n in NODES}
    for strategy, mu in STRATEGIES.items():
        train(cfg, clients, strategy, mu, out)


if __name__ == "__main__":
    main()
