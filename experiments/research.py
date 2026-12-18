"""Controlled experiments with identical initialization, data and training schedules."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from federated_clients.client_core import NodeRuntime
from shared.config import NODES, load_config, sub_dir
from shared.fedavg import weighted_average
from shared.model import initial_model, get_parameters, save_checkpoint


def screen(reference, updates):
    """Reject unusually large changes relative to this round's median client norm."""
    norms = {}
    for node, (params, count) in updates.items():
        if count <= 0 or len(params) != len(reference):
            raise ValueError("invalid update")
        norms[node] = float(np.sqrt(sum(np.sum((x.astype(float) - y)**2)
                                         for x, y in zip(params, reference))))
    median = max(float(np.median(list(norms.values()))), 1e-12)
    return {n: {"norm": d, "score": min(1., median / max(d, 1e-12)),
                "rejected": d > 3 * median} for n, d in norms.items()}


def experiment(cfg, clients, name, mu=0., robust=False, noisy=False):
    params = get_parameters(initial_model(cfg))
    fed = cfg["federated"]
    history = []
    rng = np.random.default_rng(cfg["seed"])
    for r in range(1, fed["rounds"] + 1):
        updates = {}
        for n, rt in clients.items():
            weights, count, _ = rt.fit_local(params, dict(fed, server_round=r, mu=mu))
            if noisy and n == "iot":
                weights = [x + rng.normal(0, .1, x.shape).astype(x.dtype) for x in weights]
            if any(not np.isfinite(x).all() for x in weights):
                raise ValueError("non-finite parameters")
            updates[n] = weights, count
        scores = screen(params, updates)
        rejected = [n for n in updates if robust and scores[n]["rejected"]]
        params = weighted_average([pair for n, pair in updates.items() if n not in rejected])
        val = {n: rt.evaluate_local(params)[2]["macro_f1"] for n, rt in clients.items()}
        history.append(dict(round=r, scores=scores, excluded=rejected, validation=val))
    test = {n: rt.evaluate_local(params, "test")[2] for n, rt in clients.items()}
    save_checkpoint(sub_dir(cfg, "research") / (name + ".pt"), params, cfg,
                    extra=dict(round=r, aggregation=name, mu=mu))
    print(name, [round(m["macro_f1"], 4) for m in test.values()], flush=True)
    return dict(mu=mu, noise_std_iot=.1 if noisy else 0., robust=robust, history=history, test=test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="pilot.yaml")
    cfg = load_config(parser.parse_args().config)
    clients = {n: NodeRuntime(cfg, n) for n in NODES}
    runs = {}
    for name, opts in [("FedAvg", {}), ("FedProx", dict(mu=.01)), ("Filtered", dict(robust=True)),
                       ("Noisy", dict(noisy=True)), ("FilteredNoisy", dict(robust=True, noisy=True))]:
        runs[name] = experiment(cfg, clients, name, **opts)
        (sub_dir(cfg, "results") / "research.json").write_text(json.dumps(runs, indent=2))
