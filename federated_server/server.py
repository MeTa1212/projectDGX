"""Central Flower server (FedAvg).

    python federated_server/server.py [--config federated_config.yaml] [--rounds N] [--server-address host:port]

Start this first, then start the three clients. The round begins when min_clients clients are connected.
The global model is initialised from a seeded model (documented, reproducible) and saved as round 0.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("FLWR_TELEMETRY_ENABLED", "0")      # no usage reports to the Flower project

import flwr as fl
from flwr.common import ndarrays_to_parameters

from federated_server.strategy import LoggingFedAvg, weighted_mean_metrics
from shared.config import load_config, sub_dir
from shared.protected import directory
from shared.model import get_parameters, initial_model, save_checkpoint


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="federated_config.yaml")
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--server-address", default=None)
    a = p.parse_args()
    cfg = load_config(a.config)
    fed = cfg["federated"]
    rounds = a.rounds or int(fed["rounds"])
    address = a.server_address or fed["server_address"]
    if fed["eval_split"] != "val":
        raise ValueError("only validation data can be evaluated during rounds")
    if cfg.get("private_dir"):
        directory(cfg).joinpath("server", "started").touch(exist_ok=False)
    ckpt_dir, log_dir = sub_dir(cfg, "checkpoints"), sub_dir(cfg, "logs")

    init = get_parameters(initial_model(cfg))
    save_checkpoint(ckpt_dir / "global_round_000.pt", init, cfg,
                    extra={"round": 0, "aggregation": "initial seeded model", "n_clients": 0})

    def fit_config(server_round):
        return {"server_round": server_round, "mu": float(fed.get("mu", 0)), "local_epochs": int(fed["local_epochs"]),
                "batch_size": int(fed["batch_size"]), "lr": float(fed["lr"]),
                "weight_decay": float(fed["weight_decay"])}

    def eval_config(server_round):
        return {"server_round": server_round, "eval_split": fed["eval_split"]}

    k = int(fed["min_clients"])
    strategy = LoggingFedAvg(
        cfg=cfg, ckpt_dir=ckpt_dir, log_path=log_dir / "round_metrics.jsonl",
        fraction_fit=1.0, fraction_evaluate=1.0,
        min_fit_clients=k, min_evaluate_clients=k, min_available_clients=k,
        accept_failures=False,                                 # a failed client stops the run instead of being ignored
        initial_parameters=ndarrays_to_parameters(init),
        on_fit_config_fn=fit_config, on_evaluate_config_fn=eval_config,
        fit_metrics_aggregation_fn=weighted_mean_metrics(["train_loss"]),
        evaluate_metrics_aggregation_fn=weighted_mean_metrics(["accuracy", "macro_f1", "fpr"]))

    print(f"[server] FedAvg, {rounds} rounds, waiting for {k} clients on {address}", flush=True)
    t0 = time.time()
    certs = None
    if cfg.get("private_dir"):
        folder = directory(cfg)
        cert = (folder / "root.pem").read_bytes()
        certs = (cert, cert, (folder / "server/key.pem").read_bytes())
    hist = fl.server.start_server(server_address=address, certificates=certs, config=fl.server.ServerConfig(num_rounds=rounds),
                                  strategy=strategy)
    summary = {"rounds": rounds, "seconds": time.time() - t0, "min_clients": k,
               "losses_distributed": hist.losses_distributed,
               "metrics_distributed": {m: v for m, v in hist.metrics_distributed.items()},
               "latest_checkpoint": str(ckpt_dir / "global_latest.pt")}
    (log_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"[server] finished {rounds} rounds in {summary['seconds']:.1f}s. Global model: {summary['latest_checkpoint']}",
          flush=True)


if __name__ == "__main__":
    main()
