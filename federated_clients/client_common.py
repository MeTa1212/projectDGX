"""Flower wrapper around NodeRuntime, and the shared command-line entry point for the three clients."""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("FLWR_TELEMETRY_ENABLED", "0")      # no usage reports to the Flower project

import flwr as fl

from federated_clients.client_core import NodeRuntime, flat_metrics
from shared.config import load_config
from shared.protected import directory, mask, tag


class FlowerNodeClient(fl.client.NumPyClient):
    def __init__(self, runtime):
        self.rt = runtime
        self.folder = directory(runtime.cfg) if runtime.cfg.get("private_dir") else None
        if self.folder:
            self.key = (self.folder / runtime.node / "auth.key").read_bytes()

    def get_parameters(self, config):
        return self.rt.get_parameters()

    def fit(self, parameters, config):
        params, n, metrics = self.rt.fit_local(parameters, config)
        if self.folder:
            r = config["server_round"]
            params = mask(self.folder, self.rt.node, r, params, n)
            metrics["tag"] = tag(self.key, "fit", r, n, metrics, params)
        return params, int(n), metrics

    def evaluate(self, parameters, config):
        split = str(config.get("eval_split", "val"))
        if split != "val":
            raise ValueError("validation only during federation")
        loss, n, m = self.rt.evaluate_local(parameters, split)
        metrics = flat_metrics(self.rt.node, split, m)
        if self.folder:
            metrics["tag"] = tag(self.key, "evaluate", config["server_round"], n, metrics, loss=float(loss))
        return float(loss), int(n), metrics


def main(node):
    p = argparse.ArgumentParser(description=f"Federated client for the {node} node")
    p.add_argument("--config", default="federated_config.yaml")
    p.add_argument("--server-address", default=None)
    a = p.parse_args()
    cfg = load_config(a.config)
    address = a.server_address or cfg["federated"]["server_address"]
    rt = NodeRuntime(cfg, node)
    print(f"[{node}] {len(rt.y_train):,} train / {len(rt.y_val):,} val examples on {rt.device}; "
          f"connecting to {address}", flush=True)
    cert = (directory(cfg) / "root.pem").read_bytes() if cfg.get("private_dir") else None
    fl.client.start_client(server_address=address, root_certificates=cert, client=FlowerNodeClient(rt).to_client())
    print(f"[{node}] finished", flush=True)
