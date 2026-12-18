"""FedAvg with the bookkeeping the roadmap asks for.

Aggregation rule: standard sample-weighted FedAvg (Flower's FedAvg), where each client's weight is the
number of training examples it reports for that round. After every round the server
  - saves the global model (federated_artifacts/checkpoints/global_round_NNN.pt and global_latest.pt)
  - appends one JSON line per fit round and per evaluation round to logs/round_metrics.jsonl
    (participating clients, n_i, normalized weights, bytes transferred, timings, per-client metrics)
The server only ever sees model parameters, example counts and the approved metrics. Never raw records.

Later phases (FedProx, trust-aware aggregation) can be added by subclassing LoggingFedAvg.
"""
import json
import shutil
import time
from pathlib import Path

from flwr.common import parameters_to_ndarrays, ndarrays_to_parameters
from shared.protected import directory, authenticate, combine
from flwr.server.strategy import FedAvg

from shared.fedavg import aggregation_weights
from shared.model import save_checkpoint


class LoggingFedAvg(FedAvg):
    def __init__(self, cfg, ckpt_dir, log_path, **kwargs):
        super().__init__(**kwargs)
        self.cfg = cfg
        self.ckpt_dir = Path(ckpt_dir)
        self.log_path = Path(log_path)
        self.log_path.write_text("")                         # start a fresh log for this run

    def _log(self, record):
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def aggregate_fit(self, server_round, results, failures):
        t0 = time.time()
        if failures or len(results) != 3:
            raise ValueError("incomplete fit round")
        if self.cfg.get("private_dir"):
            replies = [(f.num_examples, f.metrics, parameters_to_ndarrays(f.parameters), None)
                       for _, f in results]
            authenticate(directory(self.cfg), "fit", server_round, replies)
            merged = combine([x[2] for x in replies], sum(x[0] for x in replies))
            params, metrics = ndarrays_to_parameters(merged), {}
        else:
            params, metrics = super().aggregate_fit(server_round, results, failures)
        agg_seconds = time.time() - t0
        if params is None:
            self._log({"type": "fit", "round": server_round, "error": "aggregation returned no parameters",
                       "failures": len(failures)})
            return params, metrics
        arrays = parameters_to_ndarrays(params)
        ns = [fit_res.num_examples for _, fit_res in results]
        weights = aggregation_weights(ns)
        up = sum(sum(a.nbytes for a in parameters_to_ndarrays(fr.parameters)) for _, fr in results)
        down = sum(a.nbytes for a in arrays) * len(results)   # global model sent to each participating client
        version = f"round_{server_round:03d}"
        save_checkpoint(self.ckpt_dir / f"global_{version}.pt", arrays, self.cfg,
                        extra={"round": int(server_round), "aggregation": "FedAvg weighted by n_train",
                               "n_clients": len(results)})
        shutil.copyfile(self.ckpt_dir / f"global_{version}.pt", self.ckpt_dir / "global_latest.pt")
        self._log({
            "masked": bool(self.cfg.get("private_dir")), "mu": self.cfg["federated"].get("mu", 0),
            "type": "fit", "round": server_round, "global_model_version": version,
            "aggregation_rule": "FedAvg: weight_i = n_train_i / sum(n_train)",
            "clients": [{"node": fr.metrics.get("node"), "device": fr.metrics.get("device"),
                         "n_train": fr.num_examples, "weight": w,
                         "train_loss": fr.metrics.get("train_loss"), "train_seconds": fr.metrics.get("train_seconds")}
                        for (_, fr), w in zip(results, weights)],
            "failures": len(failures), "aggregation_seconds": agg_seconds,
            "bytes_up": int(up), "bytes_down": int(down)})
        return params, metrics

    def aggregate_evaluate(self, server_round, results, failures):
        if failures or len(results) != 3:
            raise ValueError("incomplete evaluation round")
        if self.cfg.get("private_dir"):
            authenticate(directory(self.cfg), "evaluate", server_round,
                         [(e.num_examples, e.metrics, (), e.loss) for _, e in results])
            for _, e in results:
                del e.metrics["tag"]
        self._log({"type": "evaluate", "round": server_round, "failures": len(failures),
                   "clients": [{"num_examples": er.num_examples, "loss": er.loss, **er.metrics}
                               for _, er in results]})
        return super().aggregate_evaluate(server_round, results, failures)


def weighted_mean_metrics(keys):
    """Metrics aggregation used for the console summary. Per-client numbers are in the log: an average can hide a weak client."""
    def agg(items):
        total = sum(n for n, _ in items)
        out = {}
        for k in keys:
            vals = [(n, m[k]) for n, m in items if k in m and isinstance(m[k], (int, float))]
            if vals:
                out[k] = sum(n * v for n, v in vals) / max(sum(n for n, _ in vals), 1)
        return out
    return agg
