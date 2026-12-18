# Federated layer (Bank + Campus + IoT) — minimal FedAvg prototype

This adds the federated part to `projectDGX/`, following the Federated Learning Implementation Roadmap
(phases 1 to 6). It does NOT change `campus_node/`, `bank_node/` or `iot_node/`.

```
projectDGX/
├── bank_node/  campus_node/  iot_node/      (your existing local pipelines)
├── federated_config.yaml                     settings for everything below
├── shared/                                   ONE canonical model, schema, metrics, FedAvg reference
├── tools/
│   ├── check_compatibility.py                PHASE 1 gate (run this before anything else)
│   ├── make_global_scaler.py                 gives all clients the same input scaling
│   └── make_synthetic_nodes.py               fake data for the 3 nodes (test without the DGX)
├── federated_clients/                        bank_client.py, campus_client.py, iot_client.py (Flower)
├── federated_server/                         server.py, strategy.py (Flower + FedAvg + checkpoints + logs)
└── experiments/                              standalone baselines, in-process FedAvg, evaluation, comparison
```

Requires **Python 3.11 or newer** (Flower 1.46). Check with `python3 --version`.

## 1. Test everything now, without the DGX (fake data, CPU)
Unzip this folder's contents into a scratch folder (or the repo root) and run from there:
```
pip install -r requirements.txt
python tools/make_synthetic_nodes.py             # fake data for the 3 nodes (each sees different attacks)
python tools/check_compatibility.py              # Phase 1 gate: all lines must say PASS
python tools/make_global_scaler.py               # shared input scaling for all clients
python experiments/run_standalone.py --rounds 12
python experiments/run_fedavg_inprocess.py --rounds 12     # FedAvg in one process (fast debugging)
python experiments/run_flower_local.py --rounds 12         # real Flower: server + 3 clients as 4 processes
python experiments/evaluate_models.py            # final TEST evaluation
python experiments/compare_results.py            # tables: standalone vs federated
```
Try the gate on a deliberately broken node: `python tools/make_synthetic_nodes.py --break iot:features` (also
`bank:classes`, `campus:shape`) in a scratch folder, then run the gate there. It must FAIL and exit with code 1.

## 2. Run on your real nodes (DGX)
1. Put these files in the repo root (`projectDGX/`). Edit `federated_config.yaml` if your node outputs are elsewhere.
   Each node needs: `<node>/artifacts/{model.pt, feature_names.json, scaler.joblib}` and
   `<node>/data/processed/{train,val,test}.npz` (the files each node's own preprocess/train scripts already write).
2. **Gate (milestone M1):** `python tools/check_compatibility.py`
   If anything FAILS, fix that first (see "If the gate fails"). Do not start FedAvg until it passes.
3. **Shared scaling:** `python tools/make_global_scaler.py`
4. **Baselines:** `python experiments/run_standalone.py --rounds 10`
5. **Federated run (M2 to M4):** either
   `python experiments/run_flower_local.py --rounds 10`  (starts everything for you), or in four terminals,
   server first:
   ```
   python federated_server/server.py --rounds 10
   python federated_clients/bank_client.py
   python federated_clients/campus_client.py
   python federated_clients/iot_client.py
   ```
   Use `tmux` on the DGX. Run `python3 experiments/run_flower_local.py` rather than `python` if `python` is not found.
6. **Evaluate (M5):** `python experiments/evaluate_models.py` then `python experiments/compare_results.py`.

Outputs are in `federated_artifacts/`: `checkpoints/global_round_NNN.pt` (+ `global_latest.pt`), `logs/round_metrics.jsonl`
(per round: clients, n_i, weights, bytes, timings, per-client metrics), `results/comparison.md`.

## If the gate fails
- **Feature order differs:** make that node's preprocessing use `shared/feature_schema.json` (the IoT list) and retrain it.
  Averaging weights across different feature orders is meaningless even though the shapes match.
- **Class list differs:** the node must use the 10-class order in `shared/schema.py`.
- **Architecture/state-dict differs:** retrain that node with the settings in `federated_config.yaml` (model section).

## Design choices (and why)
- **One scaling for everyone.** Each node had fitted its own StandardScaler. `make_global_scaler.py` combines the nodes'
  saved mean/variance/count (exactly, no raw data) and converts the existing arrays with an exact affine formula, so
  you do not re-read the big CSVs. This shares per-feature summary statistics; state that in your threat model.
- **Aggregation:** standard FedAvg weighted by each client's number of training examples (n_i) for that round.
- **Local training:** AdamW with a fresh optimizer each round; local class weights (computed locally, never shared).
- **Validation during rounds, TEST only at the end.** Rounds evaluate on each client's validation split.
- **Standalone baselines use the same model, init, scaling and total epochs** as the federated run, so the comparison is fair.
- **In-process runner** exists to debug without networking and to cross-check Flower.

## What was tested here (synthetic data, CPU, Flower 1.46.0)
- Gate passes on compatible nodes and FAILS (exit code 1) on a feature-order mismatch, a class-order mismatch and an architecture mismatch.
- Global scaler matches a brute-force recomputation (max difference 2e-7).
- Flower server + 3 client processes complete 4 and 12 rounds cleanly (exit code 0 for all four processes).
- Flower and the in-process reference give the same global model after round 1 (difference 1.5e-8) and the same per-client
  F1 later. Later-round weight differences (up to 6e-3) were shown to be ordinary training sensitivity: a deliberate 1e-8
  perturbation of the reference produces the same growth. The in-process run is exactly repeatable.
- NOT tested: real data, GPU, TLS/mTLS, secure aggregation, FedProx, trust-aware aggregation, dashboard, MLflow.

## What the fake-data experiment showed (do not read this as a result about real traffic)
With each node seeing different attack classes, the global model:
- gained a lot on classes a node never trained on (after 12 rounds, Bank: BruteForce recall 0% -> 93%, Web 0% -> 98%), but
- scored LOWER than each node's standalone model on its own test set (after 60 rounds, test macro-F1 Bank 0.86 vs 0.98 standalone), and
- was weakest on classes that exist at only ONE node (Exploit at Bank, MITM_Ransomware at IoT).
It was still improving with more rounds (Bank validation macro-F1 0.77 at round 10 -> 0.86 at round 60). This is the non-IID problem
the roadmap plans for (phases 6 and 7: non-IID analysis, FedProx). Expect to need many more rounds than standalone epochs.
Federated learning does not automatically beat standalone training on a node's own data; report every node separately.

## Cautions
- Flower's `start_server`/`start_client` style used here is marked deprecated in Flower 1.46 (it still works and prints a warning).
  Moving to Flower's SuperLink/SuperNode deployment is the natural step when you add TLS (phase 8).
- Telemetry to the Flower project is switched off (`FLWR_TELEMETRY_ENABLED=0`) in the server and clients.
- IoT's data was sampled with a per-class cap (benign included), so its false positive rate is not comparable to Bank/Campus.
- The "locally unseen classes" table pools test flows from other nodes. That is an evaluation experiment. It measures
  attacks unseen by one node but known to another, not true zero-day attacks.
- Do not claim real-time response, secure aggregation, mTLS or privacy guarantees until they are implemented and tested.
