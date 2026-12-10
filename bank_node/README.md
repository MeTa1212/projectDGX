# Bank node: intrusion detection model

Second node of the federated cyber-threat framework. It stands in for a college bank's server
network, using **NF-UNSW-NB15-v2** (43 NetFlow features). No public dataset comes from a real bank,
so UNSW-NB15 simulates an enterprise server environment. State this in your report.

The code is the same as the campus node. Only the config, the synthetic-data generator and this
README differ. Keep `src/model.py`, `src/utils.py` and the model settings identical on every node,
because federated averaging needs the same layers, the same 43 inputs and the same class list.

## Already tested (synthetic data, CPU)
The whole pipeline ran end to end. It has NOT been run on the real dataset or on a GPU.
Scores on synthetic data mean nothing.

## Check the pipeline without the dataset
    pip3 install --user -r requirements.txt
    python3 src/make_synthetic.py
    python3 src/preprocess.py --config config_smoke.yaml
    python3 src/baselines.py  --config config_smoke.yaml
    python3 src/train.py      --config config_smoke.yaml
    python3 src/evaluate.py   --config config_smoke.yaml

## Run on the real data
1. Download NF-UNSW-NB15-v2 from https://staff.itee.uq.edu.au/marius/NIDS_datasets/ and put the
   CSV at `data/raw/NF-UNSW-NB15-v2.csv` (or change `raw_csv` in config.yaml).
2. `python3 src/inspect_data.py --config config.yaml`
   - Confirm the label column (`Attack`) and that every raw label maps to a unified class.
   - Expected raw labels: Benign, Exploits, Fuzzers, Generic, Reconnaissance, DoS, Backdoor,
     Analysis, Shellcode, Worms. If any shows as "unmapped", edit `map_label()` in `src/utils.py`.
3. `python3 src/preprocess.py --config config.yaml`
4. `python3 src/baselines.py  --config config.yaml`
5. `python3 src/train.py      --config config.yaml`
6. `python3 src/evaluate.py   --config config.yaml`

Outputs go to `artifacts/` (model.pt, scaler.joblib, metrics.json, baselines.json ...).

## How the labels are grouped
All nodes share the same 10 unified classes (`UNIFIED_CLASSES` in `src/utils.py`). For this node:

| Raw label | Unified class |
|---|---|
| Benign | Benign |
| DoS | DoS_DDoS |
| Reconnaissance | Recon |
| Backdoor | Backdoor |
| Exploits, Fuzzers, Generic, Analysis, Shellcode, Worms | Exploit |

So this node only ever has five classes with samples: Benign, DoS_DDoS, Recon, Exploit and
Backdoor. It never sees Botnet, BruteForce, Web, Infiltration or MITM_Ransomware. That gap is what
the federated model is meant to fill.

## Settings you may change (config.yaml)
- `train.task`: `multiclass` first, then `binary`.
- `data.holdout_attack`: e.g. `Backdoor`. Those flows are removed from train/val/test and kept
  aside; `evaluate.py` reports how many the model flags as attacks.
- `data.benign_cap`: the file has far more benign than attack flows, so check class counts in the
  preprocessing output and the per-class recall in the evaluation.

## Known limitations
- Attacks are a small share of this dataset, so judge results by macro F1 and per-class recall, not accuracy.
- Each node fits its own scaler on its own data. For real federated training you will need a shared
  way to scale features, otherwise the averaged weights will not line up well across nodes.
- Categorical-like fields (PROTOCOL, L7_PROTO, ICMP types) are treated as plain numbers.
- Random splits put near-identical flows in train and test, so scores of 99%+ are likely.
- Duplicates are removed before splitting; rare classes with fewer than 20 rows are dropped.
