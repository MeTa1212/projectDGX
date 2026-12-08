# Campus node: intrusion detection model

First model of the federated cyber-threat framework. Trains on NF-CSE-CIC-IDS2018-v2
(43 NetFlow features). Every script takes `--config <file>`; run from this folder.

## Already tested (on synthetic data, CPU)
The whole pipeline ran end to end in both multiclass and binary mode. It has NOT been run on the
real dataset or on a GPU yet, and XGBoost's GPU path is untested. Scores on synthetic data mean nothing.

## Check the pipeline without the dataset
    pip install -r requirements.txt          # skip on the DGX NGC container if torch is preinstalled
    python src/make_synthetic.py
    python src/inspect_data.py --config config_smoke.yaml
    python src/preprocess.py   --config config_smoke.yaml
    python src/baselines.py    --config config_smoke.yaml
    python src/train.py        --config config_smoke.yaml
    python src/evaluate.py     --config config_smoke.yaml

## Run on the real data (DGX)
1. Download NF-CSE-CIC-IDS2018-v2 from https://staff.itee.uq.edu.au/marius/NIDS_datasets/
   and put the CSV at `data/raw/NF-CSE-CIC-IDS2018-v2.csv` (or change `raw_csv` in config.yaml).
2. `python src/inspect_data.py --config config.yaml --max-rows 2000000`
   - Confirm the label column name (`Attack`) and that every raw label maps to a unified class.
   - If something is "unmapped", edit `map_label()` in `src/utils.py`.
   - If the column list differs from `drop_columns` in config.yaml, adjust it. Identifier columns
     (IPs, ports, timestamps) must be dropped.
3. `python src/preprocess.py --config config.yaml`   (slowest step; saves arrays to data/processed)
4. `python src/baselines.py  --config config.yaml`   (Logistic Regression + XGBoost)
5. `python src/train.py      --config config.yaml`   (MLP, mixed precision on GPU)
6. `python src/evaluate.py   --config config.yaml`   (test metrics, latency, unseen-attack rate)

Outputs are written to `artifacts/` (model.pt, scaler.joblib, metrics.json, baselines.json ...).

## Settings you will probably change (config.yaml)
- `train.task`: `multiclass` first, then `binary` (benign vs attack).
- `data.holdout_attack`: set to `Botnet`, rerun steps 3 to 6. Botnet flows are removed from
  train/val/test and kept aside; `evaluate.py` reports how many the model flags as attacks.
  This is your "attack never seen before" baseline number for the federated comparison.
- `data.benign_keep_frac` / `benign_cap`: how much benign traffic to keep (memory and speed).

## Design choices made for later federation
- All nodes will share `UNIFIED_CLASSES` in `src/utils.py` (fixed order, 10 classes). Classes a node
  never sees simply have no samples.
- The MLP has no BatchNorm, so averaging weights across nodes stays simple.
- `model.py` has `get_weights` / `set_weights`, and `train.py` has `train_local()` and `predict()`,
  which a Flower client can call directly.
- Scaler is fit on training data only. For federation you will need a shared way to scale features.

## Known limitations
- Categorical-like fields (PROTOCOL, L7_PROTO, ICMP types) are treated as plain numbers.
- Random splits put near-identical flows in train and test, so scores of 99%+ are likely. The
  held-out-attack test is the more honest check.
- Duplicates are removed before splitting; rare classes with fewer than 20 rows are dropped.
