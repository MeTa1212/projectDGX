# Federated intrusion detection

## Latest experiment

[Read the findings](REFINEMENT.md) or [open the dashboard](federated_artifacts/full/dashboard.html). The latest classifiers use the frozen global network plus local XGBoost models, trained on CUDA. They require the **matching global checkpoint, global scaler, local tree and calibration file**. The original PyTorch checkpoint alone still produces the earlier FedAvg predictions.

On the prepared laptop, run the following command to classify a CSV. Replace the input and output names with your filenames. The output path must be new. The other site names are bank and campus.

~~~powershell
.\.venv-gpu\Scripts\python.exe predict_refined.py iot input.csv alerts.csv
~~~

Input must have the 39 named NetFlow columns in shared/feature_schema.json. Labels, addresses and extra columns are ignored. The output contains the one-based record number, class index, class name and binary alert. This offline command processes 32,768 records per batch. It does not act on alerts. The private inference archive includes a separate minimal config and usage instructions.

To reproduce training on a new laptop, set up the GPU environment below and install the optional dependencies. Prepare the original full run first. Archive the old refinement directory before rebuilding. Do not reuse the cache with a different global model or raw dataset.

~~~powershell
uv pip install --python .venv-gpu/Scripts/python.exe -r requirements-refinement.txt
.\.venv-gpu\Scripts\python.exe refine_laptop.py
~~~

The main stages are building the per-site caches, fitting the three local trees, calibrating on validation data, freezing policies, scoring and verifying all held-out rows, and rebuilding the dashboard. The previous optimization experiment is optional for training. Keep the node-local refinement caches, weights, CSVs and output files private. See THREAT_MODEL.md for the lab boundaries.

## Full-data optimization

[Compare all eight variants](federated_artifacts/full/optimization/comparison.md) or [open the interactive dashboard](federated_artifacts/full/dashboard.html). Bank and Campus improved over shared FedAvg. The IoT candidate failed on the test set. Read [the findings](OPTIMIZATION.md) before using these checkpoints.

To reproduce after a full baseline run, keep the prepared data, archived model versions and original full configuration. Archive the previous optimization directory separately, then run the following from the project root.

~~~powershell
.\.venv-gpu\Scripts\python.exe optimize_laptop.py
~~~

This runs the comparisons in one process on CUDA, freezes validation choices, scores the test data, verifies the saved checkpoints, checks IoT input repetitions and rebuilds the comparison and dashboard. To verify the existing run without training, use .venv-gpu/Scripts/python.exe tools/verify_optimization.py.

## Full-data GPU run

Open the [full-data dashboard](federated_artifacts/full/dashboard.html), [test comparison](federated_artifacts/full/results/comparison.md), [split audit](federated_artifacts/full/split_audit.json) or [per-node class counts](federated_artifacts/full/data_report.json). The [full run report](FULL_RUN.md) describes coverage and limitations.

Run from the project root in PowerShell. The command reads every row of the three original NetFlow CSVs and uses the RTX 3050 for local training and scoring. Use the GPU setup instructions below on a new laptop. Keep the CSVs in each node's data/raw directory.

~~~powershell
.\.venv-gpu\Scripts\python.exe train_full.py --cache E:/projectDGX-full
~~~

The runner preserves completed results. To repeat in the same project, first archive the current federated_artifacts/full directory under a new name. For the same CSVs and preparation code, the scan cache is reusable. Use a new empty cache directory for changed datasets or preprocessing rules. The full pipeline uses roughly 11.3 GB of persistent cache space and extra temporary space during shuffling. Keep this directory private. The cache contains the local features and labels for each site. Do not upload it.

For a training-only rerun with the same prepared inputs, copy config.yaml, data_report.json and global_scaler.json from the archived run into a fresh federated_artifacts/full folder, keep the same cache paths and pass --prepared. To verify an existing run without retraining, run tools/verify_full.py in the GPU environment. The full dashboard and registry are generated separately from the pilot. The full workflow runs the standalone and Flower FedAvg comparisons. The noise, FedProx and protected aggregation demonstrations below belong to the sampled pilot.

## Sampled pilot results

Open [the offline pilot dashboard](federated_artifacts/pilot/dashboard.html) in a browser. Select the test metric, switch between Flower runs, and move the round slider for individual client weights and validation scores. The report is a snapshot. Rebuild it after training.

[Verified GPU comparison](federated_artifacts/laptop/20261218-194928-847164/results/comparison.md) and [per-round device logs](federated_artifacts/laptop/20261218-194928-847164/logs/round_metrics.jsonl) cover the sampled 10-round CUDA run. The dashboard above documents the original CPU pilot.

## Repeat the sampled laptop pilot

The prepared Bank, Campus and IoT pilot arrays are already on this laptop. From the project root, run the following PowerShell command.

~~~powershell
.\.venv-gpu\Scripts\python.exe train_laptop.py
~~~

This runs the compatibility and overlap checks, trains standalone models and a three-client Flower model, then evaluates all four models locally. The default is 10 rounds with two local epochs each. Use --rounds 1 for a quick check or --seed 43 to change the training seed while keeping the data split fixed. Each invocation creates a new timestamped directory under federated_artifacts/laptop. Open results/comparison.md in that directory. The original pilot dashboard remains unchanged.

The laptop runner defaults to CUDA. It switches to .venv-gpu when present, including when launched with the previous .venv command. It checks CUDA with a matrix multiplication before training and stops if that fails. To use the original CPU environment explicitly, add --cpu. Flower traffic stays on loopback. Data preparation, metrics, and central aggregation still use the CPU.

Check the device field in results/standalone.json and logs/round_metrics.jsonl to see where each client's model trained. Results are specific to each run. GPU and CPU metrics can differ with the same seed.

### Set up a fresh GPU environment on Windows

The following commands target this laptop's NVIDIA driver and Python 3.13. The CUDA libraries are large. No separate system CUDA Toolkit installation was used.

~~~powershell
uv venv .venv-gpu --python 3.13
uv pip install --python .venv-gpu/Scripts/python.exe torch==2.16.0+cu132 --index-url https://download.pytorch.org/whl/cu132
uv pip install --python .venv-gpu/Scripts/python.exe -r requirements.txt
~~~

For a new checkout or the ZIP, place the three CSVs as described below, then run .venv-gpu/Scripts/python.exe run_pilot.py once to create the pilot arrays. Skip that step if the prepared arrays already exist.

## Reproduce the original CPU pilot

Run from this directory. The Windows pilot uses Python 3.13, PyTorch CPU and Flower 1.46. Use the three existing NF-*.csv files under each node's data/raw folder. Each folder should contain one matching file. On a fresh machine with uv, use the following PowerShell commands.

~~~powershell
uv venv .venv --python 3.13
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe run_pilot.py
~~~

The exact Windows CPU environment is listed in requirements-windows-cpu.lock. For a repeat run, archive federated_artifacts/pilot first. Archive each node's pilot directory too if you want to preserve its generated data. The runner refreshes pilot.yaml, protected.yaml and the pilot directories. Use --reuse-samples to reuse existing pilot/flows.csv files. The original node artifacts stay in their own directories.

## How to interpret the experiment

1. The sampler visits every row of the supplied CSVs and uses deterministic reservoir sampling with a cap of 6,000 per raw Attack label. Counts before and after sampling appear in each pilot/sampling.json. The exported labels are single-line fields without commas.
2. All three nodes use the same preprocessing script. It drops identifiers, maps attack names to ten shared classes, replaces missing and nonfinite numeric values with zero, applies signed log in float64, then converts to float32. It removes duplicate feature-label pairs and drops classes with under 20 examples. The grouped split hashes the 39 features without the label, targeting 70/15/15 percent train/validation/test. This keeps conflicting labels for identical inputs together. It cannot establish independence between related flows from the same session.
3. Local training for three epochs produces fresh compatibility checkpoints. The checker validates the schema, strict model loading and split formats. Training-only scaler summaries give one common transform. The split audit checks exact repeated vectors after global scaling. In the pilot, if float32 scaling merges different vectors, the audit removes colliding rows from later splits in train, validation, test order. Only the globally scaled copies are changed. The audit records the resulting counts. These are local research utilities with access to the three node folders.
4. The comparison starts from the same seeded model on every node. Standalone uses 20 epochs of AdamW. Flower uses 10 rounds of 2 local epochs and resets AdamW on each client each round. The server weights updates by actual local training counts. Validation metrics are logged each round. The final round is fixed in advance. Macro-F1 averages over classes present in that client's evaluation labels.
5. The research simulation compares FedAvg and FedProx (mu 0.01) with matching seeds. Separate runs add independent Gaussian noise with standard deviation 0.1 to IoT weights after local training. The filter rejects changes with L2 norm above three times the median, then reweights the survivors by training count. Scores and decisions appear in results/research.json. The filter needs visible updates and runs separately from masking. Simulated FedAvg can differ slightly from Flower due to floating-point aggregation order.
6. Cross-node and locally unseen class comparisons are offline research on one machine. They do not establish zero-day detection. The per-label cap changes prevalence. Do not extrapolate the pilot false positive rate to live traffic.

## Local registry and diagnostics

- Run python dashboard/build.py --config pilot.yaml inside the environment to import completed runs into federated_artifacts/pilot/registry.sqlite and refresh dashboard.html. SQLite stores checkpoint bytes and SHA-256 digests, participant metadata, and one audit entry per fit and evaluation. The run ID hashes the event history. Registration checks all three participants each round.
- Inspect logs/round_metrics.jsonl, logs/run_summary.json and results/comparison.md under the pilot folder. Byte counts cover fit tensors only. Full confusion matrices and support are in results/eval_matrix.json.
- The protected demo uses a fresh local certificate and one-time masks. Repeat with python tools/provision.py followed by python experiments/run_flower_local.py --config protected.yaml and rebuild the dashboard.
- [Security assumptions](THREAT_MODEL.md) describe the boundaries of this demonstration.
