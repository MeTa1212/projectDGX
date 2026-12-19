# External validation on NF-BoT-IoT-v2

The original clients used UNSW-NB15, CSE-CIC-IDS2018 and ToN-IoT. This test uses a fourth source, [NF-BoT-IoT-v2 from the University of Queensland](https://rdm.uq.edu.au/files/b97fa3c0-ef9c-11ed-8007-832d3bc76ba8). Both the tenth-round FedAvg network and the IoT classifier with its saved calibration were frozen before scoring. No training or threshold adjustment uses BoT-IoT.

## Results

Neither model transferred reliably to this capture. The IoT classifier flagged just 8,763 of 36,138,056 attacks on previously unseen inputs. Its low false alarm rate came with almost no detection. Keep this result as a baseline and use separate data to develop any changes.

| Inputs | Model | Detection | False alarm rate | Missed attacks | False alarms |
|---|---|---:|---:|---:|---:|
| Previously unseen | FedAvg | 1.750% | 21.39% | 35,505,817 | 18,834 |
| Previously unseen | IoT local trees | 0.024% | 0.89% | 36,129,293 | 784 |
| All | FedAvg | 5.074% | 28.76% | 35,719,197 | 38,835 |
| All | IoT local trees | 0.028% | 0.70% | 37,617,751 | 947 |

The overlap check excluded 1,537,372 flows, leaving 36,226,125. On this subset FedAvg flagged 341 of 1,309 theft flows and the local model flagged five. A separate check of the first 50,000 rows reproduced the training transform exactly. The local model labeled 49,984 of those rows benign, including many attacks.

## Reproduce the run

Save the original UQ ZIP as `federated_artifacts/bot.zip`. Use the local CUDA environment with the full run, refinement checkpoints and all nine mapped splits available at the paths in `federated_artifacts/full/config.yaml`. The evaluator reads directly from the archive and requires a new output filename. Preserve any existing report before rerunning.

```powershell
.\.venv-gpu\Scripts\python.exe evaluate_bot.py federated_artifacts/bot.zip federated_artifacts/full/bot_report.json
.\.venv-gpu\Scripts\python.exe dashboard/build.py --config federated_artifacts/full/config.yaml
```

The [dashboard](federated_artifacts/full/dashboard.html) defaults to previously unseen inputs for this comparison. The [JSON report](federated_artifacts/full/bot_report.json) records file hashes, source label counts and both confusion matrices for each view.

## What the results measure

- The archive contains 37,763,497 flows. The CSV and feature dictionary passed the archive manifest checks. The feature dictionary also matched the Bank dataset byte for byte. The evaluator checks the [published class counts](https://staff.itee.uq.edu.au/marius/NIDS_datasets/) and binary labels.
- Each flow counts once, including repeats. The unseen subset excludes any matching 64-bit BLAKE2b fingerprint of the 39 scaled float32 features from any prior training, validation or test split. Signed zeros are normalized. A hash collision could exclude a novel flow. This check cannot establish that individual devices or sessions are independent.
- DoS and DDoS map to DoS_DDoS. Reconnaissance maps to Recon. Theft has no canonical class, so detection counts any alert on a theft flow as a hit. Classification scores omit those flows. Macro-F1 averages over the three true classes present after mapping.
- The capture is over 99% attacks. Always alarming would give over 99% binary accuracy. Assess detection together with false alarms and class recall. A separate benchmark cannot establish live performance.
