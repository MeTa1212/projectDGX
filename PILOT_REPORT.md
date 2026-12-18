# Pilot report | Federated cybersecurity threat detection

The three clients trained together on sampled real traffic on a Windows laptop using CPU. The final global model underperformed all three standalone baselines. Keep the current model in research use.

## Evidence by roadmap milestone

| Milestone | Demonstrated locally | Evidence under federated_artifacts/pilot |
|---|---|---|
| M1 | 39 ordered inputs, 10 class indices, 256/128/64 MLP with dropout 0.2, strict loading, shared scaling and disjoint feature splits | compat_report.json, global_scaler.json, split_audit.json |
| M2–M4 | Three Flower processes and a server, 10 fit and validation rounds, fresh seed 42 initialization, sample-count weighted aggregation | logs/round_metrics.jsonl and checkpoints |
| M5 | Matched training epochs, held-out comparisons, false positive rates, class recall, confusion matrices and cross-site transfer | results/comparison.md and results/eval_matrix.json |
| M6 | Controlled in-process FedAvg, FedProx and median-norm filter experiments with and without noisy updates | results/research.json |
| M7 | Three additional protected rounds, local SQLite model registry, audit history and offline dashboard | protected, registry.sqlite and dashboard.html |

## Data and evaluation

The sampler scanned 36,056,956 CSV records and retained up to 6,000 per original label before preprocessing. Each node used the same label mapping and numeric conversion. Exact feature duplicates with conflicting labels stayed in one split. Three Campus test rows that matched training inputs after scaling were removed. There are zero shared exact input vectors between the final splits. Correlated traffic may still occur across splits.

| Site | Train | Validation | Test | Standalone macro-F1 | Flower macro-F1 |
|---|---:|---:|---:|---:|---:|
| Bank | 13,896 | 2,958 | 3,041 | 0.6106 | 0.1373 |
| Campus | 21,720 | 4,647 | 4,657 | 0.7749 | 0.6727 |
| IoT | 18,939 | 4,061 | 4,116 | 0.6346 | 0.1981 |

The Flower model missed all 1,887 Bank Exploit examples and all 663 Campus Infiltration examples. IoT MITM/Ransomware recall fell from 45.84% to 2.03%. Campus false positive rate improved from 56.59% to 1.57%, alongside much lower Infiltration recall. Differences in attack coverage are substantial. Bank is the only client with Exploit examples, Campus is the only one with Infiltration, and IoT is the only one with MITM/Ransomware. These results describe one seed and one capped sample. The earlier IoT model used a different training and test population.

## Remaining validation

Run larger trials locally with multiple seeds, fixed training budgets, and validation-based choices of client adaptation and aggregation settings. Reserve a new independent test set for any model developed after inspecting this pilot. Check per-class detection and false positives before operational use. The protected pilot uses one trusted host and a trusted masking setup. See THREAT_MODEL.md for limitations and controls needed for a multi-site deployment.
## Controlled simulations

| Method | Bank macro-F1 | Campus macro-F1 | IoT macro-F1 |
|---|---:|---:|---:|
| FedAvg | 0.1384 | 0.6702 | 0.1985 |
| FedProx, mu 0.01 | 0.1928 | 0.6751 | 0.2913 |
| Filter with clean updates | 0.1384 | 0.6702 | 0.1985 |
| FedAvg with IoT noise | 0.1882 | 0.6016 | 0.3858 |
| Filter with IoT noise | 0.1318 | 0.6179 | 0.0308 |

FedProx improved all three scores relative to the in-process FedAvg reference in this trial. The filter excluded all ten noisy IoT updates and zero clean updates. Removing an entire client every round severely reduced IoT utility. A single noise pattern and seed give insufficient evidence for a general robustness claim.

## Verification

Fifteen model versions were verified against the registry, including the initial model for each run. All 13 Flower rounds had three participants and zero failures. The protected and ordinary first-round weights differed by a maximum of 1.49e-8. Five unit tests passed. The offline dashboard rendered both run histories and the metric selector in Chrome.
