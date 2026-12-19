# Frozen FedAvg with local boosted classifiers

## Main finding

IoT benefited most. Across 4,389,136 IoT test flows, the new classifier raised 931,839 correct attack alerts and 2,563 false alarms. Original FedAvg raised 743,798 correct attack alerts and 29,600 false alarms. The previous personalized candidate generated 3,010,010 false alarms. The 2,993,383 repeated benign examples that caused most of those errors were retained, and the new model labeled them benign.

| Site and method | Attack detection | False-positive rate | Macro-F1 | Accuracy |
|---|---:|---:|---:|---:|
| Bank, original FedAvg | 4.64% | 0.38% | 20.04% | 94.68% |
| Bank, earlier local selection | 99.49% | 0.60% | 39.97% | 97.36% |
| Bank, local trees | 99.29% | 0.44% | 47.73% | 97.53% |
| Campus, original FedAvg | 87.15% | 0.06% | 52.03% | 98.36% |
| Campus, earlier local selection | 95.20% | 0.04% | 71.60% | 99.40% |
| Campus, local trees | 95.31% | 0.11% | 70.46% | 99.30% |
| IoT, original FedAvg | 66.31% | 0.91% | 63.54% | 88.63% |
| IoT, earlier local selection | 71.18% | 92.12% | 56.03% | 23.50% |
| IoT, local trees | 83.08% | 0.08% | 73.82% | 94.78% |

The local-tree results use the validation-calibrated policies at all sites. Attack detection counts any non-benign prediction on an attack. Macro-F1 measures exact classification across classes present at that site.

- Bank correctly classified 42.62% of DoS/DDoS flows, up from zero in the earlier personalized candidate. Backdoor recall rose from 41.67% to 83.33%. There were 432 fewer false alarms and 29 fewer detected attacks. Exploit recall fell from 91.46% to 86.45%. Of the 4,708 reconnaissance flows, 4,150 were incorrectly called DoS/DDoS. Bank remains unreliable for exact attack labels.
- Campus detected 314 additional attacks but generated 1,558 additional false alarms compared with the earlier local selection. Keep the earlier Campus model for comparisons where alarm volume and macro-F1 matter.
- IoT Web recall reached 91.60% and MITM/Ransomware recall reached 37.06%. Reconnaissance recall was just 1.86%. The strict alert rule trades off reconnaissance sensitivity against false positives.

## Duplicate sensitivity

| Site | Distinct feature-label pairs in test | Pair-weighted macro-F1 | Pair-weighted false-positive rate |
|---|---:|---:|---:|
| Bank | 35,960 | 62.79% | 3.14% |
| Campus | 1,343,514 | 71.24% | 0.06% |
| IoT | 372,996 | 67.50% | 2.71% |

Each distinct feature-label pair contributes once in this table. The primary flow metrics count all rows. Heavy repetition makes IoT's per-flow false-positive rate especially sensitive to a single input. The pair-weighted Bank false-positive rate exceeded the experimental 3% validation limit on test data.

## Evaluate a new labeled capture

For the separate UQ BoT-IoT benchmark, follow the [external validation instructions](EXTERNAL.md). That evaluator also checks for inputs shared with previous experiments.

From the project root with the trained full run and GPU environment available, run the following PowerShell command. Replace `iot` with `bank` or `campus` for the corresponding local model.

```powershell
.\.venv-gpu\Scripts\python.exe evaluate_csv.py iot new_capture.csv federated_artifacts/full/iot_capture.json
```

Supply the 39 raw [NetFlow features](shared/feature_schema.json) and an `Attack` column with canonical class names or dataset names recognized by the training label mapper. Check the mapping for new data sources. Binary `Label` alone is insufficient. Unknown attack names stop evaluation. As in prediction, invalid numeric values become zero.

The command streams rows once through both frozen models. The JSON report includes model and policy hashes, per-flow metrics, false alarms, missed attacks and confusion matrices (true classes in rows). It refuses to overwrite an existing report. Rates with no applicable examples are null. The command cannot verify capture independence. Keep pilot runs separate and use a new time period or devices excluded from training, calibration and prior testing for an independent assessment.

## Training and calibration

The shared network was frozen at the original tenth Flower round. Each client added the ten raw output scores to its 39 scaled features. It trained a separate local GPU XGBoost classifier with 120 rounds and depth 8. This is a local extension of a shared federated model. There was no additional cross-client aggregation or exchange of local trees.

All 24,511,796 training rows contributed to local caches. The implementation grouped exact feature-label repeats, checked equality and retained the number of occurrences. A pair with count n receives mass min(n,64) raised to the power 0.25. Training then downweights common classes by dividing by their total mass raised to 0.60 and normalizes mean weight to one. The three caches contained 167,663 Bank pairs, 6,278,632 Campus pairs and 1,731,449 IoT pairs. Each local classifier can predict only labels observed in its own training set. It cannot directly assign an absent attack class.

Validation used a 1% per-flow and 3% per-pair false-positive ceiling. The offset search weighed macro-F1 at 75% and attack detection at 25%, scored 65% by flow and 35% by distinct pair, with a small penalty for large offsets. If one raw class contributes over half of all false alarms and exceeds 1% of benign validation flows on its own, the shared network must also flag an attack before that raw decision can raise an alert. Only IoT Recon triggered the rule. The implementation does not check for or hard-code a specific test input.

The offset search used validation data only. Policy hashes were recorded before scoring. A second inference pass over all 7,256,283 uncompressed test rows reproduced the counts and confusion matrices exactly. Earlier experiments exposed the same test set and its failure patterns. These are exploratory comparisons. Validate against genuinely new traffic, including new devices and time periods, before drawing operational conclusions.

[Detailed test metrics](federated_artifacts/full/refinement/test.json) · [Verification](federated_artifacts/full/refinement/verified.json) · [Dashboard](federated_artifacts/full/dashboard.html)
