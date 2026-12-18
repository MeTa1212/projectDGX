# Improving detection across three clients

## What worked

Use the local Bank and Campus models as research candidates when comparing with a shared FedAvg model. Keep the original IoT baseline for further work. None of the results establishes readiness for live traffic.

| Site | Original FedAvg detection | Validation-selected detection | False alarms before and after | Macro-F1 before and after |
|---|---:|---:|---|---|
| Bank | 4.64% | 99.49% | 0.38% to 0.60% | 20.04% to 39.97% |
| Campus | 87.15% | 95.20% | 0.06% to 0.04% | 52.03% to 71.60% |
| IoT | 66.31% | 71.18% | 0.91% to 92.12% | 63.54% to 56.03% |

- **Bank** detected 13,928 of 13,999 attacks, up from 649. Its 1,599 false alarms were 572 more than FedAvg. It correctly named 91.46% of Exploit examples, but zero DoS/DDoS examples and only 6.50% of Recon examples. A generic alert can still carry the wrong class. The standalone Bank benchmark remains stronger at 99.76% detection and 44.03% macro-F1.
- **Campus** caught 23,873 additional attacks and generated 412 fewer false alarms. Botnet recall rose from 0.61% to 99.98%. Infiltration recall remains low at 9.56%. Performance is close to standalone, which recorded 95.26% detection and 71.62% macro-F1.
- **IoT** failed the false-alarm check. Validation FPR was 0.68%, but test FPR reached 92.12%. One identical feature vector appeared 2,993,383 times among 3,267,516 benign test rows. The selected model called it Recon on every occurrence. FedAvg called it benign. Those repeats account for 99.45% of the candidate's 3,010,010 false positives. Exact input grouping kept the vector out of training and validation. Do not promote this candidate or remove these rows to improve the reported score.

## How the comparison works

The laptop used the same 24,511,796 training rows, 4,250,881 validation rows and 7,256,283 test rows as the full baseline. All variants use 10 rounds with one local epoch each. The controlled runs use one process with the same three local PyTorch clients and CUDA batch loader. Only the original FedAvg baseline ran through Flower.

1. Standard FedAvg gave Bank 5.58% of the weight. Equal weighting gave each client a third. The resulting single global model improved Bank detection only to 13.70%.
2. FedProx added a squared-distance penalty to local training with mu 0.01 while preserving sample weighting. The shared FedProx model detected 3.03% of Bank attacks. This coefficient did not solve the Bank problem.
3. Personalization retained each site's tenth local update before aggregation. This gives nine shared rounds followed by one local epoch. The FedAvg update was replayed from its ninth checkpoint. Re-averaging reproduced the original final weights within 1.2e-7. Equal weighting followed by local adaptation accounted for most of Bank's improvement.
4. For each site, six model choices were evaluated with 129 offsets from -16 to +16 in 0.25 steps. The offset adjusts the benign class logit. Positive values reduce alerts. The 1% validation false-positive ceiling was an experimental assumption. Among eligible candidates the code maximizes the harmonic mean of attack detection and macro-F1, breaking ties by lower FPR then smaller absolute offset. Decisions were saved before test scoring. The offset is embedded in the output bias. Do not apply it again.

See [complete comparison](federated_artifacts/full/optimization/comparison.md), [frozen decisions](federated_artifacts/full/optimization/selected/decisions.json) and [IoT diagnostic](federated_artifacts/full/optimization/iot_diagnostic.json). The Bank and Campus candidate checkpoints are under federated_artifacts/full/optimization/selected. The original global model remains at federated_artifacts/full/checkpoints/global_latest.pt. All require the original full-data feature order, signed-log transform and global scaler.

## Limits and next experiment

The baseline test results were already known before these experiments. Recommending the original IoT model after seeing this failure is a retrospective decision. The table preserves the failed result. A fresh independent test set is necessary to assess any combined policy. Compare multiple seeds, evaluate by traffic period or device when those identifiers are available, and report both per-flow and per-distinct-input results to show the influence of repeated traffic.
