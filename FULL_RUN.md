# Full-data GPU experiment

The laptop completed 10 Flower rounds with Bank, Campus and IoT. Each round used all 24,511,796 training rows once. The global model flagged fewer attacks than the standalone model at every site. Bank saw the largest drop. Keep this checkpoint for research and comparison.

## Held-out results

| Site | Standalone macro-F1 | FedAvg macro-F1 | Standalone attack detection | FedAvg attack detection | FedAvg false positive rate |
|---|---:|---:|---:|---:|---:|
| Bank | 44.03% | 20.04% | 99.76% | 4.64% | 0.38% |
| Campus | 71.62% | 52.03% | 95.26% | 87.15% | 0.06% |
| IoT | 58.74% | 63.54% | 96.80% | 66.31% | 0.91% |

Attack detection counts any non-benign prediction on an attack. Macro-F1 averages the F1 scores for the classes present in each site's test set.

- Bank recorded 649 alerts among 13,999 attacks. Benign flows dominated this test set, so the global accuracy of 94.68% gives a misleading impression of performance. Exact Exploit, Recon and Backdoor recall was zero.
- Campus recorded 258,389 alerts among 296,486 attacks. Botnet recall fell from 100% to 0.61%.
- IoT recorded 743,798 alerts among 1,121,620 attacks. The global model reduced the false positive rate from 93.02% to 0.91% and improved macro-F1 by 4.80 percentage points. It also missed more attacks. MITM/Ransomware recall fell from 42.58% to 20.73%.

See [per-class recall and cross-node results](federated_artifacts/full/results/comparison.md) and [the dashboard](federated_artifacts/full/dashboard.html).

## Data accounting

| Site | Source | Training | Validation | Test | Excluded after scaling |
|---|---:|---:|---:|---:|---:|
| Bank | 1,986,745 | 1,368,042 | 336,753 | 281,950 | 0 |
| Campus | 17,129,715 | 11,943,962 | 2,584,821 | 2,585,197 | 15,735 |
| IoT | 16,940,496 | 11,199,792 | 1,329,307 | 4,389,136 | 22,261 |
| Total | 36,056,956 | 24,511,796 | 4,250,881 | 7,256,283 | 37,996 |

The scan covered all three NetFlow CSVs with no class caps, synthetic records or random subsampling. It retained repeats within a split. Raw counts therefore exceed the number of distinct inputs. The 24.5 million training records represent 8,172,030 distinct feature fingerprints.

Each node selected the same 39 numeric features, applied signed log in float64 and converted to float32. A deterministic hash of the inputs without the label assigned matching vectors to the same split across sites. The 70/15/15 targets are approximate because large groups stay together. Shared standardization used only training statistics. To prevent overlap after float32 rounding, the pipeline excluded 12,158 validation and 25,838 test rows matching earlier splits. A separate scan found no repeated model-input fingerprints across the resulting splits. This test does not establish independence between related sessions.

## Training and verification

- NVIDIA RTX 3050 6GB laptop GPU, PyTorch 2.16.0+cu132, seed 42, 39 inputs, 10 outputs, three hidden layers of 256, 128 and 64 units, dropout 0.2.
- Memory-mapped training blocks of up to 131,072 rows, mini-batches of 16,384 and evaluation batches of 32,768. Training uses weighted cross-entropy and AdamW with learning rate 0.001 and weight decay 0.0001.
- Standalone models each trained for 10 epochs. Flower used one epoch per client per round, reset AdamW each round and weighted updates by training examples. Bank contributed 5.58%, Campus 48.73% and IoT 45.69%. The final round was fixed in advance.
- The Flower server reported 116 seconds including client startup and validation. This excludes preprocessing, standalone training and final testing. All 30 client updates ran on CUDA with zero recorded failures. Eleven stored model versions including initialization matched the SQLite registry.
- The earlier sampled run used different data proportions, deduplication and training settings. Its scores are separate experiments. FedProx, noise filtering and masked aggregation were tested on the sampled pilot only. The full run used ordinary FedAvg over loopback.

## Recommended follow-up

Use a separate validation experiment to compare client-specific fine-tuning and alternate weighting against the current baseline. Track attack detection and false positives together. Give particular attention to Bank's small aggregation share and to the large repeated IoT groups. Reserve an independent evaluation set before making deployment claims.
