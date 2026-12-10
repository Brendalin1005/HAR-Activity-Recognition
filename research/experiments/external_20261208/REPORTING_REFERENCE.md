# Dec 8 phone evaluation: verified reporting reference (Dec 9, 2026)

This document reconciles session-level accuracy with pooled model results. It is derived directly from [per_seed.csv](per_seed.csv) (Git blob `cbd9e81eb3f8a736cc554b0116a766eac670cc54`), not a new inference run. [Original protocol and quality notes](README.md) remain authoritative. PR #1 preserves the underlying evaluator and metrics.

## Key result

Each of the four recordings has at least one model exceeding 93% center-label accuracy. This does NOT mean one fixed model achieves >90% on all four recordings, or that every activity has >90% recall. Selecting the winner after observing each session is exploratory, not a deployable classifier.

| Session | Center / strict windows | Best center-label model | Accuracy | Macro-F1 |
|---|---:|---|---:|---:|
| Normal_except_stairs | 115 / 89 | V18-Clean-CNN-s1 | 99.1% | 99.3% |
| Normal_stairs | 62 / 45 | V22-Mixed-Hybrid-CNN-s2 | 93.5% | 93.9% |
| Pocket_except_stairs | 116 / 93 | V18-Clean-CNN-s1 | 98.3% | 98.9% |
| Pocket_stairs | 62 / 45 | V22-Mixed-Hybrid-CNN-s2 | 100.0% | 100.0% |

The center-label analysis approximates the dashboard's session-level scoring; the original dashboard display has not been independently recovered or verified. Strict scoring additionally excludes transition windows and windows starting before 10 seconds. Strict scoring does not remove quality-warning segments. Only waist/nonstairs was warning-free; all four recordings are from one participant, with overlapping windows.

## All deployed checkpoints

Each cell is accuracy (%) on one session. No seed averaging. Model IDs below are exact checkpoint identifiers from the recorded predictions.

### center_label

| Model | Waist nonstairs | Waist stairs | Pocket nonstairs | Pocket stairs |
|---|---:|---:|---:|---:|
| CNN-100k | 80.0 | 41.9 | 56.9 | 32.3 |
| LSTM-100k | 80.0 | 64.5 | 36.2 | 38.7 |
| V18-Clean-CNN-s0 | 94.8 | 48.4 | 95.7 | 27.4 |
| V18-Clean-CNN-s1 | 99.1 | 61.3 | 98.3 | 38.7 |
| V18-Clean-CNN-s2 | 97.4 | 45.2 | 78.4 | 25.8 |
| V21-Clean-Hybrid-CNN-s0 | 98.3 | 24.2 | 78.4 | 24.2 |
| V21-Clean-Hybrid-CNN-s1 | 99.1 | 24.2 | 76.7 | 24.2 |
| V21-Clean-Hybrid-CNN-s2 | 98.3 | 33.9 | 76.7 | 25.8 |
| V22-Mixed-Rotation-CNN-s0 | 96.5 | 62.9 | 97.4 | 64.5 |
| V22-Mixed-Rotation-CNN-s1 | 98.3 | 79.0 | 77.6 | 74.2 |
| V22-Mixed-Rotation-CNN-s2 | 93.0 | 61.3 | 56.9 | 59.7 |
| V22-Mixed-Hybrid-CNN-s0 | 79.1 | 79.0 | 76.7 | 67.7 |
| V22-Mixed-Hybrid-CNN-s1 | 79.1 | 69.4 | 71.6 | 80.6 |
| V22-Mixed-Hybrid-CNN-s2 | 86.1 | 93.5 | 70.7 | 100.0 |

### strict_no_calibration

| Model | Waist nonstairs | Waist stairs | Pocket nonstairs | Pocket stairs |
|---|---:|---:|---:|---:|
| CNN-100k | 77.5 | 28.9 | 54.8 | 20.0 |
| LSTM-100k | 75.3 | 62.2 | 31.2 | 26.7 |
| V18-Clean-CNN-s0 | 94.4 | 37.8 | 97.8 | 13.3 |
| V18-Clean-CNN-s1 | 100.0 | 53.3 | 100.0 | 28.9 |
| V18-Clean-CNN-s2 | 97.8 | 35.6 | 78.5 | 13.3 |
| V21-Clean-Hybrid-CNN-s0 | 100.0 | 11.1 | 78.5 | 11.1 |
| V21-Clean-Hybrid-CNN-s1 | 100.0 | 11.1 | 75.3 | 11.1 |
| V21-Clean-Hybrid-CNN-s2 | 100.0 | 24.4 | 76.3 | 11.1 |
| V22-Mixed-Rotation-CNN-s0 | 97.8 | 60.0 | 98.9 | 57.8 |
| V22-Mixed-Rotation-CNN-s1 | 100.0 | 80.0 | 78.5 | 68.9 |
| V22-Mixed-Rotation-CNN-s2 | 92.1 | 57.8 | 54.8 | 51.1 |
| V22-Mixed-Hybrid-CNN-s0 | 77.5 | 82.2 | 77.4 | 62.2 |
| V22-Mixed-Hybrid-CNN-s1 | 77.5 | 66.7 | 71.0 | 73.3 |
| V22-Mixed-Hybrid-CNN-s2 | 84.3 | 93.3 | 67.7 | 100.0 |

## Fixed-checkpoint performance (strict)

| Model | Waist accuracy | Waist F1 | Pocket accuracy | Pocket F1 | Pooled accuracy | Pooled F1 |
|---|---:|---:|---:|---:|---:|---:|
| CNN-100k | 61.2 | 60.8 | 43.5 | 35.8 | 52.2 | 50.3 |
| LSTM-100k | 70.9 | 69.3 | 29.7 | 27.6 | 50.0 | 48.7 |
| V18-Clean-CNN-s0 | 75.4 | 70.7 | 70.3 | 60.4 | 72.8 | 66.7 |
| V18-Clean-CNN-s1 | 84.3 | 78.2 | 76.8 | 70.1 | 80.5 | 74.7 |
| V18-Clean-CNN-s2 | 76.9 | 72.1 | 57.2 | 39.2 | 66.9 | 58.6 |
| V21-Clean-Hybrid-CNN-s0 | 70.1 | 59.6 | 56.5 | 37.5 | 63.2 | 50.5 |
| V21-Clean-Hybrid-CNN-s1 | 70.1 | 59.6 | 54.3 | 35.9 | 62.1 | 49.7 |
| V21-Clean-Hybrid-CNN-s2 | 74.6 | 67.9 | 55.1 | 38.2 | 64.7 | 53.5 |
| V22-Mixed-Rotation-CNN-s0 | 85.1 | 84.1 | 85.5 | 84.7 | 85.3 | 84.5 |
| V22-Mixed-Rotation-CNN-s1 | 93.3 | 93.2 | 75.4 | 67.3 | 84.2 | 82.4 |
| V22-Mixed-Rotation-CNN-s2 | 80.6 | 78.6 | 53.6 | 40.2 | 66.9 | 62.0 |
| V22-Mixed-Hybrid-CNN-s0 | 79.1 | 79.6 | 72.5 | 70.4 | 75.7 | 75.6 |
| V22-Mixed-Hybrid-CNN-s1 | 73.9 | 73.6 | 71.7 | 68.0 | 72.8 | 71.1 |
| V22-Mixed-Hybrid-CNN-s2 | 87.3 | 87.7 | 78.3 | 70.9 | 82.7 | 81.0 |

### Strict per-activity recall: Normal_except_stairs

Percentages; — means no ground-truth support, not zero recall.

| Model | Walk | Up | Down | Sit | Stand | Lie |
|---|---:|---:|---:|---:|---:|---:|
| CNN-100k | 25.9 | — | — | 100.0 | 100.0 | 100.0 |
| LSTM-100k | 18.5 | — | — | 100.0 | 100.0 | 100.0 |
| V18-Clean-CNN-s0 | 81.5 | — | — | 100.0 | 100.0 | 100.0 |
| V18-Clean-CNN-s1 | 100.0 | — | — | 100.0 | 100.0 | 100.0 |
| V18-Clean-CNN-s2 | 92.6 | — | — | 100.0 | 100.0 | 100.0 |
| V21-Clean-Hybrid-CNN-s0 | 100.0 | — | — | 100.0 | 100.0 | 100.0 |
| V21-Clean-Hybrid-CNN-s1 | 100.0 | — | — | 100.0 | 100.0 | 100.0 |
| V21-Clean-Hybrid-CNN-s2 | 100.0 | — | — | 100.0 | 100.0 | 100.0 |
| V22-Mixed-Rotation-CNN-s0 | 92.6 | — | — | 100.0 | 100.0 | 100.0 |
| V22-Mixed-Rotation-CNN-s1 | 100.0 | — | — | 100.0 | 100.0 | 100.0 |
| V22-Mixed-Rotation-CNN-s2 | 74.1 | — | — | 100.0 | 100.0 | 100.0 |
| V22-Mixed-Hybrid-CNN-s0 | 25.9 | — | — | 100.0 | 100.0 | 100.0 |
| V22-Mixed-Hybrid-CNN-s1 | 25.9 | — | — | 100.0 | 100.0 | 100.0 |
| V22-Mixed-Hybrid-CNN-s2 | 48.1 | — | — | 100.0 | 100.0 | 100.0 |

### Strict per-activity recall: Normal_stairs

Percentages; — means no ground-truth support, not zero recall.

| Model | Walk | Up | Down | Sit | Stand | Lie |
|---|---:|---:|---:|---:|---:|---:|
| CNN-100k | — | 5.0 | 35.0 | — | 100.0 | — |
| LSTM-100k | — | 35.0 | 80.0 | — | 100.0 | — |
| V18-Clean-CNN-s0 | — | 0.0 | 60.0 | — | 100.0 | — |
| V18-Clean-CNN-s1 | — | 0.0 | 95.0 | — | 100.0 | — |
| V18-Clean-CNN-s2 | — | 0.0 | 55.0 | — | 100.0 | — |
| V21-Clean-Hybrid-CNN-s0 | — | 0.0 | 0.0 | — | 100.0 | — |
| V21-Clean-Hybrid-CNN-s1 | — | 0.0 | 0.0 | — | 100.0 | — |
| V21-Clean-Hybrid-CNN-s2 | — | 0.0 | 30.0 | — | 100.0 | — |
| V22-Mixed-Rotation-CNN-s0 | — | 75.0 | 35.0 | — | 100.0 | — |
| V22-Mixed-Rotation-CNN-s1 | — | 90.0 | 65.0 | — | 100.0 | — |
| V22-Mixed-Rotation-CNN-s2 | — | 30.0 | 75.0 | — | 100.0 | — |
| V22-Mixed-Hybrid-CNN-s0 | — | 90.0 | 70.0 | — | 100.0 | — |
| V22-Mixed-Hybrid-CNN-s1 | — | 85.0 | 40.0 | — | 100.0 | — |
| V22-Mixed-Hybrid-CNN-s2 | — | 100.0 | 85.0 | — | 100.0 | — |

### Strict per-activity recall: Pocket_except_stairs

Percentages; — means no ground-truth support, not zero recall.

| Model | Walk | Up | Down | Sit | Stand | Lie |
|---|---:|---:|---:|---:|---:|---:|
| CNN-100k | 21.4 | — | — | 0.0 | 100.0 | 100.0 |
| LSTM-100k | 14.3 | — | — | 0.0 | 20.0 | 100.0 |
| V18-Clean-CNN-s0 | 92.9 | — | — | 100.0 | 100.0 | 100.0 |
| V18-Clean-CNN-s1 | 100.0 | — | — | 100.0 | 100.0 | 100.0 |
| V18-Clean-CNN-s2 | 100.0 | — | — | 0.0 | 100.0 | 100.0 |
| V21-Clean-Hybrid-CNN-s0 | 100.0 | — | — | 0.0 | 100.0 | 100.0 |
| V21-Clean-Hybrid-CNN-s1 | 89.3 | — | — | 0.0 | 100.0 | 100.0 |
| V21-Clean-Hybrid-CNN-s2 | 92.9 | — | — | 0.0 | 100.0 | 100.0 |
| V22-Mixed-Rotation-CNN-s0 | 96.4 | — | — | 100.0 | 100.0 | 100.0 |
| V22-Mixed-Rotation-CNN-s1 | 100.0 | — | — | 0.0 | 100.0 | 100.0 |
| V22-Mixed-Rotation-CNN-s2 | 21.4 | — | — | 0.0 | 100.0 | 100.0 |
| V22-Mixed-Hybrid-CNN-s0 | 25.0 | — | — | 100.0 | 100.0 | 100.0 |
| V22-Mixed-Hybrid-CNN-s1 | 3.6 | — | — | 100.0 | 100.0 | 100.0 |
| V22-Mixed-Hybrid-CNN-s2 | 64.3 | — | — | 0.0 | 100.0 | 100.0 |

### Strict per-activity recall: Pocket_stairs

Percentages; — means no ground-truth support, not zero recall.

| Model | Walk | Up | Down | Sit | Stand | Lie |
|---|---:|---:|---:|---:|---:|---:|
| CNN-100k | — | 10.0 | 10.0 | — | 100.0 | — |
| LSTM-100k | — | 20.0 | 15.0 | — | 100.0 | — |
| V18-Clean-CNN-s0 | — | 0.0 | 5.0 | — | 100.0 | — |
| V18-Clean-CNN-s1 | — | 0.0 | 40.0 | — | 100.0 | — |
| V18-Clean-CNN-s2 | — | 0.0 | 5.0 | — | 100.0 | — |
| V21-Clean-Hybrid-CNN-s0 | — | 0.0 | 0.0 | — | 100.0 | — |
| V21-Clean-Hybrid-CNN-s1 | — | 0.0 | 0.0 | — | 100.0 | — |
| V21-Clean-Hybrid-CNN-s2 | — | 0.0 | 0.0 | — | 100.0 | — |
| V22-Mixed-Rotation-CNN-s0 | — | 60.0 | 45.0 | — | 100.0 | — |
| V22-Mixed-Rotation-CNN-s1 | — | 60.0 | 70.0 | — | 100.0 | — |
| V22-Mixed-Rotation-CNN-s2 | — | 0.0 | 90.0 | — | 100.0 | — |
| V22-Mixed-Hybrid-CNN-s0 | — | 95.0 | 20.0 | — | 100.0 | — |
| V22-Mixed-Hybrid-CNN-s1 | — | 100.0 | 40.0 | — | 100.0 | — |
| V22-Mixed-Hybrid-CNN-s2 | — | 100.0 | 100.0 | — | 100.0 | — |

### Strict per-activity recall: waist

Percentages; — means no ground-truth support, not zero recall.

| Model | Walk | Up | Down | Sit | Stand | Lie |
|---|---:|---:|---:|---:|---:|---:|
| CNN-100k | 25.9 | 5.0 | 35.0 | 100.0 | 100.0 | 100.0 |
| LSTM-100k | 18.5 | 35.0 | 80.0 | 100.0 | 100.0 | 100.0 |
| V18-Clean-CNN-s0 | 81.5 | 0.0 | 60.0 | 100.0 | 100.0 | 100.0 |
| V18-Clean-CNN-s1 | 100.0 | 0.0 | 95.0 | 100.0 | 100.0 | 100.0 |
| V18-Clean-CNN-s2 | 92.6 | 0.0 | 55.0 | 100.0 | 100.0 | 100.0 |
| V21-Clean-Hybrid-CNN-s0 | 100.0 | 0.0 | 0.0 | 100.0 | 100.0 | 100.0 |
| V21-Clean-Hybrid-CNN-s1 | 100.0 | 0.0 | 0.0 | 100.0 | 100.0 | 100.0 |
| V21-Clean-Hybrid-CNN-s2 | 100.0 | 0.0 | 30.0 | 100.0 | 100.0 | 100.0 |
| V22-Mixed-Rotation-CNN-s0 | 92.6 | 75.0 | 35.0 | 100.0 | 100.0 | 100.0 |
| V22-Mixed-Rotation-CNN-s1 | 100.0 | 90.0 | 65.0 | 100.0 | 100.0 | 100.0 |
| V22-Mixed-Rotation-CNN-s2 | 74.1 | 30.0 | 75.0 | 100.0 | 100.0 | 100.0 |
| V22-Mixed-Hybrid-CNN-s0 | 25.9 | 90.0 | 70.0 | 100.0 | 100.0 | 100.0 |
| V22-Mixed-Hybrid-CNN-s1 | 25.9 | 85.0 | 40.0 | 100.0 | 100.0 | 100.0 |
| V22-Mixed-Hybrid-CNN-s2 | 48.1 | 100.0 | 85.0 | 100.0 | 100.0 | 100.0 |

### Strict per-activity recall: pocket

Percentages; — means no ground-truth support, not zero recall.

| Model | Walk | Up | Down | Sit | Stand | Lie |
|---|---:|---:|---:|---:|---:|---:|
| CNN-100k | 21.4 | 10.0 | 10.0 | 0.0 | 100.0 | 100.0 |
| LSTM-100k | 14.3 | 20.0 | 15.0 | 0.0 | 33.3 | 100.0 |
| V18-Clean-CNN-s0 | 92.9 | 0.0 | 5.0 | 100.0 | 100.0 | 100.0 |
| V18-Clean-CNN-s1 | 100.0 | 0.0 | 40.0 | 100.0 | 100.0 | 100.0 |
| V18-Clean-CNN-s2 | 100.0 | 0.0 | 5.0 | 0.0 | 100.0 | 100.0 |
| V21-Clean-Hybrid-CNN-s0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 100.0 |
| V21-Clean-Hybrid-CNN-s1 | 89.3 | 0.0 | 0.0 | 0.0 | 100.0 | 100.0 |
| V21-Clean-Hybrid-CNN-s2 | 92.9 | 0.0 | 0.0 | 0.0 | 100.0 | 100.0 |
| V22-Mixed-Rotation-CNN-s0 | 96.4 | 60.0 | 45.0 | 100.0 | 100.0 | 100.0 |
| V22-Mixed-Rotation-CNN-s1 | 100.0 | 60.0 | 70.0 | 0.0 | 100.0 | 100.0 |
| V22-Mixed-Rotation-CNN-s2 | 21.4 | 0.0 | 90.0 | 0.0 | 100.0 | 100.0 |
| V22-Mixed-Hybrid-CNN-s0 | 25.0 | 95.0 | 20.0 | 100.0 | 100.0 | 100.0 |
| V22-Mixed-Hybrid-CNN-s1 | 3.6 | 100.0 | 40.0 | 100.0 | 100.0 | 100.0 |
| V22-Mixed-Hybrid-CNN-s2 | 64.3 | 100.0 | 100.0 | 0.0 | 100.0 | 100.0 |

### Strict per-activity recall: all

Percentages; — means no ground-truth support, not zero recall.

| Model | Walk | Up | Down | Sit | Stand | Lie |
|---|---:|---:|---:|---:|---:|---:|
| CNN-100k | 23.6 | 7.5 | 22.5 | 48.7 | 100.0 | 100.0 |
| LSTM-100k | 16.4 | 27.5 | 47.5 | 48.7 | 66.1 | 100.0 |
| V18-Clean-CNN-s0 | 87.3 | 0.0 | 32.5 | 100.0 | 100.0 | 100.0 |
| V18-Clean-CNN-s1 | 100.0 | 0.0 | 67.5 | 100.0 | 100.0 | 100.0 |
| V18-Clean-CNN-s2 | 96.4 | 0.0 | 30.0 | 48.7 | 100.0 | 100.0 |
| V21-Clean-Hybrid-CNN-s0 | 100.0 | 0.0 | 0.0 | 48.7 | 100.0 | 100.0 |
| V21-Clean-Hybrid-CNN-s1 | 94.5 | 0.0 | 0.0 | 48.7 | 100.0 | 100.0 |
| V21-Clean-Hybrid-CNN-s2 | 96.4 | 0.0 | 15.0 | 48.7 | 100.0 | 100.0 |
| V22-Mixed-Rotation-CNN-s0 | 94.5 | 67.5 | 40.0 | 100.0 | 100.0 | 100.0 |
| V22-Mixed-Rotation-CNN-s1 | 100.0 | 75.0 | 67.5 | 48.7 | 100.0 | 100.0 |
| V22-Mixed-Rotation-CNN-s2 | 47.3 | 15.0 | 82.5 | 48.7 | 100.0 | 100.0 |
| V22-Mixed-Hybrid-CNN-s0 | 25.5 | 92.5 | 45.0 | 100.0 | 100.0 | 100.0 |
| V22-Mixed-Hybrid-CNN-s1 | 14.5 | 92.5 | 40.0 | 100.0 | 100.0 | 100.0 |
| V22-Mixed-Hybrid-CNN-s2 | 56.4 | 100.0 | 92.5 | 48.7 | 100.0 | 100.0 |

## Interpretation and presentation guidance

- V18 Clean CNN s1 is excellent on nonstairs in both placements (99.1% and 98.3% center-label accuracy; 100% on both under strict scoring). V22 Mixed Hybrid s2 is excellent on the stairs sessions (93.5% and 100% center-label accuracy; 93.3% and 100% strict). These are different fixed checkpoints evaluated on different sessions, not a combined system.
- V22 Mixed Rotation s0 has the highest pooled strict Macro-F1 (84.5%) among the 14 checkpoints; it is a development candidate, not a validated final selection. Rotation s1 has 93.2% strict waist F1 but 67.3% pocket F1. V22 Hybrid s2 has 81.0% pooled strict F1.
- Family-level averages answer a different question from checkpoint selection. The V22 Rotation mean strict pooled accuracy is 78.8%, mean pooled F1 76.3%. Do not mix accuracy, recall and F1 or compare per-session F1 with different supported classes as if identical.
- Dec 7 results (93.3% mean Macro-F1 for V22 Rotation on two recordings) are a separate experiment; see [Dec 7 experiment](../external_20261207/). Dec 8 does not invalidate Dec 7. Do not call either dataset a fresh holdout after choosing fusion rules on them.
- [Rotation robustness](../rotation_robustness/) rotates UCI windows in software, without new phone recordings or the complete recorder calibration process; it measures residual input orientation sensitivity, not end-to-end phone accuracy. Similar score drops do not establish that tilt caused the real-world gap. The original CNN and V22 differ in training and architecture.
- [Temporal smoothing](../temporal_smoothing/) uses older Nov 30, Dec 2 and Dec 3 data, not the Dec 7/8 recordings. Fewer label changes can suppress genuine transitions; report accuracy and transition latency separately.
- [Edge deployment](../edge_deployment/) reports laptop CPU model-only latency and agreement on 300 synthetic windows, not real phone accuracy or on-device latency. Its README reports 100% predicted-label agreement for V22 Rotation, not 100% correct labels. The rotation and smoothing READMEs describe initial NumPy reproduction, whereas PR #5 says PyTorch was used; reconcile provenance by rerunning the canonical scripts before claiming independent replication.

## Next experiment: prospective fusion (not yet run)

Compare fixed checkpoints, uniform probability averaging (V22 Rotation seeds, V22 Rotation + Hybrid seeds, and V18 s1 + V22 Hybrid s2), and an input-only gating candidate. A class specialist cannot be selected using the true activity, recording name, or stair-only session metadata. A legitimate gate must use sensor inputs or predicted probabilities, with rule/threshold choices fitted only on development data. Different checkpoints may have different probability calibration. Do not report the per-session best as an achieved fusion result. If using temporal smoothing, reset at every recording and preserve chronological unlabeled windows; score only eligible labeled windows.

Use Dec 7/8 as development evidence now that it has been inspected. Select and freeze checkpoint hashes, fusion rules, preprocessing, and smoothing settings before a new participant records both placements. Record class-wise recall, accuracy, Macro-F1, support, latency, and quality warnings. Report both center-label and strict scoring; no inference that overlapping windows are independent participants. Re-evaluate compressed models on real windows and report agreement plus ground-truth metrics.

Raw phone exports and per-window probabilities remain outside Git; only authorized aggregate outputs, source code, documented configs and checkpoint references should be committed. Existing raw export is required to compute genuine probability fusion; aggregates alone cannot recover joint predictions. No new fusion metrics, retraining, or deployment changes are claimed here.

Suggested presentation wording: “On four exploratory recordings from one participant, separate best checkpoints reached 99.1%, 93.5%, 98.3%, and 100% accuracy. The best fixed checkpoint achieved 84.5% pooled strict macro-F1. The results suggest complementary model strengths, motivating a prospective fusion and independent validation.”
