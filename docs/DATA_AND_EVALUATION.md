# Data, evaluation and reproducibility

## Data sources

- [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones): 30 participants, six activities, 50 Hz, waist-mounted phone accelerometer and gyroscope. The original 17 train / 4 validation / 9 official test subject split is fixed. Source dataset is not bundled.
- Authorized team phone recordings: phone strapped on a waistband, six labeled activities, variable sampling frequency resampled in the pipeline. Earlier incorrect placements are robustness stress tests, not clean reference measurements. December 3 data uses session-disjoint splits within one participant; this is not participant-independent generalization.
- December 7 external recordings: a new participant, two sessions, 178 center-labeled windows, orientation warnings in both. Strict boundary filtering yields 152 windows; excluding initial calibration gives 138. No retraining used those recordings. This small preliminary evaluation is not a population-level claim.

Raw private sensor data and per-window phone prediction sequences are excluded from the repo. Obtain approved exports via the team, not by adding them to Git.

## Evaluation rules

1. Split **before** fitting normalization or augmentation. Use subject-wise UCI splits and session/participant grouping on phone data. Overlapping windows are not independent observations.
2. Match parameter budgets and training effort when making architectural comparisons. The later approximately 10k phone/mixed variants cannot be interpreted as a controlled comparison with the original 100k baselines.
3. Select on validation Macro-F1 and record all seeds; report accuracy, Macro-F1, class recall, confusion matrix and seed variability. Treat previously inspected tests as development benchmarks.
4. Benchmark model-only latency separately from end-to-end preprocessing, window duration and upload. Specify hardware, thread count, precision, batch size and trial count.
5. Evaluate quality flags and report clean and stress-test conditions separately, rather than filtering poorly predicted windows post hoc.
6. Keep an independent holdout of whole recordings, preferably new participants. Do not train on it until evaluation has concluded and a new holdout is available.

## Reproduce

- Original UCI: review `har_project.ipynb` and `AGENTS.md`; follow notebook dependency and data-loading instructions. Run through validation before any new selection. Historical outputs are available without retraining.
- V22 training: follow [V22 README](../experiments/v22_mixed/README.md). It records split sizes, seed list, sampling, augmentation, normalization and command line.
- Independent phone evaluation: run from the repo root with the authorized recordings:
  ```bash
  python experiments/external_20261207/evaluate.py /path/to/own_data --out /path/to/results.csv
  ```
- UCI ablation: [protocol](../experiments/ablation_protocol/README.md) and [results](../experiments/uci_ablation/summary.csv).
- Software verification: see [README](../README.md).

Exact historical environment details are in `outputs/results/env.json`; training hardware and package versions can differ across experiments. Reproducibility of the supplied source does not imply bitwise equivalence across GPUs or library versions.
