# Human Activity Recognition — EEP 596 course project

This project compares parameter-matched 1D dilated CNNs and recurrent models (LSTM, plus SVM and other baselines) for six activities from smartphone inertial sensors. It then investigates domain shift between UCI HAR and real phone recordings, input feature ablation, rotation augmentation and mixed-domain training.

## Quick start: phone recording and dashboard
- Python 3.11–3.13; follow [START_APP.md](START_APP.md).
- `cd hf_space && python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
- `python -m pip install pytest && python -m pytest -q tests`
- Run `python app.py` locally; for HTTPS phone recording follow START_APP.md and set your own credentials. Never commit secrets or share recorder tokens publicly.
- The active manifest loads 14 models (two V1 baselines and all three seeds of V18, V21, V22 Rotation and V22 Hybrid). The optional full 39-model manifest is also preserved.

## Repository map

| Path | Contents |
|---|---|
| `har_project.ipynb`, `outputs/` | Original baseline notebook, SVM/CNN/LSTM architecture sweeps, metrics, figures and exported models |
| `hf_space/` | Current dashboard, mobile recorder, preprocessing, inference and tests |
| `experiments/v1-v6/` | Recovered original training notebooks, V2–V6 optimization source, run metadata, reports |
| `experiments/v5_auto/`, `v6/`, `locked_models/`, `locked_uci_test/` | Original search and locked model evaluation artifacts |
| `experiments/v7/`, `v8/`, `v9/` | Original augmentation, hierarchical classifier, and targeted walking training scripts; configurations, results, and historical checkpoints |
| `experiments/v9_phone_test/` | Independent phone-evaluation handoff, all five candidate and control seeds; historical summaries |
| `experiments/v13-v14_mixed/` | Mixed-domain head training and bounded adaptation, selection results, prior UCI validation comparison including V10/V12, V14 checkpoints |
| `experiments/RECOVERED_ARCHIVES.md` | Additional archive provenance and exclusions |
| `experiments/uci_ablation/`, `ablation_protocol/` | UCI channel-ablation retraining results and training protocol (the latter also records preliminary diagnostics) |
| `experiments/v17/`, `v18-v20/` | Phone-domain training, ablation, rotation and invariant features |
| `experiments/v21_clean/` | Clean December 3 phone-only training (CNN/LSTM, 3 seeds) |
| `experiments/phone_to_uci/` | Reverse cross-domain evaluation |
| `experiments/v22_mixed/` | UCI + phone mixed training, rotation and hybrid architectures, checkpoints and summary |
| `experiments/dashboard_integration/` | Integration package source and checkpoint adapter |
| `experiments/external_20261207/` | Independent phone test metrics and evaluator; no raw participant data |

## Results snapshot

| Model | UCI test Macro-F1 | Dec 3 phone benchmark Macro-F1 | Dec 7 phone external Macro-F1 |
|---|---:|---:|---:|
| V1 CNN | 92.01% (historical, 5 seeds) | — | 62.45% (deployed seed) |
| V1 LSTM | 90.01% (historical, 5 seeds) | — | 72.73% (deployed seed) |
| V18 clean rotation CNN | 29.38% | 99.34% | 83.71% |
| V21 clean hybrid CNN | 39.75% | 99.32% | 70.98% |
| V22 mixed rotation CNN | 89.37% | 99.32% | 93.26% |
| V22 mixed hybrid CNN | 92.22% | 99.25% | 76.40% |

New CNN variants use three seeds and approximately 10k parameters. Original V1 comparisons use ~100k parameters; the newer variants have different training data and must not be presented as a controlled matched-parameter result. The December 7 test is preliminary (one new participant, two recordings, 178 overlapping labeled windows, orientation-drift warnings in both sessions), not an estimate of population-level performance. No retraining used those recordings.

## Data and reproducibility
UCI HAR: https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones . Follow the original notebook to obtain the dataset. UCI subject split: 17 training, 4 validation and 9 official test. The December 3 phone data uses session-disjoint train/validation/development-test splits from one person; see experiment READMEs. The official UCI test and earlier phone test have already been inspected and should be treated as development benchmarks when comparing new variants. Reproduce phone experiments with the authorized data export (not included in Git). See the experiment-specific READMEs. The raw accelerometer and gyro recordings and raw uploads are deliberately excluded for privacy.

## History and attribution
This repository consolidates recovered project snapshots, not an exact chronological Git history. Older experiments are kept in their original source form wherever available; the original notebook and app were developed by the project team. The additional archives restore standalone V7–V9 and V13–V14 training scripts and results, including the V7/V9 run checkpoints; see the archive recovery manifest. V10/V12 have previous UCI validation results but no recovered standalone training source in these archives; V11/V15/V16 are not independently reconstructed. Some earlier training caches are represented by run metadata rather than every intermediate checkpoint. Per-window real-phone predictions are excluded alongside raw recordings. Do not infer undocumented experiments or claim backdated commits. Final model choice requires more independently recorded data. 
