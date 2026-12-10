# Experiment registry and evidence

Research identifiers are retained exactly as assigned during development. These are recovered source snapshots and results, not a claim that every intermediate run was preserved. Use the original configs and CSVs as the authority, not the experiment number as an accuracy ranking.

| ID | Intervention / purpose | Recovered evidence |
|---|---|---|
| V1 | Matched-budget CNN and LSTM; SVM and other baselines | [Notebook](../har_project.ipynb), [outputs](../outputs/results/) |
| V2–V6 | Classifier correction, end-to-end fine-tuning, architecture and grouped-CV search | [History](../experiments/v1-v6/), [report](../experiments/recovered_source/HAR_Optimization_Report.md), [locked UCI scores](../experiments/locked_uci_test/final_results/test_summary.csv) |
| V7 | Amplitude, speed and small rotation augmentation | [Training and results](../experiments/v7/) |
| V8 | Hierarchical motion/activity classification with frozen backbones | [Training and results](../experiments/v8/) |
| V9 | Targeted walking augmentation vs matched controls, 5 seeds | [Training and results](../experiments/v9/), [phone handoff](../experiments/v9_phone_test/) |
| V10, V12 | Historical UCI validation comparison | [Comparison](../experiments/v13-v14_mixed/HAR_V13_mixed/previous_uci_comparison/) (standalone sources missing) |
| V11, V15, V16 | Missing independent archives | No claim made about unrecovered source or results |
| V13, V14 | Direct mixed-domain head training and bounded adaptation | [Training and results](../experiments/v13-v14_mixed/) |
| UCI ablation | Retrain CNN and LSTM with individual channel groups removed | [Summary](../experiments/uci_ablation/summary.csv), [protocol](../experiments/ablation_protocol/) |
| V17 | Phone CNN/LSTM training | [Code and metrics](../experiments/v17/) |
| V18–V20 | Phone-only models, channel ablation, rotation, invariant inputs | [Code and metrics](../experiments/v18-v20/) |
| V21 | Clean December 3 phone-only models, incl. hybrid features | [Code and metrics](../experiments/v21_clean/) |
| V22 | UCI + clean phone recordings with rotation or hybrid features | [Training protocol and evidence](../experiments/v22_mixed/) |
| External Dec 7 | No retraining; new participant, all 14 active models | [Evaluator and aggregate results](../experiments/external_20261207/) |
| Edge deployment | No retraining; ONNX export and INT8 quantization of the 14 active models: size, latency, agreement with PyTorch | [Script and results](../experiments/edge_deployment/) |
| Temporal smoothing | No retraining; causal averaging/voting over consecutive windows on real phone recordings: accuracy, walking recall, label flicker | [Script and results](../experiments/temporal_smoothing/) |
| Rotation robustness | No retraining; official UCI test windows rotated 0–180° in software: accuracy of the original CNN vs V22 Rotation/Hybrid | [Script and results](../experiments/rotation_robustness/) |
| Rotation with vs without calibration | No retraining; whole phone recordings rotated (incl. the standing segment), scored with the original vs re-run calibration: model-level vs end-to-end robustness | [Script and results](../experiments/rotation_calibration/) |

## Run record template

Each new experiment should record the hypothesis, base checkpoint/commit, configuration, dataset version and provenance, train/validation/test split by participant or session, preprocessing, normalization statistics, seed list, parameter count, training environment, selection rule, validation Macro-F1, per-class recall, accuracy, latency (with measurement method), result paths and the conclusion (including failed ideas).

A new independent test should be used only after candidate selection. The original UCI official test and repeatedly inspected phone benchmarks are development evidence; avoid presenting them as unseen test sets. Preserve unfavorable results and report mean, dispersion and worst seed rather than picking the best single run.
