# V9 CNN — independent phone evaluation package

## What is included
- V9-V6-CNN-A-s0 through s4: walking-only body-acceleration scaling (0.5–1.2x, preserving gyro and gravity). All five preselected seeds, same architecture and 100,614 parameters.
- V9-V6-CNN-C0-s0 through s4: matched, newly trained unaugmented controls; same training and validation protocol as V9-A.
- V7-V6-CNN-E0-s0 through s2: historical unaugmented controls, for comparison with the previous phone evaluation.
- Original V9 metrics and V7 phone per-seed metrics in results/. No raw phone recordings are included.
- install_v9.py validates strict weight loading, parameter counts and a forward pass before copying weights and appending a manifest. Original app model classes are unchanged.

## Install
Extract this archive and use a copy of the existing app code directory (containing har_core.py, optimized_models.py and assets/manifest.json).

    python HAR_V9_CNN_Phone_Test/install_v9.py HAR_V9_CNN_Phone_Test/deploy /path/to/copied/app/code

Restart app. Run the teammate's existing evaluate_real_data.py from the copied code folder on ONLY the newly collected independent sessions:

    python evaluate_real_data.py /path/to/new_recordings --recs REC_ID_1 REC_ID_2 REC_ID_3 --out independent_phone_results.csv

Replace IDs with actual independent recording folder substrings. If all folders in the new directory are valid independent sessions, omit --recs. Compare all five V9-A seeds against the same five V9-C0 seeds, report mean, sample SD, minimum walking recall and overall accuracy. Report V7 E0 (three seeds) separately. Do not pick an individual seed based on outcomes. Return CSV and recording IDs/conditions; ideally include two or more people, normal/slow walking, stairs, sitting, standing and lying, waist-mounted as in UCI. Preserve session/participant IDs for participant-wise comparisons. Keep old 3 sessions for historical comparison only.

## Results and interpretation
Existing three sessions, 320 labeled windows (91 walking, no stairs), one participant. Five-seed V9 matched CNN control -> V9-A:
- Accuracy: 90.13% -> 92.38%
- Walking recall: 74.29% -> 78.46%
- Walking recall sample SD: 20.39 -> 7.06 percentage points
- Worst seed walking recall: 41.76% -> 71.43%
- UCI validation macro F1: 93.59% -> 94.30%. Synthetic validation results also improve.
- On the two additional seeds alone, phone accuracy/recall did not improve (93.13%/78.57% control vs 92.03%/75.82% candidate). UCI validation gains replicate on these seeds.
- V7 E0 (three seeds) phone accuracy 92.19%, walking recall 78.39%, SD 19.36 pp. V9's key benefit is stability, not a large average gain.
- V9-B LSTM did not improve phone accuracy or walking recall, so its weights are excluded. Retain existing LSTM baselines.

The phone data informed study design across V7–V9; these results are exploratory, not independent generalization evidence. No claims about real stair accuracy. No official UCI test was re-evaluated in V9. CPU latency run has variability, so no latency improvement is claimed; inference architecture/MACs are unchanged. The package is a candidate for independent evaluation, not a replacement for production models. ZIP weights were checked byte-for-byte against actual checkpoints; local PyTorch was unavailable, so the included installer performs runtime validation on the teammate's environment.
