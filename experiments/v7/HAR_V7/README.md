# HAR V7 — Real-world robustness augmentation

## Colab T4 / one automatic run

Upload **HAR_V7_Training.zip** and your teammate's **HAR_real_data_v1.zip** to the Colab Files sidebar (not Drive), switch runtime to T4 GPU, and run this single cell:

```python
!unzip -oq /content/HAR_V7_Training.zip -d /content
!unzip -oq /content/HAR_real_data_v1.zip -d /content
import subprocess, shutil
subprocess.run(["python", "/content/HAR_V7/train_v7.py"], check=True)
shutil.make_archive("/content/HAR_V7_results", "zip", "/content", "HAR_V7_results")
from google.colab import files
files.download("/content/HAR_V7_results.zip")
```

The script downloads UCI HAR if necessary. Colab already typically includes PyTorch, scipy, pandas, NumPy and scikit-learn. If missing, install those packages before training. If you already have the official UCI HAR dataset extracted, use `--data /path/to/data`. The run can take hours; it checkpoints each finished candidate. If the session disconnects but files remain, rerun with the same arguments. If the runtime resets, upload the latest checkpoint zip and recover the results folder before resuming. You can use a persistent location for `--out` if available. Do not overwrite the original team package.

To run a synthetic-only smoke test (not real results):
```bash
python /content/HAR_V7/train_v7.py --smoke
```

## Design
- Models: V5 CNN (100,740), V6 CNN (100,614), V1 LSTM (100,220). V1 LSTM is included because it was the strongest existing mean-comparison reference on these phone recordings; unlike V2's pair corrector, the V1 LSTM has a straightforward end-to-end head. Existing V1 CNN and V2 LSTM results remain in the supplied CSVs. Each new E0 and augmentation run starts from scratch for a matched controlled comparison, not selected old weights.
- Same 17 training and 4 validation subjects; no official test data read. Original train-only normalization verified against the app manifest. Same 9x128 and 6-class contract. No real phone training.
- E0 none; E1 scaling; E2 time warp; E3 rotation; E4 scale+time; E5 scale+rotation; E6 all.
- Apply scaling uniformly 0.5–1.2x to body acceleration and gyro for all three motion classes, not just walking; keep gravity unchanged. Reconstruct total acceleration. Speed factor 0.85–1.15 with aligned linear interpolation and clipped endpoints (a window-level approximation, not physical simulation). Rotation uses one shared 3D rotation within +/-10 degrees for all three triads and all activities. Apply configured transforms to 65% of windows, leaving others unchanged. All transforms before normalization.
- Selection: clean UCI validation and two fixed synthetic UCI validation shifts (light/slow and moderate/rotated). Score = half clean and half mean shifted macro F1. Guardrail: selected augmentation must lose no more than 1 percentage point clean F1 relative to matched E0 and improve composite score. Otherwise retain E0. Early stopping by composite score for every run including E0.
- Default staged search: 7 recipes seed 0 for each architecture; top two augmentation recipes plus control run with seeds 1/2 (39 runs total). `--all-recipes` performs all 63 runs.
- All three selected seeds evaluated after selection is written. Clean and all-seven phone subsets separately reported. Only one person, overlapping windows, existing data informed experiment design; these results are **exploratory**, not an untouched external test. A new person's recordings are needed for independent confirmation. No cherry-picking a seed based on these phone results. No repeated official UCI test evaluation.
- No architecture changes and unchanged parameter counts/MACs. Actual latency can still be benchmarked later under the same hardware/session.

## Return files
Return the entire HAR_V7_results.zip. Important files:
- validation_per_seed.csv and *_finalists.csv: screening and three-seed metrics.
- LOCKED_SELECTION.json: definition of selected recipe per architecture before phone evaluation.
- phone_per_seed.csv and phone_summary.csv: comparable E0 vs selected recipe, clean vs all seven recordings.
- deploy/: selected weights for every seed and manifest_patch.json; if E0 wins, that is explicitly named rather than claiming an augmentation improvement.
- runs/: trained weights and resumable records.

After results are reviewed, install selected models into a copy of the teammate's code folder using:
```bash
python /content/HAR_V7/install_v7.py /content/HAR_V7_results/deploy /content/HAR_real_data_v1/code
```
The original app supports these architectures already. The installer validates all models with strict weight loading and a forward pass, checks input contract and normalization, then appends the V7 entries; it refuses duplicate names. Restart the app after installation.

## Verification status
Local syntax checks and NumPy numerical augmentation tests passed (shape, no-op, finite output, gravity consistency, rotation vector norm preservation). Local environment did not include PyTorch; full training and PyTorch smoke test remain to be run in Colab. This package contains code only, not invented V7 results.
