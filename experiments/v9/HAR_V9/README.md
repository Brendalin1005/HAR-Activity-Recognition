# HAR V9 — Targeted walking robustness (training only)

## Colab T4, one automatic run

Upload **HAR_V9_Training.zip** and **HAR_real_data_v1.zip** (the original teammate archive) to the Colab Files sidebar, not Drive. Select T4 GPU. No V7/V8 results ZIP required. Run this cell:

```python
import subprocess, shutil
for f in ["HAR_V9_Training.zip", "HAR_real_data_v1.zip"]:
    subprocess.run(["unzip", "-oq", "/content/" + f, "-d", "/content"], check=True)
subprocess.run(["python", "/content/HAR_V9/test_targeted.py"], check=True)
subprocess.run(["python", "/content/HAR_V9/train_v9.py", "--smoke"], check=True)
subprocess.run(["python", "/content/HAR_V9/train_v9.py"], check=True)
shutil.make_archive("/content/HAR_V9_results", "zip", "/content", "HAR_V9_results")
from google.colab import files
files.download("/content/HAR_V9_results.zip")
```

The smoke run trains synthetic mini-datasets for one epoch across all recipes, writing to a separate _SMOKE folder, with no phone results or deployment. Full training uses the cached UCI HAR data if present, otherwise downloads the official UCI archive; use --data to point to an existing dataset. Colab normally has NumPy, PyTorch, pandas, scipy and scikit-learn. Check requirements from the teammate code if necessary. Training checkpoints after each completed run. Resume with the same arguments and original folder; if the runtime has reset, recover the previous output folder from a checkpoint ZIP first. Never mix settings in the same output directory.

## Experiment

Motivation: V7 broad augmentation improved UCI validation but harmed walking on real recordings; V8 posthoc gating/expert did not beat V7 E0. V9 tests targeted training, not further tuning on phone labels. Fresh matched control and variants, same original 17 train / 4 validation subjects (5952 / 1400 windows), same train-only normalization, 9 x 128 input at 50 Hz, six classes. No official UCI test loaded (it was inspected in previous work). Existing phone data are diagnostic, not independent test data.

- C0: fresh matched control, unmodified CNN/LSTM architecture.
- A: during training, independently scale walking body acceleration 0.5–1.2x with 65% probability; update total acceleration consistently. Gyroscope and gravity remain unchanged. Other activities are not altered.
- B: train-only auxiliary spectral prediction head, 6 band-power fractions (three frequency bands each from summed body acceleration and gyroscope energy). Hann taper, centered signals, FFT. Relative band powers are invariant to uniform amplitude and 3D rotation (up to floating-point precision), and approximate gait periodicity. Auxiliary MSE weighted 0.2, applied only to moving classes. Remove the head at inference. This is representation supervision, not explicit FFT features at inference.
- C: soft hard-example weighting on moving classes: per-sample cross entropy relative to batch loss, clipped so weights stay within [1,2]. Static weights remain 1; normalize by sum of weights. Does not remove easy examples.
- D: combine A+B+C (not an exhaustive factorial).

Models: V6-CNN 100,614 parameters, LSTM-100k 100,220. Auxiliary head adds training-only parameters, counted separately. Deployable architectures and input contract unchanged. Same seeds, batch order, optimizer and early stopping criterion for all. 5 recipes x 2 models x 3 screening seeds = 30 fresh train runs; lock winners on UCI validation before running two additional seeds for each locked winner and matched control (34–38 runs total), all fully automated. No reselection after additional seeds. Candidate is not called an improvement if confirmation guardrails fail.

Validation scenarios: clean, light walking (0.55x), light walking (0.7x) plus moderate time warp of all moving classes (0.85x), and mixed dynamic amplitude/time plus small rotation. Same predeclared views for all candidates, synthetic shifts are not real phone data. Epoch score = 0.5 clean macro-F1 + 0.25 mean shifted macro-F1 + 0.25 worst shifted walking F1. F1 balances walking precision/recall. Across-seed rank = mean score minus 0.25 times sample SD of worst shifted walking recall. Require clean macro-F1 and clean static recall within 1 percentage point of control, mean shifted stair recall within 2 points of control, and improved rank. Otherwise retain C0. Report 5-seed confirmation and separate results for seeds 3/4.

After selection: use exact teammate preprocessing/evaluator, only three clean sessions 145053, 153410, 154138 (320 labelled windows, 91 walking; no stairs). Do not load the four non-clean recordings. Report all five seeds of control and selected candidate (not cherry-picked). Walking mean, sample SD, minimum, max, overall accuracy, macro-F1 over present classes, static recall, exact confusion counts, and CPU batch-one latency with fixed threads. Existing recordings informed the experiment design and are correlated windows of a single person. Do not claim independent generalization or infer performance on real stairs. Obtain unseen participants/sessions, including stairs, for final evaluation without further model selection.

## Return HAR_V9_results.zip

- config.json, validation_per_seed.csv, model screen and five-seed summaries, LOCKED_SELECTION.json, CONFIRMATION.json.
- phone_per_seed.csv, phone_summary.csv, phone_confusion.csv.
- cpu_latency.csv, deploy/ (locked candidate weights and compatible manifest patch) and runs/ (all completed weights and metrics).
- For review after training, send entire results ZIP to Brenda. Selection is provisional until review and fresh independent evaluation, even if phone score improves.

To install the candidate into a **copy** of teammate's app directory after review:

```bash
python /content/HAR_V9/install_v9.py /content/HAR_V9_results/deploy /content/HAR_real_data_v1/code
```

The installer verifies strict state loading and forward pass; does not modify model classes. Restart app after installation. Use the teammate's standard evaluate_real_data.py on newly collected sessions with the updated copied code (use --recs to restrict to independent recordings). No assumption that V9 improves V7 E0. No model weights or claimed training results are included in this training package.

## Local verification
Python syntax checks and NumPy-only tests passed (walking mask, preserved gravity and gyro, no-op, spectral invariance and band separation, view integrity). PyTorch is not installed in this workspace; the Colab synthetic smoke test is mandatory before full training.
