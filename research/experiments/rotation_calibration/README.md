# Rotation with vs without calibration

Follow-up to [rotation_robustness](../rotation_robustness/), suggested in team review. That test rotates UCI test
windows and feeds them straight to the model, so it measures **model-level** robustness only. Our phone pipeline
also calibrates the orientation from the first standing seconds. This experiment separates the two:

- **No recalibration:** the whole recording is rotated and the original calibration is kept, so the model sees
  rotated data (model-level robustness).
- **Recalibrated:** the whole recording is rotated, including the standing segment, and the dashboard's own
  calibration (`har_core.body_frame_rotation`: screen-out heading plus fine tilt to the UCI standing gravity) is
  re-run before inference (end-to-end system robustness).

No retraining, no new recordings, no change to the app, models or other experiments.

## Method

- **Data:**
  - Dec 3: the two test sessions held out from V22 training and checkpoint selection (173318, 173818; see
    [v22_mixed](../v22_mixed/README.md)). 264 strict windows.
  - Dec 8: the four guided waist and pocket sessions from [external_20261208](../external_20261208/README.md),
    never used for training. They have already been inspected and are treated as development evidence, not a
    fresh holdout (see external_20261208/REPORTING_REFERENCE.md). Scored separately as waist (Normal\_\*, 134 strict windows) and
    pocket (Pocket\_\*, 138 strict windows). The two Dec 7 sessions in the same export are not included.
- **Rotation:** recorder exports store `acc.csv`/`gyro.csv` already rotated into the UCI body frame, plus the
  rotation `M` used (`meta.json`, `a = M p`). The phone-frame signal is `p = M^T a`; a phone turned by `Q` would
  have measured `p' = M^T Q^T a`. The same matrix is applied to acceleration and gyroscope (a rigid phone) before
  resampling and filtering, so everything downstream is the unchanged `har_core.preprocess_recording`.
- **Axes** (phone at the front of the waist, screen out):
  - yaw: about the true vertical, i.e. the phone turned sideways on the belt. Gravity can't detect this.
  - pitch: about the left-right axis, i.e. the phone tipped forward or backward.
  - roll: about the front-back axis, i.e. the phone tilted left or right.
  - random: about a random axis, with 3 fixed seeds.

  Each fixed axis is run at +angle and −angle and the two are averaged.
- **Scoring:** the strict protocol from [external_20261208](../external_20261208/README.md). Only windows fully
  inside a labelled activity with 1 s padding, starting at or after 10 s (this excludes the calibration seconds).
- **Models:** the original UCI-only CNN-100k, V22 Mixed Rotation (3 seeds) and V22 Mixed Hybrid (3 seeds), loaded
  exactly as the dashboard does.

## Results: Dec 3 test sessions (accuracy %, strict windows, mean over seeds and ±angle)

| Rotation | Original CNN: no recal | Original CNN: recal | V22 Rotation: no recal | V22 Rotation: recal | V22 Hybrid: no recal | V22 Hybrid: recal |
|---|---:|---:|---:|---:|---:|---:|
| 0° | 51.5 | 51.5 | 99.7 | 99.7 | 99.6 | 99.6 |
| Pitch 45° | 26.1 | 51.7 | 64.3 | 99.7 | 70.7 | 99.6 |
| Pitch 90° | 7.6 | 58.9 | 46.5 | 87.2 | 58.1 | 89.7 |
| Roll 45° | 34.8 | 51.9 | 80.5 | 99.7 | 89.7 | 99.6 |
| Roll 90° | 15.2 | 51.7 | 57.1 | 99.4 | 66.4 | 99.6 |
| Yaw 45° | 59.5 | 59.5 | 94.6 | 94.6 | 96.8 | 96.8 |
| Yaw 90° | 64.0 | 64.0 | 90.0 | 90.0 | 91.4 | 91.4 |
| Random 45° | 28.3 | 55.3 | 74.8 | 97.7 | 77.5 | 98.4 |
| Random 90° | 35.5 | 64.5 | 64.6 | 94.6 | 75.0 | 95.3 |

![Rotation with and without recalibration](results/rotation_calibration_dec03_test.png)

## Results: Dec 8 waist and pocket sessions

Waist (134 strict windows):

| Rotation | Original CNN: no recal | Original CNN: recal | V22 Rotation: no recal | V22 Rotation: recal | V22 Hybrid: no recal | V22 Hybrid: recal |
|---|---:|---:|---:|---:|---:|---:|
| 0° | 61.2 | 61.2 | 86.3 | 86.3 | 80.1 | 80.1 |
| Pitch 45° | 15.3 | 60.4 | 45.3 | 86.3 | 48.8 | 80.2 |
| Roll 45° | 35.8 | 61.2 | 61.9 | 86.3 | 65.7 | 80.2 |
| Yaw 45° | 60.8 | 60.8 | 76.1 | 76.1 | 81.7 | 81.7 |
| Yaw 90° | 62.7 | 62.7 | 74.6 | 74.6 | 79.1 | 79.1 |
| Random 45° | 30.8 | 58.7 | 54.1 | 84.2 | 47.8 | 80.9 |

Pocket (138 strict windows):

| Rotation | Original CNN: no recal | Original CNN: recal | V22 Rotation: no recal | V22 Rotation: recal | V22 Hybrid: no recal | V22 Hybrid: recal |
|---|---:|---:|---:|---:|---:|---:|
| 0° | 43.5 | 43.5 | 71.5 | 71.5 | 74.2 | 74.2 |
| Pitch 45° | 29.3 | 43.1 | 46.9 | 72.0 | 50.7 | 74.0 |
| Roll 45° | 45.7 | 43.1 | 55.8 | 71.6 | 56.4 | 73.8 |
| Yaw 45° | 38.0 | 38.0 | 64.9 | 64.9 | 67.5 | 67.5 |
| Yaw 90° | 56.5 | 56.5 | 63.4 | 63.4 | 71.0 | 71.0 |
| Random 45° | 32.6 | 41.1 | 51.5 | 69.6 | 52.1 | 72.5 |

The 0° rows equal the strict-protocol results in [external_20261208](../external_20261208/README.md). All
values are family means over the three seeds of each model, not a selected checkpoint. Per-checkpoint values are in
the per-run CSVs.

Every angle (0, 15, 30, 45, 60, 90°), plus macro-F1 and walking recall, is in `results/calibration_summary_<tag>.csv`
(tags `dec03_test`, `dec08_waist`, `dec08_pocket`). Per-seed rows are in `results/calibration_per_run_<tag>.csv`,
and there is one chart per tag.

## What it shows

1. **Calibration absorbs tilt, in all three data sets.** With recalibration, pitch and roll up to 60° leave every
   model within about a point of its own 0° accuracy (Dec 3 V22: 99.5–99.7%; Dec 8 waist and pocket: flat at the
   0° level). The large drops in `rotation_robustness` (for example, the
   original CNN falling to 58% at 45°) are model-level. In the full pipeline, the standing calibration removes
   them.
2. **Calibration can't fix yaw.** Rotating about the true vertical gives identical results with and without
   recalibration, as expected, because gravity doesn't change. At 90°, V22 Rotation loses 8–12 points (Dec 3
   99.7 → 90.0, Dec 8 waist 86.3 → 74.6, pocket 71.5 → 63.4). V22 Hybrid loses 1–8 points, so it is the more
   yaw-robust of the two.
3. **Extreme tilt is only partly fixed.** At 90° pitch the phone lies flat. The calibration warns about this, and
   V22 falls to 87–90%.
4. **Tilt doesn't explain the original CNN's low phone accuracy.** It scores 52% (Dec 3), 61% (Dec 8 waist) and
   44% (Dec 8 pocket) even at 0°, and calibrated tilts don't move it. That fits the earlier finding that our gentler walking, not orientation, is
   what that model can't handle.

## Limitations

- Dec 3: two sessions from one person (264 strict windows). V22 was trained on other Dec 3 sessions from the
  same person, so its 0° accuracy is near ceiling. These sessions were also inspected in earlier experiments, so
  treat them as a development benchmark, not blind validation.
- Dec 8: four sessions from one participant. Three were flagged for orientation drift (see external_20261208),
  so they are a stress test, not a clean benchmark. The calibration is designed for the front of the waist; on
  pocket sessions it is applied unchanged, exactly as the dashboard does.
- The rotation is simulated in software on real recordings. It can't reproduce how a differently mounted phone
  moves with the body.
- The original CNN gains accuracy under yaw in two sets (Dec 3 52% → 64%, Dec 8 pocket 44% → 57% at 90°). That's a
  weak baseline on small samples, so don't read it as a real effect.
- The rotation is applied before preprocessing, as a turned phone would measure it. Because the pipeline's median
  filter is nonlinear, the no-recalibration numbers differ slightly from rotating already-filtered windows (as
  `v22_mixed/evaluate_rotation.py` does).

## Verification

- Provenance: the script was developed with a NumPy re-implementation of the CNN forward pass, then run unchanged
  with PyTorch on a MacBook Pro for all three data sets. All 72 printed rows (3 data sets × 4 axes × 6 angles) were
  identical to the committed results.

- The model loading and window set reproduce the stored V22 results exactly. On all 328 labelled windows of the
  two test sessions, accuracy matches `v22_mixed/all_metrics.csv` (99.09/99.39/99.09% Rotation, 99.09% Hybrid
  ×3). Rotating windows after filtering reproduces `v22_mixed/output/rotation_test.csv` with a macro-F1 difference
  of 0.
- At 0°, re-running the calibration on the phone-frame signal recovers the stored `M` to within 1e-6 for all six
  sessions, so both modes are identical at 0°.
- On the Dec 8 sessions, recomputing the windows and predictions at 0° reproduces the recorder's saved
  `predictions.csv` with 0 mismatching windows (checked for CNN-100k, V22 Rotation s0 and V22 Hybrid s1). The
  strict window counts (89/45/93/45 = 272) and the 0° accuracies match external_20261208.

## Reproduce

```bash
# from the repository root; raw recordings stay outside Git
python research/experiments/rotation_calibration/evaluate_rotation_calibrated.py \
    --recordings /path/HAR_real_data_20261203/data
# Dec 8 sessions (folder with the recorder export), scored separately for waist and pocket:
python research/experiments/rotation_calibration/evaluate_rotation_calibrated.py \
    --recordings /path/own_data --sessions 20261208-155048 20261208-155523 --tag dec08_waist
python research/experiments/rotation_calibration/evaluate_rotation_calibrated.py \
    --recordings /path/own_data --sessions 20261208-155952 20261208-160513 --tag dec08_pocket
```

Each run takes about 1 minute on CPU and writes `calibration_per_run_<tag>.csv`, `calibration_summary_<tag>.csv`
and `rotation_calibration_<tag>.png` to `results/`. These contain aggregate metrics only: no raw data and no
per-window predictions.
