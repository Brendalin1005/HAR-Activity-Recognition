# Rotation robustness with and without the standing calibration

**Question (from the Dec 9 team discussion):** when the phone sits at a different angle, how much of the loss comes from
the models, and how much does the dashboard's standing calibration take back?

[`rotation_robustness/`](../rotation_robustness/) answers the model half on UCI test windows. This experiment answers
the end-to-end half on real phone recordings, with the calibration step in the loop.

## Method

- **Data:** the 10 own-phone sessions of Dec 3, 2026 (one person, iPhone, front of the waist, screen out). Each session
  runs stand, sit, stand, walk, lie, stairs up, stairs down, with an initial standing segment of about 20 s. Raw
  recordings stay outside Git.
- **Rotation:** the whole phone-frame recording (accelerometer and gyroscope, including the initial standing segment)
  is multiplied by one rotation matrix, so the phone looks as if it had been mounted at that angle all along.
  Angles 15, 30, 45 and 60 degrees about 4 random axes each (fixed seed, same axes for every session), plus 0 degrees
  and one in-plane 90 degree turn about the screen normal (portrait to landscape). 18 settings in total.
- **Two ways to score each rotated recording:**
  - `calibrated`: the deployed path. `har_core.body_frame_rotation()` reads the first 10 s of standing from the rotated
    data and aligns it to the UCI frame, then the models run.
  - `uncalibrated`: one fixed axis map for the nominal mounting (the coarse 90 degree map of the unrotated recording,
    no fine tilt, nothing re-estimated from the rotated data). The models see the rotation directly.
- **Models:** all 14 deployed checkpoints, unchanged. No retraining.
- **Scoring:** the strict protocol of the Dec 8 evaluation: windows fully inside an activity interval with 1 s padding,
  starting at 10 s or later (so the calibration seconds are not scored). 1,320 windows per setting, pooled over the 10
  sessions. Macro-F1 is the mean over the six classes.
- **Check:** at 0 degrees with calibration the harness reproduces the dashboard's saved predictions exactly (session
  165130: CNN-100k 52.3%, V22 Rotation s0 98.5% accuracy).

![Macro-F1 against rotation](results/rotation_calibration.png)

## Results (macro-F1 in %, mean over the models of a family and over the random axes)

| Family | Condition | 0° | 15° | 30° | 45° | 60° | 90° in-plane | Worst single run |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CNN-100k (UCI only) | calibrated | 53.5 | 57.8 | 41.5 | 55.3 | 73.1 | 53.5 | 38.8 |
| | uncalibrated | 52.4 | 43.1 | 29.5 | 21.2 | 14.8 | 4.8 | 4.8 |
| LSTM-100k (UCI only) | calibrated | 55.4 | 58.3 | 40.7 | 55.9 | 68.5 | 55.4 | 35.6 |
| | uncalibrated | 46.9 | 36.2 | 18.0 | 13.5 | 16.4 | 20.5 | 4.4 |
| V18 clean CNN | calibrated | 97.6 | 97.6 | 97.3 | 96.5 | 88.6 | 97.6 | 65.3 |
| | uncalibrated | 97.4 | 96.2 | 90.5 | 68.3 | 66.5 | 60.9 | 52.0 |
| V21 clean hybrid CNN | calibrated | 97.7 | 97.6 | 97.5 | 97.4 | 95.2 | 97.7 | 88.3 |
| | uncalibrated | 97.5 | 95.8 | 91.5 | 74.7 | 70.4 | 68.0 | 59.1 |
| V22 mixed rotation CNN | calibrated | 97.5 | 97.4 | 91.1 | 96.9 | 97.4 | 97.5 | 86.4 |
| | uncalibrated | 96.5 | 87.4 | 83.3 | 66.4 | 63.7 | 71.0 | 52.6 |
| V22 mixed hybrid CNN | calibrated | 97.2 | 97.3 | 94.8 | 97.0 | 95.8 | 97.2 | 90.2 |
| | uncalibrated | 96.3 | 90.8 | 87.4 | 73.5 | 67.3 | 69.5 | 58.9 |

Every run is in `results/per_run.csv` (14 models, 18 settings, 2 conditions). `results/summary.csv` has the family
means, the spread over seeds and the worst model. `results/settings.csv` lists the rotation left over after calibration.

## What it shows

- **The calibration does most of the work.** Averaged over 15 to 90 degrees, the phone CNNs hold 95 to 97% macro-F1 with
  calibration and 74 to 80% without it. The original CNN-100k and LSTM-100k average 23 and 21% without it (CNN-100k reaches 4.8% at 90
  degrees), against 56 with it. Their calibrated scores are low at 0 degrees too (53.5 and 55.4%), which is the UCI
  domain shift and has nothing to do with rotation.
- **Rotation augmentation helps without calibration, but not enough.** At 45 degrees the models trained with rotation
  keep 66 to 75%, against 21% for the original CNN. They still lose 23 to 30 points from their 0 degree level, so
  the augmentation does not replace the calibration.
- **Model robustness and system robustness are different.** The V22 hybrid and the V21 hybrid hold up best without
  calibration (73.5 and 74.7% at 45 degrees), V22 rotation is a little lower (66%). With calibration the four phone
  families are within 1 point of each other at 0, 15 and 45 degrees and at the in-plane turn.
- **What is left after calibration is a heading error.** Gravity fixes the tilt, but which horizontal direction is
  forward comes from the "screen faces out" protocol. `results/settings.csv` shows that almost all the leftover rotation
  is about the vertical axis (up to 51 degrees at 60 degrees of random rotation). The mean leftover heading is 9.5, 23.8,
  11.8 and 41.8 degrees at 15, 30, 45 and 60 degrees. The calibrated dips (V22 rotation 91.1% at 30, V18 88.6% at 60)
  appear at the angles with the larger leftover, but this experiment does not isolate heading as the cause. The in-plane 90 degree turn
  leaves nothing, because the coarse axis map takes care of it, and scores the same as 0 degrees.
- **The worst runs differ more than the means.** V18 drops to 65% in its worst calibrated run, the two hybrids and V22
  rotation stay above 86%.

## Limits

- One person, one phone, one day, 10 sessions with overlapping windows. No population-level claim.
- The rotation is synthetic and rigid. It does not model a phone shifting inside a pocket or bag during the recording.
- The uncalibrated condition is one defined baseline (fixed coarse axis map, no fine tilt). Another fixed mapping would
  give different absolute numbers, though the ordering of the two conditions should not change.
- 90 degrees is one in-plane setting, not a random axis, so it is not comparable with the other columns.
- The V18 to V22 models were developed on the Dec 3 data (with separate training, validation and test sessions), and
  this experiment scores all 10 sessions. The absolute phone-model scores are therefore not independent validation. The
  comparison between the two conditions is still fair, since both use the same data. The Dec 8 recordings (waist and
  pocket, with stairs) are the fresh test set. Run this script on them once they are exported with
  the raw `raw_upload.json` files.

## Reproduce

```bash
python research/experiments/rotation_calibration/evaluate.py /path/to/own_data --out /tmp/har_rot
python research/experiments/rotation_calibration/plot.py      # reads results/per_run.csv
```

`/path/to/own_data` holds one folder per recording with `raw_upload.json`. The full run takes about 8 minutes on a laptop CPU
(10 sessions, 14 models, 36 passes per session). `--models` restricts the models, `--skip-inference` only rewrites
`settings.csv`. Raw data must remain outside Git.
