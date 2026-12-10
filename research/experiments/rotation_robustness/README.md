# Rotation robustness (no retraining, no new recordings)

**Question:** how much accuracy is lost when the phone sits in the pocket at a different angle than in training?
This is the main suspected cause of the 93% → 58% drop on our own phones.

**Relation to the existing V22 test.** `research/experiments/v22_mixed/evaluate_rotation.py` already rotates the two Dec 3
phone test sessions (328 windows) about the x/y/z axes by up to 90°, for the V22 models only. This study extends
it without changing it: (1) it adds the original UCI-only CNN as a baseline, so the effect of the fix can be
measured; (2) it uses the official UCI test set (9 unseen subjects, 2,947 windows) instead of one person;
(3) random rotation axes and angles up to 180°. Both tests agree on the ordering: Hybrid is the most
rotation-robust, then Rotation (V22 test at 90°: macro-F1 65.4% vs 54.1%).

**Method.** Official UCI HAR test partition (2,947 windows, 9 unseen subjects). Every window is rotated in
software by a fixed angle about a random axis; the same 3×3 rotation is applied to body acceleration, gyroscope
and total acceleration (a rigid phone rotation). 3 random draws per angle (fixed seeds). Frozen checkpoints from
`demo/hf_space/assets`, loaded as the dashboard loads them. V22 values are the mean of 3 seeds; the band in the chart
spans min to max over seeds and draws.

![Accuracy vs rotation](results/rotation_robustness.png)

| Rotation | Original CNN (UCI only) | V22 Rotation | V22 Hybrid |
|---:|---:|---:|---:|
| 0° | 91.8 | 89.3 | 92.0 |
| 15° | 87.1 | 86.7 | 89.9 |
| 30° | 71.9 | 81.7 | 85.9 |
| 45° | 58.0 | 75.3 | 82.1 |
| 60° | 47.2 | 71.8 | 80.6 |
| 90° | 26.4 | 58.7 | 74.6 |
| 180° | 17.3 | 32.1 | 58.3 |

Accuracy in %. Chance = 16.7%. Full table: `results/rotation_summary.csv`; every run: `results/rotation_per_run.csv`.

## What it shows

- **The original CNN is very sensitive to orientation.** A 45° tilt cuts it from 92% to 58%, the same level we
  measured on our own phones. At 90° it is near chance. This supports the explanation that phone placement,
  not the network itself, caused the real-world drop.
- **V22's fix works for the reason we claimed.** Rotation augmentation keeps 75% at 45° (vs 58%) and 59% at 90°
  (vs 26%), at a cost of ~2.5 points with no rotation.
- **Hybrid is the most rotation-robust** (82% at 45°, 75% at 90°), as expected from its orientation-invariant
  gravity-aligned features. Yet it scored lower than V22 Rotation on the Dec 7 new person (76.4% vs 93.3%), so
  orientation is not the only difference between people and phones (gait, phone model, placement also matter).

## Limits

Synthetic rotation of lab data: it isolates the effect of orientation but does not model a phone moving inside
a loose pocket, a different sensor, or a different person. Rotation beyond 90° is outside V22's training range.

## Reproduce

```bash
python research/experiments/rotation_robustness/evaluate_rotation.py --uci "/path/UCI HAR Dataset"
```

The UCI HAR test set is not in Git; download it from
https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones and extract the inner
`UCI HAR Dataset.zip`. The numbers above were produced with this same script, with `har_core.get_model` replaced by a NumPy
reimplementation of the CNN forward pass (PyTorch was unavailable in that environment). Check: at 0° the six V22
checkpoints give exactly the per-seed UCI test accuracies in `research/experiments/v22_mixed/all_metrics.csv`
(88.16 / 89.01 / 90.67% Rotation, 92.94 / 91.72 / 91.48% Hybrid), and CNN-100k gives 91.8% (seed 0; the manifest
reports 92.0% macro-F1 averaged over seeds). The rotation matrices were checked to be proper rotations
(orthonormal, determinant 1, exact angle) that preserve each sensor's magnitude.

**Provenance.** The committed results were then reproduced by running this script unchanged with PyTorch on a
MacBook Pro (before PR #5): the printed accuracies were identical. This is a re-run of the canonical script, not an
independent replication.

**Scope.** This test rotates UCI windows with no recorder calibration, so it measures the model's own sensitivity to
orientation, not end-to-end phone accuracy. A similar drop does not show that tilt caused the real-phone gap; see
[rotation_calibration](../rotation_calibration/), which re-runs the calibration and finds that it removes tilt.
