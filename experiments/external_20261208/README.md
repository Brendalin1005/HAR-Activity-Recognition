# Independent phone placement evaluation — December 8, 2026

## Objective and protocol

Compare the unchanged v0.1.0 dashboard models on four newly collected guided iOS recordings by one participant: normal waist placement and pocket placement, each with and without stairs. The ZIP also contains two Dec 7 recordings; these are excluded from this analysis. No training or model selection occurred before these recordings were scored. The analysis reads the recorder's saved predictions rather than independently re-running raw sensor inference. All 14 model columns were present, probabilities summed to one within rounding tolerance, argmax matched the predicted labels within rounding tolerance, and center labels matched the guided activity intervals.

Primary analysis: windows fully inside the activity interval with 1 s boundary padding, excluding windows starting before 10 s (standing calibration). A center-label analysis is provided as a sensitivity check. Macro-F1 averages classes with ground-truth support in the group (all six classes for each pooled placement); per-session values are not comparable across different activity sets. Mean, sample SD and minimum are over the available training seeds (three seeds for each new variant; one deployed seed per V1 baseline). Confusion counts are per seed, not independent replicates.

## Data quality

| Placement / task | All windows | Center-labeled | Strict | Warnings |
|---|---:|---:|---:|---|
| Waist, nonstairs | 179 | 115 | 89 | None |
| Waist, stairs | 70 | 62 | 45 | 13° upstairs; 19° downstairs drift |
| Pocket, nonstairs | 133 | 116 | 93 | 20° walking drift; 62° sitting tilt |
| Pocket, stairs | 70 | 62 | 45 | 26° upstairs; 19° downstairs drift |
| Total | 452 | 355 | 272 | Three sessions flagged |

The strict protocol removes transition and calibration windows, not quality warnings. Results including flagged segments are **robustness stress-test evidence**, not a clean accuracy benchmark. Only waist/nonstairs is warning-free. Placement effects cannot be isolated from differences in motion, pose, and recording procedure. The windows overlap; the sample is four sessions from one person, so no population-level inference is justified.

## Results (strict protocol)

![Macro-F1 by placement](placement_f1.svg)

| Model | Waist accuracy | Waist Macro-F1 | Pocket accuracy | Pocket Macro-F1 | Pooled Macro-F1 |
|---|---:|---:|---:|---:|---:|
| V1 CNN-100k | 61.2% | 60.8% | 43.5% | 35.8% | 50.3% |
| V1 LSTM-100k | 70.9% | 69.3% | 29.7% | 27.6% | 48.7% |
| V18 clean rotation CNN | 78.9% | 73.7% | 68.1% | 56.6% | 66.6% |
| V21 clean hybrid CNN | 71.6% | 62.4% | 55.3% | 37.2% | 51.2% |
| V22 mixed rotation CNN | 86.3% | 85.3% | 71.5% | 64.1% | 76.3% |
| V22 mixed hybrid CNN | 80.1% | 80.3% | 74.2% | 69.8% | 75.9% |

Waist and pocket contain 134 and 138 strict windows, respectively. The only clean session (waist/nonstairs, 89 strict windows) gives V22 rotation 96.6% accuracy and 97.4% Macro-F1 across supported classes; V1 CNN 77.5% accuracy/85.3% F1 and V1 LSTM 75.3%/82.2%. Stair-only sessions are not clean. V22 hybrid is stronger on the pocket condition, and the three-seed pocket Macro-F1 SD is 1.5 points versus 22.4 for V22 rotation; worst seed is 68.0% vs 40.2%. Pooled worst seed is 71.1% vs 62.0%. These are descriptive comparisons, not causal isolation of the augmentation or features.

### Per-class mean recall (pooled strict)

| Model | Walk | Up | Down | Sit | Stand | Lie |
|---|---:|---:|---:|---:|---:|---:|
| V1 CNN | 23.6% | 7.5% | 22.5% | 48.7% | 100% | 100% |
| V1 LSTM | 16.4% | 27.5% | 47.5% | 48.7% | 66.1% | 100% |
| V18 CNN | 94.5% | 0% | 43.3% | 82.9% | 100% | 100% |
| V21 Hybrid | 97.0% | 0% | 5.0% | 48.7% | 100% | 100% |
| V22 Rotation | 80.6% | 52.5% | 63.3% | 65.8% | 100% | 100% |
| V22 Hybrid | 32.1% | 95.0% | 59.2% | 82.9% | 100% | 100% |

Rotation and hybrid have complementary failure modes. Prefer neither based on this single participant alone; keep both as candidates. Collect clean stairs (check drift) and repeat matched placement sessions with additional independent participants. Do not tune on these results and then report the same sessions as independent validation. No raw data or individual window predictions are published here.

## Reproduce

```bash
python experiments/external_20261208/evaluate.py /path/to/authorized_export.zip --out /tmp/har_dec08
```

- `quality.csv`, `counts.csv`: recording totals and class support.
- `per_seed.csv`: every model, protocol and group.
- `summary.csv`: family mean, seed SD and worst seed.
- `confusion.csv`: six predicted class columns per true class, model and pooled group.

Software reference: v0.1.0. No checkpoint or app change, no retraining. Raw exports must remain outside Git.
