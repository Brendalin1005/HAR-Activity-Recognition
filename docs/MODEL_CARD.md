# Candidate model card — V22 mixed rotation CNN

**Status:** research candidate, not a production-selected model. Compared with the other 13 active models in the demo.

## Model and intended use

A 1D dilated residual CNN trained on balanced UCI and clean December 3 phone windows, with train-time proper rotation augmentation. Approximately 10,026 parameters; three independent training seeds (0–2). Inputs are nine IMU channels, 128 samples at 50 Hz; outputs are six activity logits. The input normalization is stored per checkpoint. Use for supervised course demonstrations with a waist-mounted phone, not clinical or safety-critical monitoring.

Training and exact configuration: [V22 README](../experiments/v22_mixed/README.md). The active checkpoints are `V22-Mixed-Rotation-CNN-s0.pt` through `s2.pt`. Load through the app's manifest-driven inference rather than manually substituting normalization.

## Performance

| Benchmark | Mean Macro-F1 |
|---|---:|
| UCI official test (previously inspected) | 89.37% |
| December 3 held-out sessions (previously inspected) | 99.32% |
| December 7 external, center-labeled windows | 93.26% |
| December 7 external, strict excluding calibration | 94.72% |

External evaluation of all three seeds, 178 center-labeled windows from two recordings:

| Activity | Mean recall | Worst-seed recall |
|---|---:|---:|
| Walking | 82.80% | 64.52% |
| Upstairs | 91.30% | 73.91% |
| Downstairs | 83.33% | 66.67% |
| Sitting | 98.55% | 95.65% |
| Standing | 100% | 100% |
| Lying | 100% | 100% |

Mean accuracy 93.45%; worst-seed Macro-F1 88.45%. Source: [external per-seed metrics](../experiments/external_20261207/metrics.csv), [V22 training summary](../experiments/v22_mixed/summary.csv). The strict analysis excludes transitions and initial calibration; do not mix its denominator with the center-labeled protocol.

## Limitations and next steps

The December 3 sessions come from one participant and the December 7 external sample from one other participant with two recordings; both external recordings have orientation-drift warnings. Overlapping windows and these small sample sizes do not substantiate population-level reliability. Walking and stairs remain less stable than static postures. Broader independent validation, device and placement testing, and deployment access controls are required before the stable release. The original 100k CNN/LSTM comparison and this 10k candidate address different questions and must not be conflated.
