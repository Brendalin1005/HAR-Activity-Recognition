# Temporal smoothing study

**Question:** the app classifies every 2.56 s window independently, so the displayed activity can flicker. Does combining consecutive predictions make the live output more stable, and does it change accuracy?

**Answer (short):** causal smoothing over the last 3 windows (~2.6 s) cuts on-screen label changes by about 25–45% on every model and dataset, with accuracy within about ±1 point for the V22 models. It cannot fix a model that is consistently wrong (V1 on Dec 3 walking), and it adds about 2.6 s of lag after each activity change.

No retraining, no change to `demo/hf_space/`, the manifests or any historical metric. Results are aggregate only.

## Method

Causal smoothers (usable live, they only look at the current and previous windows):

| Method | Rule |
|---|---|
| `none` | per-window argmax (current app behaviour) |
| `avgK` | average class probabilities of the last K windows, then argmax |
| `voteK` | majority vote of the last K per-window labels, ties go to the most recent |

Windows step by 1.28 s (50% overlap), so K = 3 ≈ 2.6 s and K = 5 ≈ 5.1 s of history. Windows stay in time order, including unlabelled get-ready gaps; only labelled windows are scored. `flips` = number of times the predicted activity changes within a recording (summed over recordings).

| Evaluation set | Sessions | Windows | Models evaluated |
|---|---|---:|---|
| Dec 3, all 10 sessions | all `20261203` recordings | 1,640 | V1 CNN-100k only (V22 trained on six of them) |
| Dec 3, V22 test sessions | 173318, 173818 | 328 | V1 CNN-100k, V22 Rotation, V22 Hybrid |
| Nov 30 clean sessions | 145053, 153410, 154138 | 320 | all; **never used to train V22** |
| Dec 2 stress (phone moving) | 132558, 133224, 145121, 145558 | 558 | all; stress test, not accuracy evidence |

## Results

V22 rows are means over seeds 0–2. Full table with per-seed minimums: `results/smoothing_summary.csv`; per seed: `results/smoothing_per_seed.csv`.

| Set | Model | Smoothing | Accuracy | Macro-F1 | Walking recall | Flips |
|---|---|---|---:|---:|---:|---:|
| Nov 30 clean | V22 Rotation | none | 92.8% | 94.1% | 79.1% | 41 |
| | | **avg3** | 92.5% | 93.7% | 81.7% | **28** |
| | | avg5 | 90.6% | 92.0% | 80.2% | 18 |
| Dec 3 test | V22 Rotation | none | 99.2% | 99.3% | 96.4% | 38 |
| | | **avg3** | 98.8% | 99.0% | 94.3% | **28** |
| Dec 2 stress | V22 Rotation | none | 66.4% | 62.9% | 84.7% | 138 |
| | | **avg3** | 67.5% | 63.5% | 88.1% | **74** |
| Nov 30 clean | V1 CNN-100k | none | 91.9% | 94.3% | 75.8% | 55 |
| | | avg5 | 94.7% | 95.3% | 91.2% | 14 |
| Dec 3, all 10 | V1 CNN-100k | none | 59.5% | 54.9% | 9.4% | 436 |
| | | avg3 | 58.4% | 53.5% | 6.9% | 262 |

Findings:

1. **Stability:** every model and set shows about 25–45% fewer label changes with `avg3`, and about 40–75% fewer with `avg5`.
2. **Accuracy is roughly unchanged for V22.** Away from activity transitions, accuracy rises slightly (V22 Rotation on Dec 2 stress: 69.2% → 71.6% on windows whose previous four windows share a label). Near transitions the smoother lags ~2.6 s, which costs a few windows; at 99% on Dec 3, that lag is the main source of the 0.4-point drop.
3. **Smoothing helps scattered errors, not systematic ones.** V1 CNN-100k on clean Nov 30 data improves (walking recall 75.8% → 91.2% with `avg5`); on Dec 3, where it misreads walking almost every time, smoothing makes it slightly worse.
4. **A useful side result:** V22 Rotation reaches 92.8% (worst seed 89.4%) on the Nov 30 clean sessions, which were never used to train it.

**Recommendation:** offer `avg3` as an optional display setting in the dashboard (default off), and keep reporting per-window metrics as the primary result.

## Reproduce

```bash
python research/experiments/temporal_smoothing/evaluate_smoothing.py \
    --dec3 /path/HAR_real_data_20261203/data --v2 /path/HAR_real_data_v2/data
```

The numbers above were first produced with a NumPy re-implementation of the CNN forward pass (no PyTorch available in that environment). It was checked against published results before use: CNN-100k 59.45% on the Dec 3 sessions (`real_data_20261203_all_models.csv`) and V22 Rotation 99.09 / 99.39 / 99.09% on the Dec 3 test pair (`research/experiments/v22_mixed/all_metrics.csv`, same windows), both exact matches. The committed results were then reproduced by running this script unchanged with PyTorch on a MacBook Pro (before PR #5): identical output. This is a re-run of the canonical script, not an independent replication.

Data note: this study uses the Nov 30, Dec 2 and Dec 3 recordings, not the Dec 7/8 recordings. Fewer label changes can also hide genuine transitions, so accuracy and the ~2.6 s transition lag are reported separately.

## Limitations

- One participant's recordings; Dec 3 test sessions were inspected in earlier experiments (development benchmark).
- The Dec 7 new-participant recordings were not available for this study.
- Only CNN models were evaluated; the LSTM baselines are not included.
