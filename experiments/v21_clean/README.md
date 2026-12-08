# HAR Dec-03-only clean session benchmark (V21)
This experiment excludes all older recordings and Dec-03 170938 (near-stationary signal in labeled walking interval). Train: 165130, 165706, 170310, 171621, 174323, 174841 (893 filtered windows). Validation: 172703 (164). Test: 173318, 173818 (328). All recording IDs are from 2026-12-03. The same participant's previously inspected test sessions are a development benchmark, not independent external validation. No UCI training samples. The original phone preprocessing is unchanged. Training-only filtering excludes activity boundary-crossing windows and sensor-gap windows with 1-s padding; validation/test use center labels for comparability.
## Configurations
- full: original nine input channels, no augmentation.
- rotation: one proper 3D rotation, shared across all sensor vectors and time points, 50% of training windows, random axis and angle 0–90 degrees; before normalization.
- hybrid: concatenate original 9 channels with 9 gravity-relative invariant features (magnitude, signed vertical, horizontal magnitude for body acceleration, gyro, total acceleration), same rotation augmentation. Width adjusted to ~10k parameters.
Model selection: validation macro-F1 only, three seeds 0–2, max 80 epochs, patience 15, AdamW lr .002 wd .001, batch 64, inverse-frequency weighted CE, gradient clip 1. All normalizations fit only on original training features.
Synthetic robustness evaluation: rotation of preprocessed test windows, fixed +/- rotations around each of three axes, at 10/30/60/90 degrees, unrotated 0 degrees. Mean across axes, signs and seeds. This is not equivalent to changing phone placement or collecting new data.
## Reproduce
Use extracted HAR_real_data_20261203.zip (including code/ and data/), Python with NumPy, pandas, SciPy, sklearn, PyTorch. 
```bash
python train_clean.py --family cnn --data /path/HAR_real_data_20261203 --out cnn_output
python train_clean.py --family lstm --data /path/HAR_real_data_20261203 --out lstm_output
```
CPU or CUDA automatically selected. Each output folder includes per-seed model checkpoints (weights and feature normalization), split counts, metrics, predictions, synthetic rotation test and summary. For CNN use DilatedResCNN(width,3,7,'exp',.1,in_ch=in_ch); LSTM use RNNClassifier(width,'lstm',2,False,'mean',0.,in_ch=in_ch). Apply feature transform and checkpoint normalization exactly as train_clean.py; no random rotation during normal inference.
