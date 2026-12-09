# checkpoints/

Pre-trained weights (`state_dict` only, load with `torch.load(..., weights_only=True)`).

| File | Model | Trainable parameters | Validation Macro-F1 | Test Macro-F1 (3-5 seed mean, v1 notebook run) |
|---|---|---|---|---|
| `CNN-100k_seed0.pt` | 1D dilated residual CNN (3 blocks, kernel 7, exponential dilation, 67 channels) | 99,702 | 0.9375 | 0.920 |
| `LSTM-100k_seed0.pt` | 2-layer LSTM, hidden 89, mean pooling | 100,220 | 0.9219 | 0.900 |

`manifest.json` holds the model widths, parameter counts and the per-channel normalization statistics (computed on the
17 training subjects only) that inference needs. These are the same files the dashboard serves from
`hf_space/assets/` (checksums in `hf_space/assets/SHA256SUMS`).

**Download link (pre-trained models):**
https://github.com/Brendalin1005/HAR-Activity-Recognition/tree/main/checkpoints
(each file is under 0.5 MB, so they are stored in the repository itself; a clone already contains them).

`python src/main.py train` writes new checkpoints here as `<model>_seed<N>.pt`.
