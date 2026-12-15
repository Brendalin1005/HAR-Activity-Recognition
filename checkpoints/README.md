# checkpoints/

Pre-trained weights, saved as a `state_dict` (load with `torch.load(..., weights_only=True)`).

| File | Model | Parameters | Validation Macro-F1 | Test Macro-F1 (seed mean, first full run) |
|---|---|---|---|---|
| `CNN-100k_seed0.pt` | 1D dilated residual CNN, 3 blocks, kernel 7, exponential dilation, 67 channels | 99,702 | 0.9375 | 0.920 |
| `LSTM-100k_seed0.pt` | 2-layer LSTM, hidden size 89, mean pooling | 100,220 | 0.9219 | 0.900 |

`manifest.json` has the model widths, parameter counts and the per-channel normalization statistics that inference
needs. The statistics come from the 17 training subjects only. The dashboard serves the same files from
`demo/hf_space/assets/`, with checksums in `demo/hf_space/assets/SHA256SUMS`.

Download (Google Drive): https://drive.google.com/drive/folders/17Hvuwhk8LibrPGFrLrWvPLVlh8NIVw0Q?usp=sharing

Also in the repository: https://github.com/Brendalin1005/HAR-Activity-Recognition/tree/main/checkpoints. Each file is under
0.5 MB, so they live in the repository and a clone already has them.

`python src/main.py train` saves new checkpoints here as `<model>_seed<N>.pt`.
