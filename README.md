# Human Activity Recognition: 1D dilated CNN vs LSTM at a matched parameter budget

Deep-learning course project (EE P 596) · Python / PyTorch · UCI HAR (waist-worn phone, 6 activities)

## Project overview

**Question.** At the same number of trainable parameters (~100k), is a 1D dilated CNN as accurate as an LSTM, and
faster per window? The input is a 2.56 s window (128 steps at 50 Hz) of 9 inertial channels
(body acceleration, gyroscope, total acceleration); the output is one of six activities: walking, walking upstairs,
walking downstairs, sitting, standing, laying.

**What is in the repo**

- A parameter-matched comparison (CNN and LSTM each sized to ~100k parameters by a width solver) with subject-wise
  splits (17 train / 4 validation / 9 test subjects) and one shared training recipe.
- Follow-up experiments: input-channel ablation, rotation augmentation, mixed UCI + phone training, and a phone
  recorder + dashboard (`hf_space/`) for testing the models on real phone recordings.
- Selected models (validation Macro-F1 / test Macro-F1, v1 run): CNN 0.938 / 0.920, LSTM 0.922 / 0.900.
  Details and caveats: [docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md), [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Repository layout

```
├── README.md
├── requirements.txt
├── src/
│   ├── main.py        # Entry point: predict / train / info
│   ├── utils.py       # Data loading, split, training loop, metrics, phone-recording preprocessing
│   ├── model.py       # DilatedResCNN, RNNClassifier, parameter matching, checkpoint loading
│   └── config.py      # All hyperparameters, paths and constants
├── data/              # Placeholder; UCI HAR is downloaded here by `main.py train` (see data/README.md)
├── checkpoints/       # Pre-trained CNN and LSTM weights + manifest.json
├── demo/              # demo.py and a sample phone recording (demo/sample_recording/)
├── results/           # Demo output (committed) and training output
├── tests/             # pytest tests for src/ and the demo
├── har_project.ipynb  # The full experiment (grids, ablations, test evaluation, latency); authoritative record
├── hf_space/          # Gradio dashboard + phone-browser recorder (see START_APP.md)
├── outputs/           # Results, figures and exported models of the full notebook run
├── experiments/       # Later experiments (V5-V22), recovered sources and result archives
└── docs/              # Architecture, data and evaluation, experiment registry, model card
```

`src/` is the clean, self-contained entry point for this submission. The notebook and `experiments/` hold the
complete research history; `src/model.py` contains the same model classes as the notebook (Section 5.1), so
checkpoints are interchangeable.

## Setup

Python 3.11-3.13.

```bash
git clone https://github.com/Brendalin1005/HAR-Activity-Recognition.git
cd HAR-Activity-Recognition
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

CPU-only PyTorch is enough (`pip install torch --index-url https://download.pytorch.org/whl/cpu` keeps the download
small). Optional conda users: `conda create -n har python=3.12 && conda activate har`, then the same `pip install`.

## How to run

**Demo (no dataset or GPU needed, a few seconds on a laptop):**

```bash
python demo/demo.py
```

This loads the pre-trained CNN and LSTM from `checkpoints/`, classifies the 60 s sample recording in
`demo/sample_recording/` (`acc.csv`, `gyro.csv`, `labels.csv`) and writes to `results/`. Equivalent:
`python src/main.py predict --recording <folder with acc.csv, gyro.csv>`.
Your own recording needs `acc.csv` (accelerometer **including gravity**, m/s²) and `gyro.csv` (deg/s), both with
columns `t,x,y,z` (t in seconds), recorded with the phone in the UCI orientation; `labels.csv`
(`start_s,end_s,activity`) is optional. For arbitrary phone orientations and formats (Sensor Logger, phyphox), use
the dashboard in `hf_space/`, which calibrates the axes ([START_APP.md](START_APP.md)).

**Training (reproduces the training recipe on the UCI HAR training subjects):**

```bash
python src/main.py info                              # parameter-matched widths and the training recipe
python src/main.py train --model cnn --seed 0        # downloads UCI HAR (~60 MB) into data/ on first run
python src/main.py train --model lstm --seed 0
python src/main.py train --model cnn --quick         # 3-epoch smoke test (~1 min), numbers are meaningless
```

Training reports **validation** Macro-F1 only and writes `checkpoints/<model>_seed<N>.pt` and
`results/train_*`. It never reads the 9 official test subjects (the test set is evaluated once, in the notebook,
Section 12). A full run takes a few minutes on a GPU and longer on CPU.

**Tests:** `pip install pytest && python -m pytest -q tests` (and `python -m pytest -q hf_space/tests` for the dashboard).

**Full experiment:** `har_project.ipynb` (Colab L4/T4, ~20 min from scratch; see `TEAM_HANDOFF.md` and `AGENTS.md`).

## Expected output

`python demo/demo.py` prints per-model accuracy on the labelled windows and the first windows of the prediction table:

```
CNN   45 labelled windows: accuracy 0.644, Macro-F1 0.491
LSTM  45 labelled windows: accuracy 0.667, Macro-F1 0.513
wrote results/demo_predictions.csv (45 windows)
 window  t_start_s  t_end_s     true pred_cnn  conf_cnn pred_lstm  conf_lstm
      0       0.01     2.57 STANDING STANDING    0.9230  STANDING     0.9423
```

and creates `results/demo_predictions.csv`, `results/demo_timeline_cnn.png` and `results/demo_timeline_lstm.png`.
The sample recording is **synthetic** (a generated standing / walking / laying sequence). Both models classify
STANDING and LAYING correctly; the synthetic WALKING segment is mostly predicted as WALKING_UPSTAIRS, so the
low Macro-F1 above reflects the crude synthetic walking signal, not the models' accuracy on real data. Real-phone
results are in [docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md).

## Pre-trained models

The trained weights are small (< 0.5 MB each) and are stored in this repository:

| Model | Link | Parameters |
|---|---|---|
| CNN (3 dilated residual blocks, kernel 7) | [checkpoints/CNN-100k_seed0.pt](https://github.com/Brendalin1005/HAR-Activity-Recognition/raw/main/checkpoints/CNN-100k_seed0.pt) | 99,702 |
| LSTM (2 layers, hidden 89, mean pooling) | [checkpoints/LSTM-100k_seed0.pt](https://github.com/Brendalin1005/HAR-Activity-Recognition/raw/main/checkpoints/LSTM-100k_seed0.pt) | 100,220 |

Folder: https://github.com/Brendalin1005/HAR-Activity-Recognition/tree/main/checkpoints. A clone already contains
them, so the demo works out of the box. Format: PyTorch `state_dict`; load as in `src/model.py:load_pretrained`.
The checkpoint folder is also served by the dashboard (`hf_space/assets/`, SHA-256 in `SHA256SUMS`).

## Reproducibility

- **Hyperparameters and training setup:** everything is in [`src/config.py`](src/config.py): AdamW, lr 2e-3, weight
  decay 1e-4, batch 256, label smoothing 0.05, gradient clipping 1.0, ReduceLROnPlateau on validation Macro-F1
  (factor 0.5, patience 8), early stopping (patience 25, max 150 epochs, best weights restored).
  One recipe is shared by every deep model; no per-model tuning.
- **Parameter matching:** CNN and LSTM widths are solved by bisection to ~100k trainable parameters (±5%);
  `python src/main.py info` prints them (CNN width 67 = 99,702; LSTM hidden 89 = 100,220).
- **Splits:** subject-wise, fixed (seed 42): 17 train / 4 validation / 9 test subjects. Windows overlap by 50%, so a
  window-level split would leak. Normalization statistics come from the 17 training subjects only.
- **Seeds:** model selection used seed 0, top configs 3 seeds, final models up to 5 seeds (`SEED_BASE`, notebook Section 1.3).
- **Model selection** used validation Macro-F1 only; the test set was evaluated once.
- The notebook, `outputs/results/` and `docs/` hold the full grids, ablations and latency measurements.

## Acknowledgments

- **UCI HAR dataset:** Anguita, Ghio, Oneto, Parra, Reyes-Ortiz, *A Public Domain Dataset for Human Activity
  Recognition Using Smartphones*, ESANN 2013. https://doi.org/10.24432/C54S4K
- PyTorch, NumPy, SciPy, pandas, matplotlib; Gradio for the dashboard.
- Phone recording apps used for data collection: Sensor Logger and phyphox (formats supported by the dashboard).
- Course: EE P 596, University of Washington.
