# Human activity recognition: 1D dilated CNN vs LSTM at the same parameter count

EE P 596 course project. Python, PyTorch, UCI HAR (phone worn at the waist, 6 activities).

## Project overview

The question: with both models at about 100k trainable parameters, does a 1D dilated CNN reach the accuracy of an
LSTM, and is it faster per window? The input is a 2.56 s window (128 steps at 50 Hz) of 9 inertial channels (body
acceleration, gyroscope, total acceleration). The output is one of six activities: walking, walking upstairs,
walking downstairs, sitting, standing, laying.

The repo contains:

- The parameter-matched comparison. A width solver sizes the CNN and the LSTM to the same budget, the split is by
  subject (17 train, 4 validation, 9 test), and every deep model uses one training recipe.
- Later experiments: input-channel ablation, rotation augmentation, and mixed UCI and phone training.
- A phone recorder and Gradio dashboard (`demo/hf_space/`) for trying the models on real phone recordings.

The selected models score 0.938 (CNN) and 0.922 (LSTM) validation Macro-F1, and 0.920 and 0.900 on the test set in
the first full run. See [research/docs/PROJECT_OVERVIEW.md](research/docs/PROJECT_OVERVIEW.md) and
[research/docs/EXPERIMENTS.md](research/docs/EXPERIMENTS.md) for the full results and their caveats.

## Repository layout

```
├── README.md
├── requirements.txt
├── src/
│   ├── main.py        # entry point: predict, train, info
│   ├── utils.py       # data loading, split, training loop, metrics, phone-recording preprocessing
│   ├── model.py       # DilatedResCNN, RNNClassifier, parameter matching, checkpoint loading
│   └── config.py      # hyperparameters, paths, constants
├── data/              # placeholder; UCI HAR is downloaded here by `main.py train`
├── checkpoints/       # pre-trained CNN and LSTM weights and manifest.json
├── demo/
│   ├── demo.py            # command-line demo: pre-trained models on a sample recording
│   ├── sample_recording/  # acc.csv, gyro.csv, labels.csv
│   ├── hf_space/          # web demo: phone recorder and live dashboard (Gradio)
│   └── START_APP.md       # how to start the web demo
├── results/           # demo output (committed) and training output
├── tests/             # pytest tests for src/ and the demo
├── research/          # the research record behind the project
│   ├── har_project.ipynb  # the full experiment: grids, ablations, test evaluation, latency
│   ├── outputs/           # results, figures and exported models of the notebook run
│   ├── experiments/       # later experiments (V5 to V22), recovered sources, result archives
│   ├── docs/              # project overview and results, data and evaluation rules, experiment registry
│   ├── scripts/           # asset check and the script that draws the architecture figure
│   └── SECURITY.md        # data handling rules
├── AGENTS.md          # rules for coding assistants working in this repo
└── .github/           # CI
```

`src/` is the small entry point for running and retraining the models. The notebook and `research/experiments/` hold the
full research history. `src/model.py` has the same model classes as notebook Section 5.1, so checkpoints work in
both.

## Architecture

The code has three parts (training, the demo, and the phone dashboard) that share one model contract: `forward(x)` takes a `(batch, 9, 128)` window and returns 6 logits.

![Architecture: training, inference and dashboard](research/docs/architecture.png)

- `research/har_project.ipynb` is where models are chosen and the sealed test set is evaluated once. It exports the deployed models.
- `src/` retrains and runs those models without the notebook. Its `train` command never reads the test subjects.
- `demo/hf_space/` runs on a computer. The phone only records the motion sensors in a browser page and shows the result. The server on the computer preprocesses the upload, runs the 14 deployed models and sends the result back to the phone and to the live dashboard.
- `demo/demo.py` runs the same preprocessing and models on the sample recording and writes files to `results/`.

## Setup

Python 3.11 to 3.13.

```bash
git clone https://github.com/Brendalin1005/HAR-Activity-Recognition.git
cd HAR-Activity-Recognition
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The demo and the dashboard run on the CPU build of PyTorch, which is a smaller download:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`. The models in this repo were trained on a GPU
(see Reproducibility); install a CUDA build of PyTorch if you want to retrain at the same speed. With conda, create an environment with
`conda create -n har python=3.12`, activate it, and run the same `pip install`.

## How to run

### Demo

```bash
python demo/demo.py
```

It needs no dataset and no GPU, and finishes in a few seconds. The script loads the pre-trained CNN and LSTM from
`checkpoints/`, classifies the 60 s recording in `demo/sample_recording/`, and writes the results to `results/`.
`python src/main.py predict --recording <folder>` does the same for another folder.

A recording folder needs `acc.csv` (accelerometer including gravity, in m/s²) and `gyro.csv` (deg/s), both with
columns `t,x,y,z` and `t` in seconds. The phone must be oriented like the UCI phone. `labels.csv`
(`start_s,end_s,activity`) is optional. For other orientations and for Sensor Logger or phyphox exports, use the
dashboard in `demo/hf_space/`, which calibrates the axes (see [demo/START_APP.md](demo/START_APP.md)).

### Training

```bash
python src/main.py info                           # parameter-matched widths and the training recipe
python src/main.py train --model cnn --seed 0     # downloads UCI HAR (about 60 MB) into data/ on the first run
python src/main.py train --model lstm --seed 0
python src/main.py train --model cnn --quick      # 3-epoch smoke test, about a minute, numbers are meaningless
```

Training uses a CUDA GPU when one is available and falls back to the CPU. It prints validation Macro-F1 and writes
`checkpoints/<model>_seed<N>.pt` and `results/train_*`. It never reads the 9 official test subjects; the test set is
evaluated once, in the notebook (Section 12). A full run takes a few minutes on a GPU and longer on a CPU.

### Tests and the full experiment

`pip install pytest && python -m pytest -q tests` runs the tests for `src/`. `python -m pytest -q demo/hf_space/tests`
runs the dashboard tests. The full experiment is `research/har_project.ipynb`, which takes about 20 minutes on a Colab L4 or
T4 (see `AGENTS.md` for the rules to keep).

## Expected output

`python demo/demo.py` prints the accuracy on the labelled windows, then the first rows of the prediction table:

```
CNN   45 labelled windows: accuracy 0.644, Macro-F1 0.491
LSTM  45 labelled windows: accuracy 0.667, Macro-F1 0.513
wrote results/demo_predictions.csv (45 windows)
```

`results/demo_predictions.csv` has one row per 2.56 s window. An excerpt (windows 0, 1 and 16):

| window | t_start_s | t_end_s | true | pred_cnn | conf_cnn | pred_lstm | conf_lstm |
|---:|---:|---:|---|---|---:|---|---:|
| 0 | 0.01 | 2.57 | STANDING | STANDING | 0.9230 | STANDING | 0.9423 |
| 1 | 1.29 | 3.85 | STANDING | STANDING | 0.9250 | STANDING | 0.9422 |
| 16 | 20.49 | 23.05 | WALKING | WALKING_UPSTAIRS | 0.7066 | WALKING_UPSTAIRS | 0.8421 |

The demo also saves `results/demo_timeline_cnn.png` and `results/demo_timeline_lstm.png`.

The sample recording is synthetic: a generated sequence of standing, walking and laying. Both models get every
STANDING and LAYING window right. The synthetic walking is mostly labelled WALKING_UPSTAIRS, and that is what pulls
the Macro-F1 down. It says little about accuracy on real data, which is reported in
[research/docs/PROJECT_OVERVIEW.md](research/docs/PROJECT_OVERVIEW.md).

## Pre-trained models

Each weight file is under 0.5 MB, so the files are stored in the repository.

| Model | File | Parameters |
|---|---|---|
| CNN, 3 dilated residual blocks, kernel 7 | [checkpoints/CNN-100k_seed0.pt](https://github.com/Brendalin1005/HAR-Activity-Recognition/raw/main/checkpoints/CNN-100k_seed0.pt) | 99,702 |
| LSTM, 2 layers, hidden size 89, mean pooling | [checkpoints/LSTM-100k_seed0.pt](https://github.com/Brendalin1005/HAR-Activity-Recognition/raw/main/checkpoints/LSTM-100k_seed0.pt) | 100,220 |

**Download link (Google Drive):** https://drive.google.com/drive/folders/17Hvuwhk8LibrPGFrLrWvPLVlh8NIVw0Q?usp=sharing
holds the same files as `checkpoints/`, plus the final real-phone models described below. To use a downloaded file,
put it in `checkpoints/` (the demo reads `checkpoints/CNN-100k_seed0.pt` and `checkpoints/LSTM-100k_seed0.pt`).

The whole folder is also at https://github.com/Brendalin1005/HAR-Activity-Recognition/tree/main/checkpoints. A clone
already has the files, so the demo runs right after setup. They are PyTorch `state_dict` files; `load_pretrained`
in `src/model.py` shows how to load them. The dashboard serves the same files from `demo/hf_space/assets/`, with SHA-256
checksums in `SHA256SUMS`.

### Final real-phone model (V22)

The models above answer the CNN-vs-LSTM question on UCI HAR. For our own phone recordings, the final candidate is
V22: a small 1D CNN (about 10k parameters) trained on UCI plus our phone sessions in equal shares, with random rotation
augmentation. It comes in two variants, each trained with seeds 0–2:

| Variant | Files | Input |
|---|---|---|
| V22 Rotation | `V22-Mixed-Rotation-CNN-s0/s1/s2.pt` | 9 raw channels (10,026 parameters) |
| V22 Hybrid | `V22-Mixed-Hybrid-CNN-s0/s1/s2.pt` | 18 channels: raw plus orientation-invariant features (10,323 parameters) |

The files are in [`demo/hf_space/assets/`](demo/hf_space/assets/) and in the Google Drive folder above; the dashboard
in `demo/hf_space/` loads them (see `phone_models_v22.py`). Mean over three seeds, V22 Rotation reaches 99.3%
macro-F1 on the two held-out Dec 3 phone sessions, 93.3% on a second person's recordings (Dec 7; the original
CNN-100k scores 62.4%) and 89.4% on the UCI test set. Phone results come from few participants and are exploratory.
Details: [`research/experiments/v22_mixed/`](research/experiments/v22_mixed/) and
[`research/experiments/external_20261207/`](research/experiments/external_20261207/).

## Reproducibility

- Hyperparameters and training setup are all in [`src/config.py`](src/config.py): AdamW, learning rate 2e-3, weight
  decay 1e-4, batch size 256, label smoothing 0.05, gradient clipping at 1.0, ReduceLROnPlateau on validation
  Macro-F1 (factor 0.5, patience 8), and early stopping (patience 25, at most 150 epochs, best weights restored).
  All deep models share this recipe.
- Parameter matching: bisection picks the width that gives about 100k trainable parameters (within 5%).
  `python src/main.py info` prints the result: CNN width 67 (99,702 parameters), LSTM hidden size 89 (100,220).
- Splits are by subject and fixed (seed 42): 17 train, 4 validation, 9 test. Windows overlap by 50%, so a split by
  window would leak. Normalization statistics come from the 17 training subjects only.
- Training hardware: the first full run (CNN and LSTM grids, ablations, final models) was trained on a Google Colab
  NVIDIA L4 GPU with mixed precision (AMP); the environment is saved in `research/outputs/results/env.json`. The locked
  optimized models (V5, V6, V2) were evaluated on a Tesla T4
  (`research/experiments/locked_uci_test/final_results/environment.json`). `python src/main.py train` trains in full fp32
  without AMP, so a rerun gives close but not identical numbers. Latency is measured separately on a single CPU thread.
- Seeds: model selection used seed 0, the top configurations were rerun with 3 seeds, and the final models used up to 5.
- Models were chosen on validation Macro-F1 only, and the test set was evaluated once.
- The notebook, `research/outputs/results/` and `research/docs/` have the full grids, ablations and latency measurements.

## Acknowledgments

- UCI HAR dataset: Anguita, Ghio, Oneto, Parra, Reyes-Ortiz, "A Public Domain Dataset for Human Activity
  Recognition Using Smartphones", ESANN 2013. https://doi.org/10.24432/C54S4K
- PyTorch, NumPy, SciPy, pandas and matplotlib; Gradio for the dashboard.
- Sensor Logger and phyphox, the phone apps whose export formats the dashboard reads.
- EE P 596, University of Washington.
