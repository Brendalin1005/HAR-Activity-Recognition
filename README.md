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
- A phone recorder and Gradio dashboard (`hf_space/`) for trying the models on real phone recordings.

The selected models score 0.938 (CNN) and 0.922 (LSTM) validation Macro-F1, and 0.920 and 0.900 on the test set in
the first full run. See [docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md) and
[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) for the full results and their caveats.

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
├── demo/              # demo.py and a sample phone recording
├── results/           # demo output (committed) and training output
├── tests/             # pytest tests for src/ and the demo
├── har_project.ipynb  # the full experiment: grids, ablations, test evaluation, latency
├── hf_space/          # Gradio dashboard and phone-browser recorder (see START_APP.md)
├── outputs/           # results, figures and exported models of the notebook run
├── experiments/       # later experiments (V5 to V22), recovered sources, result archives
└── docs/              # architecture, data and evaluation, experiment registry, model card
```

`src/` is the small entry point for running and retraining the models. The notebook and `experiments/` hold the
full research history. `src/model.py` has the same model classes as notebook Section 5.1, so checkpoints work in
both.

## Architecture

The code has three parts that share one model contract: `forward(x)` takes a `(batch, 9, 128)` window and returns 6 logits.

```mermaid
flowchart LR
    subgraph TRAIN["Training: python src/main.py train"]
        direction TB
        UCI["UCI HAR, train split only<br/>data/"] --> SPLIT["Subject-wise split<br/>17 train, 4 validation<br/>utils.py"]
        SPLIT --> NORM["Normalization<br/>statistics from the 17 training subjects"]
        NORM --> FIT["Training loop<br/>utils.py + config.py"]
        MODEL1["CNN and LSTM at about 100k parameters<br/>model.py"] --> FIT
    end

    FIT --> CKPT[("checkpoints/<br/>weights + manifest.json")]

    subgraph INFER["Inference: python demo/demo.py"]
        direction TB
        REC["Phone recording<br/>acc.csv, gyro.csv<br/>demo/sample_recording/"] --> PRE["Preprocessing<br/>resample to 50 Hz, filter, 128-step windows<br/>utils.py"]
        PRE --> PRED["Normalize and predict<br/>main.py"]
        PRED --> OUT["results/<br/>predictions CSV and timeline plots"]
    end

    CKPT --> PRED

    subgraph APP["Dashboard: hf_space/"]
        direction TB
        PHONE["Phone browser recorder<br/>recorder.html"] --> SERVER["Upload, validation, axis calibration<br/>recorder.py, har_core.py"]
        SERVER --> MODELS["14 deployed models<br/>assets/"]
        MODELS --> DASH["Live dashboard and quality warnings<br/>monitor.py"]
    end

    NB["har_project.ipynb<br/>grids, ablations, test evaluation, latency"] -. "exports models" .-> CKPT
    NB -. "sync_model.py" .-> MODELS
```

- `har_project.ipynb` is where models are chosen and the sealed test set is evaluated once. It exports the deployed models.
- `src/` retrains and runs those models without the notebook. Its `train` command never reads the test subjects.
- `hf_space/` is the same preprocessing and model code behind a browser recorder, for real phone recordings with arbitrary orientation.

## Setup

Python 3.11 to 3.13.

```bash
git clone https://github.com/Brendalin1005/HAR-Activity-Recognition.git
cd HAR-Activity-Recognition
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The CPU build of PyTorch is enough and a smaller download:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`. With conda, create an environment with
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
dashboard in `hf_space/`, which calibrates the axes (see [START_APP.md](START_APP.md)).

### Training

```bash
python src/main.py info                           # parameter-matched widths and the training recipe
python src/main.py train --model cnn --seed 0     # downloads UCI HAR (about 60 MB) into data/ on the first run
python src/main.py train --model lstm --seed 0
python src/main.py train --model cnn --quick      # 3-epoch smoke test, about a minute, numbers are meaningless
```

Training prints validation Macro-F1 and writes `checkpoints/<model>_seed<N>.pt` and `results/train_*`. It never
reads the 9 official test subjects; the test set is evaluated once, in the notebook (Section 12). A full run takes a
few minutes on a GPU and longer on a CPU.

### Tests and the full experiment

`pip install pytest && python -m pytest -q tests` runs the tests for `src/`. `python -m pytest -q hf_space/tests`
runs the dashboard tests. The full experiment is `har_project.ipynb`, which takes about 20 minutes on a Colab L4 or
T4 (see `TEAM_HANDOFF.md`).

## Expected output

`python demo/demo.py` prints the accuracy on the labelled windows, then the first rows of the prediction table:

```
CNN   45 labelled windows: accuracy 0.644, Macro-F1 0.491
LSTM  45 labelled windows: accuracy 0.667, Macro-F1 0.513
wrote results/demo_predictions.csv (45 windows)
 window  t_start_s  t_end_s     true pred_cnn  conf_cnn pred_lstm  conf_lstm
      0       0.01     2.57 STANDING STANDING    0.9230  STANDING     0.9423
```

It also saves `results/demo_predictions.csv`, `results/demo_timeline_cnn.png` and
`results/demo_timeline_lstm.png`.

The sample recording is synthetic: a generated sequence of standing, walking and laying. Both models get every
STANDING and LAYING window right. The synthetic walking is mostly labelled WALKING_UPSTAIRS, and that is what pulls
the Macro-F1 down. It says little about accuracy on real data, which is reported in
[docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md).

## Pre-trained models

Each weight file is under 0.5 MB, so the files are stored in the repository.

| Model | File | Parameters |
|---|---|---|
| CNN, 3 dilated residual blocks, kernel 7 | [checkpoints/CNN-100k_seed0.pt](https://github.com/Brendalin1005/HAR-Activity-Recognition/raw/main/checkpoints/CNN-100k_seed0.pt) | 99,702 |
| LSTM, 2 layers, hidden size 89, mean pooling | [checkpoints/LSTM-100k_seed0.pt](https://github.com/Brendalin1005/HAR-Activity-Recognition/raw/main/checkpoints/LSTM-100k_seed0.pt) | 100,220 |

The whole folder is at https://github.com/Brendalin1005/HAR-Activity-Recognition/tree/main/checkpoints. A clone
already has the files, so the demo runs right after setup. They are PyTorch `state_dict` files; `load_pretrained`
in `src/model.py` shows how to load them. The dashboard serves the same files from `hf_space/assets/`, with SHA-256
checksums in `SHA256SUMS`.

## Reproducibility

- Hyperparameters and training setup are all in [`src/config.py`](src/config.py): AdamW, learning rate 2e-3, weight
  decay 1e-4, batch size 256, label smoothing 0.05, gradient clipping at 1.0, ReduceLROnPlateau on validation
  Macro-F1 (factor 0.5, patience 8), and early stopping (patience 25, at most 150 epochs, best weights restored).
  All deep models share this recipe.
- Parameter matching: bisection picks the width that gives about 100k trainable parameters (within 5%).
  `python src/main.py info` prints the result: CNN width 67 (99,702 parameters), LSTM hidden size 89 (100,220).
- Splits are by subject and fixed (seed 42): 17 train, 4 validation, 9 test. Windows overlap by 50%, so a split by
  window would leak. Normalization statistics come from the 17 training subjects only.
- Seeds: model selection used seed 0, the top configurations were rerun with 3 seeds, and the final models used up to 5.
- Models were chosen on validation Macro-F1 only, and the test set was evaluated once.
- The notebook, `outputs/results/` and `docs/` have the full grids, ablations and latency measurements.

## Acknowledgments

- UCI HAR dataset: Anguita, Ghio, Oneto, Parra, Reyes-Ortiz, "A Public Domain Dataset for Human Activity
  Recognition Using Smartphones", ESANN 2013. https://doi.org/10.24432/C54S4K
- PyTorch, NumPy, SciPy, pandas and matplotlib; Gradio for the dashboard.
- Sensor Logger and phyphox, the phone apps whose export formats the dashboard reads.
- EE P 596, University of Washington.
