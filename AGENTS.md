# AGENTS.md: HAR course project

Deep-learning course project: human activity recognition on UCI HAR (waist-worn phone, 9 inertial
channels, 128-step windows at 50 Hz, 6 classes). Research question: at a **matched parameter budget**,
is a 1D dilated CNN as accurate as an LSTM, and faster per window? For the human workflow (running in
Colab, what to hand back), read `TEAM_HANDOFF.md`.

**To run the phone data-collection app** (install, launch with a share link, hand out the recorder and
dashboard links), follow `START_APP.md`.

## Status (updated 2026-12-02)

**Current: real-phone evaluation.** The app (`hf_space/`) runs 14 models (2026-12-07: CNN-100k, LSTM-100k and the teammate's V18/V21/V22 phone CNNs; the full set of 39 is in `assets/manifest_all39.json`). Earlier it ran the owner's round-1 models, the
teammate's locked V5-CNN / V6-CNN / V2-LSTM and the V9 candidates (V9 A = walking amplitude augmentation, C0 =
matched controls, V7 E0 = older controls). On the owner's 3 clean recordings (one person, no stairs) static
postures are ≥ 96% for nearly all models; walking is the weak, seed-dependent class (results in
`outputs/results/real_data_*.csv`). V9 A mainly reduces the seed spread on walking. Those recordings informed the
V7–V9 design, so V9 needs new independent recordings (more people, stairs, normal and slow walking) to confirm it:
collect them with the app (`START_APP.md`) and score with `hf_space/evaluate_real_data.py`, comparing all five
A seeds with all five C0 seeds (mean, SD, worst seed), never a hand-picked seed.

**Earlier (2026-11-26):**

**Done: baseline v1.** Full run on a Colab L4 (batch 256, lr 2e-3, patience 25):
- 30-config dilated-CNN grid (layers × kernel × dilation) and 8-config LSTM grid, all at ~100k params,
  top 3 re-run with 3 seeds; input-window ablation (32–128 steps); budgets 10k/30k/100k/300k; GRU,
  vanilla RNN, BiLSTM extras; SVM/LogReg on the 561 hand-crafted features.
- Selected: CNN `cnn_L3_k7_exp` (3 blocks, kernel 7, exponential dilation, 67 channels) and LSTM
  `lstm_n2_mean_do0.0` (2 layers, hidden 89, mean pooling).
- **Scores to beat (validation Macro-F1, 3-seed mean): CNN 0.9300, LSTM 0.9158.** Test-set results and
  latency are in `outputs/results/final_summary.csv`; the test set has already been
  evaluated once, so treat those numbers as the v1 reference only.
- Self-collected-data pipeline (Section 14) and phone recorder app (`hf_space/`) are built and tested; they
  use the models exported in Section 12.4.

**Next: model improvement (round 2), owned by the teammate.**
1. Improve the CNN and/or LSTM in Sections 5–11 (architecture, grids, `TRAIN_CFG`, regularization,
   augmentation of the training windows), judged on validation Macro-F1 and keeping the invariants below.
   The weakest point is SITTING ↔ STANDING (per-class F1 ≈ 0.80–0.85; others ≥ 0.90).
   Optional, robustness to how users wear the phone: phone recordings showed that a phone turning ~30° in a
   loose waist bag makes WALKING look like SITTING, and correcting it at inference time breaks SITTING (part of
   the UCI sit/stand cue is the same tilt). Training-time rotation augmentation is the place to try it; keep the
   angles small (sit vs stand differ by ~15°) and judge on validation Macro-F1.
2. Record every idea tried with its validation score (short table) for the report.
3. One final full run on a GPU (this evaluates the test set once and re-exports `outputs/models/`).
4. Hand back the executed notebook and `outputs/` (see `TEAM_HANDOFF.md`).

**After that (project owner):** `python hf_space/sync_model.py <outputs>/models`, restart the app,
collect phone recordings with the recorder, run Section 14 on `own_data/`, write the report.

## Layout

- `src/` (`main.py`, `utils.py`, `model.py`, `config.py`), `demo/`, `checkpoints/`, `results/`, `data/`, `tests/`: course-submission structure (EE P 596 "Project Codebase"); see `README.md`. `src/model.py` duplicates the model classes of notebook Section 5.1 and `hf_space/har_core.py`: keep all three in sync, and refresh `checkpoints/` when the deployed `CNN-100k`/`LSTM-100k` change (`tests/test_src.py` checks they match `hf_space/assets/`).
- `har_project.ipynb`: the single deliverable; all experiment code lives here. Sections 1–15; every
  code cell starts with `# @title N.M …` followed by a `# WHAT:` comment block.
- `outputs/`: results of the latest full run (`results/`, `figures/`, `models/` = deployed models +
  `manifest.json`). `outputs/runs/` is the training cache (gitignored).
- `hf_space/`: Gradio app + phone-browser recorder that runs the deployed models on phone recordings.
- `../materials/design-notes/` (`plan.md`, `tasks/`): original design notes (historical; the notebook is authoritative).

## Invariants

These keep the results valid. Hold every one of them in every change:

1. **The test set is sealed.** `_TEST_RAW` is read only inside `evaluate_test_once()` (Section 12.0),
   apart from sample counts in Sections 3–4. All model choices (architecture, grids, `TRAIN_CFG`,
   which model to deploy) are made on validation Macro-F1. While iterating, execute only up to the end of
   Section 11.
2. **Subject-wise split stays fixed**: 17 train / 4 validation / 9 test subjects (Section 4, seed 42).
   Windows overlap by 50%, so any window-level split leaks.
3. **Normalization statistics come from the 17 training subjects only** (`NORM_MEAN`, `NORM_STD`).
4. **Parameter matching**: every CNN/RNN is sized by `solve_width()` to its budget (±5%); the CNN and
   the RNN being compared share a budget. Report `n_params` and MACs with every result.
5. **One shared `TRAIN_CFG`** for all deep models; tuning one family more than the other must be stated
   in the notebook's discussion.
6. **Model contract**: `forward(x)` takes `(batch, 9, T)` and returns 6 logits; deployed models use
   `T = 128`.

## Gotchas

- **Cache key ≠ code.** `run_key()` hashes architecture, budget, window, seed, `TRAIN_CFG` and the QUICK
  flag, not the source code. After changing a model class or `train_model()` without changing those,
  increment `CACHE_VERSION` (Section 1.3), otherwise stale runs are reused.
- **New model family**: register it in `_build_fn` (Section 5.2) so the export in 12.4 can rebuild it,
  and add the same class plus a branch in `_builder()` in `hf_space/har_core.py`.
- **Deployment path**: Section 12.4 writes `outputs/models/` (`DEPLOY_MODELS`, `DEPLOY_SEED`);
  Section 14 loads only that export; `python hf_space/sync_model.py` copies it into the app (it rejects
  QUICK exports). Keep the manifest fields that `har_core.py` reads.
- **Results in prose come from code.** The Section 15 summary is generated from result variables; write
  new findings the same way so numbers never drift from the run.
- **Editing the notebook**: change cell sources only, keep the `# @title N.M` first line and the
  `# WHAT:` block current, and refresh outputs by re-executing (never edit outputs by hand).

## Verify a change

1. Smoke run (≈1 min, numbers meaningless). In Colab set `FORCE_QUICK = True` in cell 1.1, or locally:
   ```bash
   HAR_QUICK=1 HAR_OUTPUT_DIR=/tmp/har_quick python -c "import nbformat, nbclient; nb = nbformat.read('har_project.ipynb', 4); nbclient.NotebookClient(nb, timeout=1800).execute(); nbformat.write(nb, '/tmp/har_quick.ipynb')"
   ```
   Done when it finishes with zero error outputs.
2. If `hf_space/` or the export format changed: `cd hf_space && python -m pytest -q tests`. Done when
   all tests pass.
3. Full run on a CUDA GPU (Colab L4/T4, ~20 min from scratch) before results are reported.
