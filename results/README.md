# results/

Generated output. Committed files are the expected output of the demo (`python demo/demo.py`):

- `demo_predictions.csv`: one row per 2.56 s window: true label, predicted activity and confidence for CNN and LSTM
- `demo_timeline_cnn.png`, `demo_timeline_lstm.png`: predicted activity over time

`python src/main.py train` additionally writes `train_history_*.csv`, `train_curve_*.png` and `train_summary_*.json`.

Results of the full research run (grids, test-set evaluation, latency, phone studies) are in `outputs/results/` and
`experiments/`; see `docs/EXPERIMENTS.md`.
