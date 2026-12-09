# results/

Generated output. The committed files are what `python demo/demo.py` produces:

- `demo_predictions.csv`: one row per 2.56 s window, with the true label, and the predicted activity and
  confidence of the CNN and the LSTM
- `demo_timeline_cnn.png` and `demo_timeline_lstm.png`: predicted activity over time

`python src/main.py train` also writes `train_history_*.csv`, `train_curve_*.png` and `train_summary_*.json`.

Results of the full research run (grids, test-set evaluation, latency, phone studies) are in `research/outputs/results/` and
`research/experiments/`. `research/docs/EXPERIMENTS.md` lists them.
