"""Demo: load the pre-trained CNN and LSTM and classify the sample phone recording.

    python demo/demo.py

Input : demo/sample_recording/ (acc.csv, gyro.csv, labels.csv; 60 s synthetic recording: STANDING, WALKING, LAYING)
Output: results/demo_predictions.csv, results/demo_timeline_cnn.png, results/demo_timeline_lstm.png
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from main import predict_recording  # noqa: E402

if __name__ == "__main__":
    rec = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "demo" / "sample_recording"
    table = predict_recording(rec)
    print(table.head(8).to_string(index=False))
