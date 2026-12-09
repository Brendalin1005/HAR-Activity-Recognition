"""Evaluate frozen dashboard models on independently recorded sessions.
Run from repository root: python experiments/external_20261207/evaluate.py /path/to/own_data
No fitting, calibration changes, or dataset-specific tuning.
"""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, confusion_matrix
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'demo' / 'hf_space'))
import har_core as h

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('recordings', type=Path)
    ap.add_argument('--out', type=Path, default=Path('external_metrics.csv'))
    a = ap.parse_args()
    torch.set_num_threads(1)
    frames = []
    for d in sorted(a.recordings.iterdir()):
        if not (d / 'labels.csv').exists(): continue
        files = [str(d / f) for f in ('acc.csv', 'gyro.csv', 'labels.csv')]
        rec, _ = h.load_recording(h.collect_files(files), 'generic', 'android')
        W, centers = h.preprocess_recording(rec)
        labels = pd.read_csv(d / 'labels.csv')
        y = h.labels_at(h.parse_labels(labels), centers)
        df = pd.DataFrame({'true': y, 'strict': False, 'no_calibration': False})
        start, end = centers - h.WIN / (2*h.FS), centers + h.WIN / (2*h.FS)
        for r in labels.itertuples():
            mask = (y == h.ACTIVITY_NAMES.index(r.activity)) & (start >= r.start_s + 1) & (end <= r.end_s - 1)
            df.loc[mask, 'strict'] = True
            df.loc[mask & ((start >= 10) if r.start_s == 0 else True), 'no_calibration'] = True
        for name in h.MODEL_NAMES:
            df[name] = h.predict_batched(h.get_model(name), W)[0]
        frames.append(df[df.true >= 0])
    df = pd.concat(frames, ignore_index=True)
    rows = []
    for protocol, sub in [('center_label', df), ('strict', df[df.strict]), ('strict_no_calibration', df[df.no_calibration])]:
        for name in h.MODEL_NAMES:
            y,p = sub.true.to_numpy(),sub[name].to_numpy()
            cm = confusion_matrix(y,p,labels=range(6))
            rec=np.divide(cm.diagonal(),cm.sum(1),out=np.full(6,np.nan),where=cm.sum(1)>0)
            rows.append(dict(protocol=protocol,model=name,family=name.rsplit('-s',1)[0] if '-s' in name else name,n=len(y),accuracy=(y==p).mean(),macro_f1=f1_score(y,p,labels=np.unique(y),average='macro',zero_division=0),**dict(zip(h.ACTIVITY_NAMES,rec))))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out,index=False)
    print(pd.DataFrame(rows).groupby(['protocol','family'])[['accuracy','macro_f1']].mean())
if __name__=='__main__': main()
