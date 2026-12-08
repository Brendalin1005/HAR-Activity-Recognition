"""Diagnostic only: mask already-trained seed-0 models; no retraining."""
import argparse
from pathlib import Path
import torch,pandas as pd
import har_feature_ablation as h
p=argparse.ArgumentParser()
p.add_argument("--dataset",required=True);p.add_argument("--models",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
a=p.parse_args()
torch.set_num_threads(4)
data,*_=h.read_training_archive(a.dataset)
rows=[]
for fam,spec in h.SPECS.items():
    model,*_=h.build_model(spec)
    ck=torch.load(a.models/(fam.upper()+"-100k_seed0.pt"),map_location="cpu",weights_only=True)
    if "state_dict" in ck:ck=ck["state_dict"]
    elif "model" in ck:ck=ck["model"]
    model.load_state_dict(ck,strict=True);model.to(h.DEVICE)
    for group in h.GROUPS:
        x,y=h.mask_group({"val":data["val"]},group)["val"]
        e=h.evaluate(model,x,y,batch_size=128)
        r=dict(family=fam,group=group,seed=0,method="inference_only_no_retraining",val_f1=e["macro_f1"],val_acc=e["acc"],**{"f1_"+c:v for c,v in zip(h.ACTIVITY_NAMES,e["per_class_f1"])})
        rows.append(r);print(r)
pd.DataFrame(rows).to_csv(a.out,index=False)
