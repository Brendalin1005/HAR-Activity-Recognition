"""V7 real-world robustness: run in Colab with T4. No official test or real data used for selection."""
from __future__ import annotations
import argparse, copy, hashlib, json, os, random, shutil, sys, time, urllib.request, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, recall_score
from augmentation import RECIPES, transform

P=argparse.ArgumentParser()
P.add_argument("--real", type=Path, default=Path("/content/HAR_real_data_v1"))
P.add_argument("--data", type=Path, default=Path("/content/uci_har"))
P.add_argument("--out", type=Path, default=Path("/content/HAR_V7_results"))
P.add_argument("--epochs", type=int, default=70)
P.add_argument("--patience", type=int, default=15)
P.add_argument("--families", nargs="+", default=["V5-CNN","V6-CNN","LSTM-100k"])
P.add_argument("--all-recipes", action="store_true", help="all 7 recipes x 3 seeds per architecture")
P.add_argument("--smoke", action="store_true", help="synthetic data only, no external evaluation or export")
P.add_argument("--cpu", action="store_true")
a=P.parse_args()
if a.smoke: a.out = a.out.with_name(a.out.name + "_SMOKE")
a.out.mkdir(parents=True,exist_ok=True)
if not (a.real/"code/har_core.py").exists(): raise SystemExit("Extract HAR_real_data_v1.zip and pass its inner HAR_real_data_v1 directory via --real.")
sys.path.insert(0,str(a.real.resolve()/"code"))
import har_core as h
from evaluate_real_data import load_windows, scores
DEVICE=torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
torch.set_num_threads(1)
print("Device:",DEVICE,flush=True)
if DEVICE.type=="cpu" and not a.smoke: print("WARNING: full experiment can be slow on CPU.",flush=True)
mu=h.NORM_MEAN; sd=h.NORM_STD
specs={x["name"]:x for x in h.MANIFEST["models"]}
train_ids=[1,5,6,7,8,11,14,15,17,19,21,25,26,27,28,29,30]
val_ids=[3,16,22,23]
seeds=[0] if a.smoke else [0,1,2]
recipes=["E0","E6"] if a.smoke else list(RECIPES)
def dump(obj,p):
    t=p.with_suffix(p.suffix+".tmp"); t.write_text(json.dumps(obj,indent=2)); t.replace(p)
def find_train():
    def find():
        return next((p.parent for p in a.data.rglob("subject_train.txt") if (p.parent/"Inertial Signals").exists()),None)
    root=find()
    if root: return root
    a.data.mkdir(parents=True,exist_ok=True)
    z=a.data/"uci_har.zip"
    if not z.exists():
        urllib.request.urlretrieve("https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",z)
    with zipfile.ZipFile(z) as f: f.extractall(a.data)
    for p in a.data.rglob("UCI HAR Dataset.zip"):
        with zipfile.ZipFile(p) as f: f.extractall(p.parent)
    root=find()
    if root is None: raise FileNotFoundError("UCI HAR training directory not found")
    return root
if a.smoke:
    rr=np.random.default_rng(12)
    Xtr=rr.normal(size=(48,9,128)).astype(np.float32)*sd+mu
    Xva=rr.normal(size=(24,9,128)).astype(np.float32)*sd+mu
    ytr=np.arange(48)%6; yva=np.arange(24)%6
else:
    root=find_train()
    raw=np.stack([np.loadtxt(root/"Inertial Signals"/f"{c}_train.txt",dtype=np.float32) for c in h.CHANNEL_NAMES],axis=1)
    y=np.loadtxt(root/"y_train.txt",dtype=np.int64)-1
    subj=np.loadtxt(root/"subject_train.txt",dtype=np.int64)
    tr=np.isin(subj,train_ids); va=np.isin(subj,val_ids)
    assert raw.shape==(7352,9,128) and tr.sum()==5952 and va.sum()==1400 and not np.any(tr&va) and np.all(tr|va)
    Xtr,ytr=raw[tr],y[tr]; Xva,yva=raw[va],y[va]
    np.testing.assert_allclose(Xtr.mean((0,2),dtype=np.float64),mu.ravel(),atol=1e-6)
    np.testing.assert_allclose(Xtr.std((0,2),dtype=np.float64),sd.ravel(),atol=1e-6)
# Fixed perturbations of UCI validation only. Clean plus two synthetic scenarios.
# Same arrays for all models and all epochs; parameters predeclared, never use phone observations to select seeds.
def normalized(x): return ((x-mu)/sd).astype(np.float32)
views={"clean":normalized(Xva)}
for name,fixed in [("light_slow",dict(scale=.55,speed=.85,angle=5)),("moderate_rotated",dict(scale=.75,speed=1.1,angle=10))]:
    views[name]=normalized(transform(Xva,yva,np.random.default_rng(701),"atr",1.,fixed))
val_tensors={k:torch.from_numpy(v).to(DEVICE) for k,v in views.items()}
cfg=dict(version="v7.1",families=a.families,epochs=1 if a.smoke else a.epochs,patience=a.patience,batch=256,lr=.002,wd=.0001,seeds=seeds,recipes=recipes,all_recipes=a.all_recipes,device=str(DEVICE),smoke=a.smoke,score="0.5*clean macro-F1 + 0.5*mean synthetic macro-F1",clean_floor_pp=1)
cfg["source_sha256"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name("augmentation.py"),a.real/"code/har_core.py",a.real/"code/optimized_models.py",a.real/"code/assets/manifest.json"]}
config_path=a.out/"config.json"
if config_path.exists() and json.loads(config_path.read_text())!=cfg: raise SystemExit("Output config differs; use a new --out, or resume with identical arguments.")
dump(cfg,config_path)
runs=a.out/"runs"; runs.mkdir(exist_ok=True)
def metrics(model):
    model.eval()
    out={}
    with torch.inference_mode():
        for v,x in val_tensors.items():
            p=torch.cat([model(b).argmax(1).cpu() for b in x.split(256)]).numpy()
            out[v+"_f1"]=float(f1_score(yva,p,labels=range(6),average="macro",zero_division=0))
            out[v+"_walk"]=float(recall_score(yva,p,labels=[0],average="macro",zero_division=0))
    out["robust_f1"]=(out["light_slow_f1"]+out["moderate_rotated_f1"])/2
    out["score"]=(out["clean_f1"]+out["robust_f1"])/2
    return out
def fit(fam,recipe,seed):
    name=f"{fam}_{recipe}_seed{seed}"
    jp=runs/(name+".json"); wp=runs/(name+".pt")
    if jp.exists() and wp.exists(): return json.loads(jp.read_text())
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    model=h._builder(specs[fam])().to(DEVICE)
    assert h.count_params(model)==specs[fam]["n_params"]
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["wd"])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="max",factor=.5,patience=6)
    lossfn=torch.nn.CrossEntropyLoss(label_smoothing=.05)
    # Separate augmentation and ordering RNGs => E0 and augmented runs share the same sample order.
    order_rng=np.random.default_rng(seed); aug_rng=np.random.default_rng(10000+seed)
    best=None; bestweights=None; stale=0
    started=time.perf_counter()
    for ep in range(cfg["epochs"]):
        model.train()
        for idx in np.array_split(order_rng.permutation(len(ytr)), int(np.ceil(len(ytr)/256))):
            raw=transform(Xtr[idx],ytr[idx],aug_rng,RECIPES[recipe]) if recipe!="E0" else Xtr[idx]
            x=torch.from_numpy(normalized(raw)).to(DEVICE); y=torch.from_numpy(ytr[idx]).long().to(DEVICE)
            opt.zero_grad(set_to_none=True)
            loss=lossfn(model(x),y)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        z=metrics(model); scheduler.step(z["score"])
        if best is None or z["score"]>best["score"]:
            best=dict(z,epoch=ep+1); bestweights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; stale=0
        else: stale+=1
        if stale>=a.patience: break
    torch.save(bestweights,wp)
    row=dict(best,model=fam,recipe=recipe,seed=seed,n_params=h.count_params(model),macs=specs[fam]["macs"],seconds=time.perf_counter()-started,weight=wp.name)
    dump(row,jp); print(name,"clean",round(row["clean_f1"],4),"robust",round(row["robust_f1"],4),flush=True)
    return row
rows=[]
def rank(table):
    floor=float(table.loc[table.recipe=="E0","clean_f1"].iloc[0])-.01
    eligible=table[(table.recipe!="E0") & (table.clean_f1>=floor)].sort_values(["score","recipe"],ascending=[False,True])
    return eligible
locked=[]
for fam in a.families:
    screen=pd.DataFrame([fit(fam,r,0) for r in recipes])
    if a.all_recipes or a.smoke: finalists=recipes
    else:
        # Take top two noncontrol screens by robustness objective, clean-floor preferred.
        ranked=rank(screen)
        fill=screen[screen.recipe!="E0"].sort_values(["score","recipe"],ascending=[False,True])
        selected=list(dict.fromkeys(list(ranked.recipe)+list(fill.recipe)))[:2]
        finalists=["E0"]+selected
    chosen=[fit(fam,r,s) for r in finalists for s in seeds]
    d=pd.DataFrame(chosen)
    summary=d.groupby("recipe",as_index=False)[["clean_f1","robust_f1","score","clean_walk","light_slow_walk","moderate_rotated_walk"]].mean()
    eligible=rank(summary)
    ceiling=float(summary.loc[summary.recipe=="E0","score"].iloc[0])
    winner=str(eligible.iloc[0].recipe) if len(eligible) and eligible.iloc[0].score>ceiling else "E0"
    locked.append(dict(model=fam,recipe=winner,seeds=seeds,control="E0",finalists=finalists))
    rows+=list({(r["recipe"],r["seed"]):r for r in screen.to_dict("records")+chosen}.values())
    summary.to_csv(a.out/f"{fam}_finalists.csv",index=False)
    pd.DataFrame(rows).to_csv(a.out/"validation_per_seed.csv",index=False)
dump(locked,a.out/"LOCKED_SELECTION.json")
if a.smoke:
    print("SMOKE complete; no real-data scores or deployment files generated.")
    sys.exit(0)
# Selection is locked before any phone windows are loaded. The existing phone recordings
# informed V7's design; this is exploratory same-person evidence, not a fresh test.
records=sorted(d for d in (a.real/"data").iterdir() if (d/"labels.csv").exists())
assert len(records)==7, "Expected seven supplied recordings"
clean_ids=["145053","153410","154138"]
data={d.name:load_windows(d) for d in records}
clean=[k for k in data if any(i in k for i in clean_ids)]
assert len(clean)==3 and sum(len(data[k][1]) for k in clean)==320
phone=[]
deploy=a.out/"deploy"; deploy.mkdir(exist_ok=True)
entries=[]
for item in locked:
    fam=item["model"]
    for rec in dict.fromkeys(["E0",item["recipe"]]):
        for seed in seeds:
            weight=runs/f"{fam}_{rec}_seed{seed}.pt"
            model=h._builder(specs[fam])()
            model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True),strict=True); model.eval()
            preds={k:h.predict_batched(model,W)[0] for k,(W,y) in data.items()}
            for subset,names in [("clean",clean),("all7",list(data))]:
                row=scores(np.concatenate([data[k][1] for k in names]),np.concatenate([preds[k] for k in names]))
                phone.append(dict(row,model=fam,recipe=rec,seed=seed,subset=subset))
            if rec==item["recipe"]:
                e=copy.deepcopy(specs[fam])
                e.update(name=f"V7-{fam}-{rec}-s{seed}",file=f"V7-{fam}-{rec}-s{seed}.pt",seed=seed,source="V7 UCI-only robustness training")
                for field in ["val_f1","test_f1_mean_over_seeds","test_f1_std_over_seeds"]: e.pop(field,None)
                e["val_f1"]=next(r["clean_f1"] for r in rows if r["model"]==fam and r["recipe"]==rec and r["seed"]==seed)
                shutil.copyfile(weight,deploy/e["file"]); entries.append(e)
pd.DataFrame(phone).to_csv(a.out/"phone_per_seed.csv",index=False)
pd.DataFrame(phone).groupby(["subset","model","recipe"])[["accuracy","macro_f1","recall_WALKING","recall_SITTING","recall_STANDING","recall_LAYING"]].agg(["mean","std","min","max"]).to_csv(a.out/"phone_summary.csv")
dump({"norm_mean":h.MANIFEST["norm_mean"],"norm_std":h.MANIFEST["norm_std"],"channels":h.CHANNEL_NAMES,"activities":h.ACTIVITY_NAMES,"fs":50,"win":128,"models":entries},deploy/"manifest_patch.json")
print("Completed:",a.out,flush=True)
