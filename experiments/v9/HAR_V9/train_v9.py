"""V9 targeted training. Selection uses fixed UCI subject validation only."""
from __future__ import annotations
import argparse, copy, hashlib, json, random, shutil, sys, time, urllib.request, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, recall_score, confusion_matrix
from targeted import RECIPES, walking_scale, spectral_targets, validation_views

P=argparse.ArgumentParser()
P.add_argument("--real",type=Path,default=Path("/content/HAR_real_data_v1"))
P.add_argument("--data",type=Path,default=Path("/content/uci_har"))
P.add_argument("--out",type=Path,default=Path("/content/HAR_V9_results"))
P.add_argument("--epochs",type=int,default=70)
P.add_argument("--patience",type=int,default=15)
P.add_argument("--families",nargs="+",default=["V6-CNN","LSTM-100k"],choices=["V6-CNN","LSTM-100k"])
P.add_argument("--smoke",action="store_true")
P.add_argument("--cpu",action="store_true")
a=P.parse_args()
if a.epochs<1 or a.patience<1: raise SystemExit("epochs/patience must be positive")
if a.smoke: a.out=a.out.with_name(a.out.name+"_SMOKE")
a.out.mkdir(parents=True,exist_ok=True)
if not (a.real/"code/har_core.py").exists(): raise SystemExit("Extract HAR_real_data_v1.zip; pass inner directory with --real.")
sys.path.insert(0,str(a.real.resolve()/"code"))
import har_core as h
from evaluate_real_data import load_windows,scores
DEVICE=torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
torch.set_num_threads(1)
print("Device:", DEVICE,flush=True)
if DEVICE.type=="cpu" and not a.smoke: print("WARNING: CPU training may be slow.",flush=True)
mu,sd=h.NORM_MEAN,h.NORM_STD
specs={x["name"]:x for x in h.MANIFEST["models"]}
train_ids=[1,5,6,7,8,11,14,15,17,19,21,25,26,27,28,29,30]
val_ids=[3,16,22,23]
screen_seeds=[0] if a.smoke else [0,1,2]
confirm_seeds=[] if a.smoke else [3,4]

def dump(obj,p):
    t=p.with_suffix(p.suffix+".tmp")
    t.write_text(json.dumps(obj,indent=2)); t.replace(p)

def find_train():
    def find():
        return next((p.parent for p in a.data.rglob("subject_train.txt") if (p.parent/"Inertial Signals").exists()),None)
    root=find()
    if root: return root
    a.data.mkdir(parents=True,exist_ok=True)
    z=a.data/"uci_har.zip"
    if not z.exists(): urllib.request.urlretrieve("https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",z)
    with zipfile.ZipFile(z) as f: f.extractall(a.data)
    for p in a.data.rglob("UCI HAR Dataset.zip"):
        with zipfile.ZipFile(p) as f: f.extractall(p.parent)
    root=find()
    if root is None: raise FileNotFoundError("UCI HAR training directory not found")
    return root

if a.smoke:
    rng=np.random.default_rng(12)
    Xtr=(rng.normal(size=(48,9,128))*sd+mu).astype(np.float32)
    Xva=(rng.normal(size=(24,9,128))*sd+mu).astype(np.float32)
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

def normalized(x): return ((x-mu)/sd).astype(np.float32)
val_tensors={k:torch.from_numpy(normalized(v)).to(DEVICE) for k,v in validation_views(Xva,yva).items()}
cfg=dict(version="V9.0",families=a.families,epochs=1 if a.smoke else a.epochs,patience=a.patience,batch=256,lr=.002,wd=.0001,
         screen_seeds=screen_seeds,confirm_seeds=confirm_seeds,recipes=list(RECIPES),device=str(DEVICE),smoke=a.smoke,
         train_ids=train_ids,val_ids=val_ids,clean_floor_pp=1,static_floor_pp=1,shift_stair_recall_floor_pp=2,
         aux_weight=.2,hard_max_weight=2.,score="0.50 clean macro-F1 + 0.25 mean shifted macro-F1 + 0.25 worst shifted walking F1",
         rank="mean score - 0.25 sample std across seeds of worst shifted walking recall")
cfg["source_sha256"]={str(p.name):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name("targeted.py"),Path(__file__).with_name("augmentation.py"),a.real/"code/har_core.py",a.real/"code/optimized_models.py",a.real/"code/assets/manifest.json"]}
cfg["torch_version"]=str(torch.__version__)
config_path=a.out/"config.json"
if config_path.exists() and json.loads(config_path.read_text())!=cfg: raise SystemExit("Output config differs; use new --out or identical arguments.")
dump(cfg,config_path)
runs=a.out/"runs"; runs.mkdir(exist_ok=True)

def metrics(model):
    model.eval(); out={}
    with torch.inference_mode():
        for v,x in val_tensors.items():
            p=torch.cat([model(b).argmax(1).cpu() for b in x.split(256)]).numpy()
            out[v+"_f1"]=float(f1_score(yva,p,labels=range(6),average="macro",zero_division=0))
            out[v+"_walk_f1"]=float(f1_score(yva,p,labels=[0],average="macro",zero_division=0))
            for name,classes in [("walk",[0]),("stairs",[1,2]),("static",[3,4,5])]:
                out[v+"_"+name]=float(recall_score(yva,p,labels=classes,average="macro",zero_division=0))
    shifts=[v for v in val_tensors if v!="clean"]
    out["shift_f1"]=float(np.mean([out[v+"_f1"] for v in shifts]))
    out["worst_walk_f1"]=min(out[v+"_walk_f1"] for v in shifts)
    out["worst_walk_recall"]=min(out[v+"_walk"] for v in shifts)
    out["shift_stairs"]=float(np.mean([out[v+"_stairs"] for v in shifts]))
    out["score"]=.5*out["clean_f1"]+.25*out["shift_f1"]+.25*out["worst_walk_f1"]
    return out

def fit(fam,recipe,seed):
    name=f"{fam}_{recipe}_seed{seed}"; jp=runs/(name+".json"); wp=runs/(name+".pt")
    if jp.exists() and wp.exists(): return json.loads(jp.read_text())
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    model=h._builder(specs[fam])().to(DEVICE)
    assert h.count_params(model)==specs[fam]["n_params"]
    use_scale,use_aux,use_hard=RECIPES[recipe]
    cache={}
    aux=None; hook=None
    if use_aux:
        assert isinstance(model.head,torch.nn.Linear)
        # Isolate aux initialization RNG to make dropout schedule comparable.
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []):
            torch.manual_seed(90000+seed)
            aux=torch.nn.Linear(model.head.in_features,6)
        aux=aux.to(DEVICE)
        def capture(module,inputs): cache["embedding"]=inputs[0]
        hook=model.head.register_forward_pre_hook(capture)
    params=list(model.parameters())+(list(aux.parameters()) if aux is not None else [])
    opt=torch.optim.AdamW(params,lr=cfg["lr"],weight_decay=cfg["wd"])
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="max",factor=.5,patience=6)
    lossfn=torch.nn.CrossEntropyLoss(label_smoothing=.05,reduction="none")
    order_rng=np.random.default_rng(seed); aug_rng=np.random.default_rng(10000+seed)
    best=None; bestweights=None; stale=0; started=time.perf_counter()
    for ep in range(cfg["epochs"]):
        model.train()
        if aux is not None: aux.train()
        for idx in np.array_split(order_rng.permutation(len(ytr)),int(np.ceil(len(ytr)/256))):
            raw=walking_scale(Xtr[idx],ytr[idx],aug_rng) if use_scale else Xtr[idx]
            x=torch.from_numpy(normalized(raw)).to(DEVICE); y=torch.from_numpy(ytr[idx]).long().to(DEVICE)
            opt.zero_grad(set_to_none=True)
            losses=lossfn(model(x),y)
            dynamic=y<3
            if use_hard:
                # Soft bounded weights for uncertain dynamic examples; no sample removal.
                w=1.+dynamic.float()*(losses.detach()/losses.detach().mean().clamp_min(1e-6)).clamp(0,1.)
                loss=(losses*w).sum()/w.sum()
            else: loss=losses.mean()
            if aux is not None and bool(dynamic.any()):
                target=torch.from_numpy(spectral_targets(raw)).to(DEVICE)
                pred=aux(cache["embedding"][dynamic]).reshape(-1,2,3).softmax(-1).reshape(-1,6)
                loss=loss+cfg["aux_weight"]*torch.nn.functional.mse_loss(pred,target[dynamic])
            loss.backward(); torch.nn.utils.clip_grad_norm_(params,1.); opt.step()
            cache.clear()
        z=metrics(model); cache.clear(); scheduler.step(z["score"])
        if best is None or z["score"]>best["score"]:
            best=dict(z,epoch=ep+1); bestweights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; stale=0
        else: stale+=1
        if stale>=a.patience: break
    if hook is not None: hook.remove()
    tmp=wp.with_suffix(".pt.tmp"); torch.save(bestweights,tmp); tmp.replace(wp)
    row=dict(best,model=fam,recipe=recipe,seed=seed,n_params=h.count_params(model),training_params=sum(p.numel() for p in params),
             macs=specs[fam]["macs"],seconds=time.perf_counter()-started,weight=wp.name)
    dump(row,jp)
    print(name,"clean",round(row["clean_f1"],4),"worst_walk",round(row["worst_walk_recall"],4),flush=True)
    return row

def summarize(rows):
    d=pd.DataFrame(rows)
    result=[]
    for r,g in d.groupby("recipe"):
        row={"recipe":r,"n_seeds":len(g)}
        for k in ["clean_f1","clean_static","shift_f1","shift_stairs","worst_walk_f1","worst_walk_recall","score"]:
            row[k]=float(g[k].mean())
            row[k+"_sd"]=float(g[k].std(ddof=1)) if len(g)>1 else 0.
            row[k+"_min"]=float(g[k].min())
        row["rank_score"]=row["score"]-.25*row["worst_walk_recall_sd"]
        result.append(row)
    return pd.DataFrame(result)

def choose(s):
    c=s[s.recipe=="C0"].iloc[0]
    ok=s[(s.recipe!="C0") & (s.clean_f1>=c.clean_f1-.01) & (s.clean_static>=c.clean_static-.01)
      & (s.shift_stairs>=c.shift_stairs-.02) & (s.rank_score>c.rank_score)]
    return str(ok.sort_values(["rank_score","recipe"],ascending=[False,True]).iloc[0].recipe) if len(ok) else "C0"

allrows=[]; locked=[]
for fam in a.families:
    rows=[fit(fam,r,s) for r in RECIPES for s in screen_seeds]
    screen=summarize(rows)
    screen.to_csv(a.out/f"{fam}_screen.csv",index=False)
    winner=choose(screen)
    # Lock screen winner before running additional seeds; no reselection afterwards.
    item=dict(model=fam,recipe=winner,control="C0",screen_seeds=screen_seeds,confirm_seeds=confirm_seeds)
    locked.append(item)
    allrows.extend(rows)
    pd.DataFrame(allrows).to_csv(a.out/"validation_per_seed.csv",index=False)
dump(locked,a.out/"LOCKED_SELECTION.json")
confirmations=[]
for item in locked:
    fam=item["model"]; winner=item["recipe"]
    for r in dict.fromkeys(["C0",winner]):
        for s in confirm_seeds: allrows.append(fit(fam,r,s))
    pooled=[r for r in allrows if r["model"]==fam and r["recipe"] in ("C0",winner)]
    summary=summarize(pooled)
    summary.to_csv(a.out/f"{fam}_five_seed_summary.csv",index=False)
    c=summary[summary.recipe=="C0"].iloc[0]; w=summary[summary.recipe==winner].iloc[0]
    confirmations.append(dict(model=fam,locked_recipe=winner,n_seeds=int(w.n_seeds),
        clean_guardrail=bool(w.clean_f1>=c.clean_f1-.01),
        static_guardrail=bool(w.clean_static>=c.clean_static-.01),
        stairs_guardrail=bool(w.shift_stairs>=c.shift_stairs-.02),
        objective_improved=bool(w.rank_score>c.rank_score),
        recommendation="candidate only; independent phone confirmation pending"))
    if confirm_seeds:
        summarize([r for r in pooled if r["seed"] in confirm_seeds]).to_csv(a.out/f"{fam}_confirmation_only.csv",index=False)
    pd.DataFrame(allrows).to_csv(a.out/"validation_per_seed.csv",index=False)
dump(confirmations,a.out/"CONFIRMATION.json")
if a.smoke:
    print("SMOKE only: synthetic inputs, no phone scores or deployment.",flush=True); sys.exit(0)

# Existing data informed the design. Only these 3 sessions, after candidate lock.
clean_ids=["145053","153410","154138"]
records=sorted(d for d in (a.real/"data").iterdir() if (d/"labels.csv").exists() and any(i in d.name for i in clean_ids))
assert len(records)==3 and all(sum(i in d.name for d in records)==1 for i in clean_ids)
data={d.name:load_windows(d) for d in records}
Y=np.concatenate([y for _,y in data.values()])
assert len(Y)==320 and (Y==0).sum()==91 and not np.isin(Y,[1,2]).any()
phone=[]; confusion=[]; entries=[]; latency=[]
deploy=a.out/"deploy"; deploy.mkdir(exist_ok=True)
for item in locked:
    fam=item["model"]
    for r in dict.fromkeys(["C0",item["recipe"]]):
        for seed in screen_seeds+confirm_seeds:
            weight=runs/f"{fam}_{r}_seed{seed}.pt"
            model=h._builder(specs[fam])()
            model.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True),strict=True); model.eval()
            pred=np.concatenate([h.predict_batched(model,W)[0] for W,y in data.values()])
            row=scores(Y,pred); phone.append(dict(row,model=fam,recipe=r,seed=seed))
            cm=confusion_matrix(Y,pred,labels=range(6))
            for i,j in np.ndindex(cm.shape): confusion.append(dict(model=fam,recipe=r,seed=seed,true=h.ACTIVITY_NAMES[i],pred=h.ACTIVITY_NAMES[j],n=int(cm[i,j])))
            # Matched CPU single-window inference; excludes preprocessing, 1 thread.
            x=torch.from_numpy(normalized(Xva[:1]))
            with torch.inference_mode():
                for _ in range(30): model(x)
                times=[]
                for _ in range(300):
                    t=time.perf_counter_ns(); model(x); times.append((time.perf_counter_ns()-t)/1e6)
            latency.append(dict(model=fam,recipe=r,seed=seed,device="CPU",threads=torch.get_num_threads(),n_calls=300,median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),n_params=h.count_params(model)))
            if r==item["recipe"]:
                e=copy.deepcopy(specs[fam])
                e.update(name=f"V9-{fam}-{r}-s{seed}",file=f"V9-{fam}-{r}-s{seed}.pt",seed=seed,source="V9 UCI-only targeted training")
                for field in ["val_f1","test_f1_mean_over_seeds","test_f1_std_over_seeds"]: e.pop(field,None)
                e["val_f1"]=next(v["clean_f1"] for v in allrows if v["model"]==fam and v["recipe"]==r and v["seed"]==seed)
                shutil.copyfile(weight,deploy/e["file"]); entries.append(e)
pd.DataFrame(phone).to_csv(a.out/"phone_per_seed.csv",index=False)
pd.DataFrame(phone).groupby(["model","recipe"])[["accuracy","macro_f1","recall_WALKING","recall_SITTING","recall_STANDING","recall_LAYING"]].agg(["mean","std","min","max"]).to_csv(a.out/"phone_summary.csv")
pd.DataFrame(confusion).to_csv(a.out/"phone_confusion.csv",index=False)
pd.DataFrame(latency).to_csv(a.out/"cpu_latency.csv",index=False)
dump({"norm_mean":h.MANIFEST["norm_mean"],"norm_std":h.MANIFEST["norm_std"],"channels":h.CHANNEL_NAMES,"activities":h.ACTIVITY_NAMES,"fs":50,"win":128,"models":entries},deploy/"manifest_patch.json")
print("Completed:",a.out,flush=True)
