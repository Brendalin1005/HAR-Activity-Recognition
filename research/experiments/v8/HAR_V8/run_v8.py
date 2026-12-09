"""V8 post-hoc hierarchy. Only UCI train fits; only UCI validation selects.
Phone evaluation is exploratory, strictly after locking all candidate choices."""
import argparse, copy, hashlib, json, shutil, sys, time, urllib.request, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, recall_score, confusion_matrix
from augmentation import transform
from hierarchical_models import HierarchicalHAR, features

p=argparse.ArgumentParser()
p.add_argument("--real",type=Path,default=Path("/content/HAR_real_data_v1"))
p.add_argument("--v7",type=Path,default=Path("/content/HAR_V7_results"))
p.add_argument("--data",type=Path,default=Path("/content/uci_har"))
p.add_argument("--out",type=Path,default=Path("/content/HAR_V8_results"))
p.add_argument("--smoke",action="store_true")
a=p.parse_args()
if a.smoke: a.out=a.out.with_name(a.out.name+"_SMOKE")
if a.out.exists() and any(a.out.iterdir()): raise SystemExit("Choose a new --out directory to avoid mixing runs.")
a.out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(a.real.resolve()/"code"))
import har_core as h
from evaluate_real_data import load_windows,scores
torch.set_num_threads(1)
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
mu,sd=h.NORM_MEAN,h.NORM_STD
specs={e["name"]:e for e in h.MANIFEST["models"]}
families=["V6-CNN","LSTM-100k"]
seeds=[0] if a.smoke else [0,1,2]
configs={
 "H0":(None,0.,0.),
 "H1":("clean",.5,0.),
 "H2":("clean",1.,0.),
 "H3":("light",.5,0.),
 "H4":("light",1.,0.),
 "H5":("light",.5,.25),
 "H6":("light",1.,.25),
 "H7":("light",1.,.5),
}
def dump(obj,path): path.write_text(json.dumps(obj,indent=2))
def load_data():
 def locate():
  return next((q.parent for q in a.data.rglob("subject_train.txt") if (q.parent/"Inertial Signals").is_dir()),None)
 root=locate()
 if root is None:
  a.data.mkdir(parents=True,exist_ok=True)
  z=a.data/"uci_har.zip"
  if not z.exists(): urllib.request.urlretrieve("https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",z)
  with zipfile.ZipFile(z) as f: f.extractall(a.data)
  for q in a.data.rglob("UCI HAR Dataset.zip"):
   with zipfile.ZipFile(q) as f: f.extractall(q.parent)
  root=locate()
 if root is None: raise FileNotFoundError("UCI train not found")
 raw=np.stack([np.loadtxt(root/"Inertial Signals"/f"{c}_train.txt",dtype=np.float32) for c in h.CHANNEL_NAMES],axis=1)
 y=np.loadtxt(root/"y_train.txt",dtype=np.int64)-1
 subj=np.loadtxt(root/"subject_train.txt",dtype=np.int64)
 tr=np.isin(subj,[1,5,6,7,8,11,14,15,17,19,21,25,26,27,28,29,30]); va=np.isin(subj,[3,16,22,23])
 assert raw.shape==(7352,9,128) and tr.sum()==5952 and va.sum()==1400 and not np.any(tr&va) and np.all(tr|va)
 np.testing.assert_allclose(raw[tr].mean((0,2),dtype=np.float64),mu.ravel(),atol=1e-6)
 np.testing.assert_allclose(raw[tr].std((0,2),dtype=np.float64),sd.ravel(),atol=1e-6)
 return raw[tr],y[tr],raw[va],y[va]

if a.smoke:
 rng=np.random.default_rng(11)
 Xtr=(rng.normal(size=(96,9,128))*sd+mu).astype(np.float32); ytr=np.arange(96)%6
 Xva=(rng.normal(size=(48,9,128))*sd+mu).astype(np.float32); yva=np.arange(48)%6
else:
 Xtr,ytr,Xva,yva=load_data()
 v7cfg=json.loads((a.v7/"config.json").read_text())
 assert not v7cfg["smoke"] and v7cfg["seeds"]==[0,1,2]
 for name in ("har_core.py","optimized_models.py","manifest.json"):
  f=a.real/"code"/("assets/manifest.json" if name=="manifest.json" else name)
  assert hashlib.sha256(f.read_bytes()).hexdigest()==v7cfg["source_sha256"][name], name+" differs from V7"
print("Device:",device,"UCI train:",Xtr.shape,"validation:",Xva.shape,flush=True)

def feat(raw):
 with torch.inference_mode():
  vals=[features(t) for t in torch.from_numpy(raw).split(512)]
 return tuple(torch.cat([z[i] for z in vals]).numpy() for i in range(2))

def fit_lr(x,y):
 scaler=StandardScaler().fit(x)
 lr=LogisticRegression(C=1.,max_iter=1000,random_state=0).fit(scaler.transform(x),y)
 # Fold feature standardization into linear layer exactly.
 w=lr.coef_/scaler.scale_[None,:]
 b=lr.intercept_-w@scaler.mean_
 return w.astype(np.float32),b.astype(np.float32)

def set_linear(layer,wb):
 w,b=wb
 with torch.no_grad():
  layer.weight.copy_(torch.from_numpy(w)); layer.bias.copy_(torch.from_numpy(b))

def norm(x): return ((x-mu)/sd).astype(np.float32)
views={"clean":norm(Xva)}
# Prespecified shifts from V7, not newly fitted on phone data.
for n,fixed in [("light_slow",dict(scale=.55,speed=.85,angle=5)),("moderate_rotated",dict(scale=.75,speed=1.1,angle=10))]:
 views[n]=norm(transform(Xva,yva,np.random.default_rng(701),"atr",1.,fixed))
f0,d0=feat(Xtr)
def experts(seed):
 rng=np.random.default_rng(8000+seed)
 # Gate training on original plus light dynamic acceleration cases, both static and motion labels retained.
 aug=transform(Xtr,ytr,rng,"a",1.)
 f1,_=feat(aug)
 clean=fit_lr(f0,(ytr<3).astype(int))
 light=fit_lr(np.concatenate([f0,f1]),np.tile((ytr<3).astype(int),2))
 # Gait expert trained exclusively on UCI motion classes; amplitude-invariant features.
 dynamic=ytr<3
 x=Xtr[dynamic]; yy=ytr[dynamic]
 _,d1=feat(transform(x,yy,rng,"at",1.))
 gait=fit_lr(np.concatenate([d0[dynamic],d1]),np.tile(yy,2))
 return {"clean":clean,"light":light},gait

def base_model(fam,seed):
 torch.manual_seed(seed)
 m=h._builder(specs[fam])()
 if not a.smoke:
  f=a.v7/"runs"/f"{fam}_E0_seed{seed}.pt"
  m.load_state_dict(torch.load(f,map_location="cpu",weights_only=True),strict=True)
 return m.eval()

def build(fam,seed,c,ex):
 # Preserve matched E0 weights, check shape and probability factorization.
 m=base_model(fam,seed)
 if c=="H0": return m
 gate,g,gait_blend=configs[c]
 model=HierarchicalHAR(m,mu,sd,g,gait_blend)
 set_linear(model.gate,ex[0][gate])
 if model.gait is not None: set_linear(model.gait,ex[1])
 model.eval()
 with torch.inference_mode():
  test=torch.from_numpy(norm(Xva[:4]))
  out=model(test)
  assert out.shape==(4,6) and torch.isfinite(out).all()
  torch.testing.assert_close(out.exp().sum(1),torch.ones(4),atol=1e-5,rtol=1e-5)
 return model

def predict(m,x):
 m=m.to(device).eval()
 with torch.inference_mode():
  ret=torch.cat([m(t.to(device)).argmax(1).cpu() for t in torch.from_numpy(x).split(256)]).numpy()
 return ret

def vals(m):
 row={}
 for n,x in views.items():
  y=predict(m,x)
  row[n+"_f1"]=float(f1_score(yva,y,labels=range(6),average="macro",zero_division=0))
  row[n+"_walk"]=float(recall_score(yva,y,labels=[0],average="macro",zero_division=0))
  row[n+"_dynamic"]=float(recall_score(yva,y,labels=[0,1,2],average="macro",zero_division=0))
  row[n+"_static"]=float(recall_score(yva,y,labels=[3,4,5],average="macro",zero_division=0))
 row["score"]=.6*row["clean_f1"]+.4*min(row["light_slow_dynamic"],row["moderate_rotated_dynamic"])
 return row
exs={s:experts(s) for s in seeds}
rows=[]
for fam in families:
 for seed in seeds:
  for c in configs:
   m=build(fam,seed,c,exs[seed])
   rows.append(dict(vals(m),model=fam,seed=seed,variant=c,n_params=h.count_params(m)))
   print(fam,seed,c,round(rows[-1]["score"],4),flush=True)
df=pd.DataFrame(rows); df.to_csv(a.out/"validation_per_seed.csv",index=False)
summary=df.groupby(["model","variant"],as_index=False).mean(numeric_only=True).drop(columns="seed")
summary.to_csv(a.out/"validation_summary.csv",index=False)
locked=[]
for fam in families:
 s=summary[summary.model==fam].set_index("variant")
 b=s.loc["H0"]
 # Do not sacrifice clean F1 or static classification for a walking-only gain.
 eligible=s[(s.clean_f1>=b.clean_f1-.01)&(s.clean_static>=b.clean_static-.01)&(s.score>b.score+1e-6)]
 c=str(eligible.sort_values("score",ascending=False).index[0]) if len(eligible) else "H0"
 locked.append(dict(model=fam,variant=c,seeds=seeds,control="H0"))
dump(locked,a.out/"LOCKED_SELECTION.json")
dump(dict(version="V8.1",smoke=a.smoke,seed_list=seeds,families=families,variants=configs,score="0.6 clean macro F1 + 0.4 worst shifted macro recall of three dynamic activities",guardrails="clean F1 and clean static macro recall each within 1 pp of H0",device=str(device),source_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__),Path(__file__).with_name("hierarchical_models.py"),Path(__file__).with_name("augmentation.py")]}),a.out/"config.json")
if a.smoke:
 print("SMOKE only, no phone data or export"); sys.exit(0)
# Phone processing occurs only after predeclared UCI validation selection.
# Use exactly the three clean sessions; none of the four bad recordings are loaded.
ids=["145053","153410","154138"]
dirs=[d for d in sorted((a.real/"data").iterdir()) if any(i in d.name for i in ids)]
assert len(dirs)==3
data={d.name:load_windows(d) for d in dirs}
W=np.concatenate([x[0] for x in data.values()])
Y=np.concatenate([x[1] for x in data.values()])
assert len(Y)==320 and (Y==0).sum()==91
pn=[]; conf=[]; latency=[]; entries=[]
deploy=a.out/"deploy"; deploy.mkdir()
def benchmark(m):
 m=m.cpu().eval(); x=torch.from_numpy(norm(W[:1]))
 with torch.inference_mode():
  for _ in range(30): m(x)
  t=[]
  for _ in range(200):
   a0=time.perf_counter_ns(); m(x); t.append((time.perf_counter_ns()-a0)/1e6)
 return float(np.median(t)),float(np.percentile(t,95))
for item in locked:
 fam=item["model"]; winner=item["variant"]
 for c in dict.fromkeys(["H0",winner]):
  for seed in seeds:
   m=build(fam,seed,c,exs[seed])
   pred=predict(m,norm(W))
   pn.append(dict(scores(Y,pred),model=fam,variant=c,seed=seed,n_params=h.count_params(m)))
   cm=confusion_matrix(Y,pred,labels=range(6))
   for i in range(6):
    for j in range(6): conf.append(dict(model=fam,variant=c,seed=seed,true=h.ACTIVITY_NAMES[i],pred=h.ACTIVITY_NAMES[j],count=int(cm[i,j])))
   med,p95=benchmark(m);latency.append(dict(model=fam,variant=c,seed=seed,cpu_median_ms=med,cpu_p95_ms=p95,n_params=h.count_params(m),base_macs=specs[fam]["macs"]))
   if c==winner:
    e=copy.deepcopy(specs[fam])
    name=f"V8-{fam}-{c}-s{seed}"
    e.update(name=name,file=name+".pt",seed=seed,n_params=h.count_params(m),source="V8 clean-UCI-selected hierarchy over V7 E0 weights")
    for k in ["test_f1_mean_over_seeds","test_f1_std_over_seeds","val_f1","macs"]: e.pop(k,None)
    e["val_f1"]=float(df[(df.model==fam)&(df.variant==c)&(df.seed==seed)].clean_f1.iloc[0])
    e["base_macs"]=specs[fam]["macs"]
    if c!="H0":
     e["base_spec"]=copy.deepcopy(specs[fam]);e["family"]="v8_hierarchical";e["arch"]={"gate_blend":configs[c][1],"gait_blend":configs[c][2]}
    torch.save(m.state_dict(),deploy/e["file"]);entries.append(e)
phone_df=pd.DataFrame(pn)
phone_df.to_csv(a.out/"phone_per_seed.csv",index=False)
old=pd.read_csv(a.v7/"phone_per_seed.csv")
old=old[(old.subset=="clean")&(old.recipe=="E0")][["model","seed","accuracy","macro_f1","recall_WALKING"]]
parity=phone_df[phone_df.variant=="H0"].merge(old,on=["model","seed"],suffixes=("_v8","_v7"))
assert len(parity)==6
for k in ["accuracy","macro_f1","recall_WALKING"]:
 parity[k+"_difference"]=parity[k+"_v8"]-parity[k+"_v7"]
parity.to_csv(a.out/"baseline_parity.csv",index=False)
if (parity["accuracy_difference"].abs()>1/320+1e-6).any():
 print("WARNING: H0 differs from V7 by more than one phone window; review baseline_parity.csv before claiming improvement",flush=True)
pd.DataFrame(pn).groupby(["model","variant"])[["accuracy","macro_f1","recall_WALKING","recall_SITTING","recall_STANDING","recall_LAYING"]].agg(["mean","std","min","max"]).to_csv(a.out/"phone_summary.csv")
pd.DataFrame(conf).to_csv(a.out/"phone_confusion.csv",index=False)
pd.DataFrame(latency).to_csv(a.out/"cpu_latency.csv",index=False)
dump({**{k:h.MANIFEST[k] for k in ["norm_mean","norm_std","channels","activities","fs","win"]},"models":entries},deploy/"manifest_patch.json")
shutil.copyfile(Path(__file__).with_name("hierarchical_models.py"),deploy/"hierarchical_models.py")
print("Completed",a.out,flush=True)
