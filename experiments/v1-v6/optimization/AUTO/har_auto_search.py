# @title 0. V4 architecture training options
# WHAT: Validation-only, train new pooling architectures from scratch; keep original files unchanged.
import argparse, os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
parser=argparse.ArgumentParser(description="HAR automatic validation-only architecture search")
parser.add_argument("--project",default="/content/HAR_project_V2" if os.path.isdir("/content/HAR_project_V2") else ".")
parser.add_argument("--epochs",type=int,default=100,help="full-stage max epochs")
parser.add_argument("--screen-epochs",type=int,default=45)
parser.add_argument("--trials",type=int,default=20,help="candidate architectures per family")
parser.add_argument("--top",type=int,default=3,help="finalists per family")
parser.add_argument("--search-seed",type=int,default=2026)
parser.add_argument("--smoke",action="store_true",help="Synthetic data only; output is NOT a real result")
parser.add_argument("--no-amp",action="store_true")
args=parser.parse_args()
os.environ["HAR_PROJECT_DIR"]=os.path.abspath(args.project)

# @title 1. Configuration and imports
# WHAT: Validation-only V2 experiments. Load the original V1 trained encoders, preserve the split,
#       and compare compact replacement linear heads and a Sit/Stand correction branch using the exact same procedure for CNN and LSTM.
import os, json, hashlib, copy, zipfile, urllib.request, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score
from threadpoolctl import threadpool_limits

PROJECT = Path(os.environ.get("HAR_PROJECT_DIR", "."))
DATA = Path(os.environ.get("HAR_DATA_DIR", str(PROJECT / "data")))
OUT = Path(os.environ.get("HAR_V2_OUT", str(PROJECT / "outputs_v2")))
CACHE = PROJECT / "outputs" / "runs"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(min(4, os.cpu_count() or 1))
N_CHANNELS, N_CLASSES, WIN = 9, 6, 128
CHANNEL_NAMES = [f"{s}_{a}" for s in ("body_acc", "body_gyro", "total_acc") for a in "xyz"]
ACTIVITY_NAMES = ["WALKING","WALKING_UPSTAIRS","WALKING_DOWNSTAIRS","SITTING","STANDING","LAYING"]
SEEDS = [0, 1, 2]
BASE_CFG = dict(batch_size=256, lr=2e-3, weight_decay=1e-4, max_epochs=150, patience=25,
                label_smoothing=0.05, grad_clip=1., sched_factor=0.5, sched_patience=8)
ARCHES = {
    "cnn": dict(dilation="exp", n_layers=3, kernel_size=7, dropout=0.1),
    "lstm": dict(num_layers=2, pooling="mean", dropout=0.0, bidirectional=False),
}
WIDTHS = {"cnn":67, "lstm":89}


V2_DIR = PROJECT / "outputs_v2"
OUT = PROJECT / ("outputs_auto_smoke" if args.smoke else "outputs_auto")
OUT.mkdir(parents=True,exist_ok=True)
(OUT/"runs").mkdir(exist_ok=True)
(OUT/"models").mkdir(exist_ok=True)
SEEDS=[0] if args.smoke else [0,1,2]
print("Device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE.type=="cuda" else "", "| Output:", OUT,flush=True)

if not args.smoke:
    # @title 2. Load ONLY official training subjects and preserve the V1 split
    # WHAT: Read the 21 official training subjects. Never load official test signals or labels.
    # Train on 17 subjects; use the identical four V1 validation subjects and train-only normalization.
    def find_data():
        for p in DATA.rglob("subject_train.txt"):
            if (p.parent / "Inertial Signals").is_dir():
                return p.parent
        DATA.mkdir(parents=True, exist_ok=True)
        url = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
        zpath = DATA / "uci_har.zip"
        if not zpath.exists():
            urllib.request.urlretrieve(url, zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(DATA)
        for p in DATA.rglob("UCI HAR Dataset.zip"):
            with zipfile.ZipFile(p) as z:
                z.extractall(p.parent)
        return next(p.parent for p in DATA.rglob("subject_train.txt") if (p.parent / "Inertial Signals").is_dir())
    
    root = find_data()
    raw = np.stack([np.loadtxt(root / "Inertial Signals" / f"{c}_train.txt", dtype=np.float32) for c in CHANNEL_NAMES], axis=1)
    y = np.loadtxt(root/"y_train.txt", dtype=np.int64) - 1
    subjects = np.loadtxt(root/"subject_train.txt", dtype=np.int64)
    split = json.loads((PROJECT/"baseline_v1/results/splits.json").read_text())
    tr = np.isin(subjects, split["train"])
    va = np.isin(subjects, split["val"])
    assert tr.sum()==5952 and va.sum()==1400 and not np.any(tr & va) and np.all(tr|va)
    assert raw.shape == (7352,9,128)
    mean = raw[tr].mean(axis=(0,2), dtype=np.float64).astype(np.float32)[:,None]
    std = np.maximum(raw[tr].std(axis=(0,2),dtype=np.float64), 1e-8).astype(np.float32)[:,None]
    saved = json.loads((PROJECT/"baseline_v1/results/norm_stats.json").read_text())
    assert np.allclose(mean.ravel(), saved["mean"], atol=1e-6)
    assert np.allclose(std.ravel(), saved["std"], atol=1e-6)
    Xtr = ((raw[tr]-mean)/std).astype(np.float32)
    Xva = ((raw[va]-mean)/std).astype(np.float32)
    ytr,yva = y[tr],y[va]
    print("Train:", Xtr.shape, "Validation:", Xva.shape)

else:
    rng=np.random.default_rng(123)
    Xtr=rng.standard_normal((96,9,128)).astype(np.float32)
    Xva=rng.standard_normal((48,9,128)).astype(np.float32)
    ytr=np.arange(96)%6; yva=np.arange(48)%6
    mean=np.zeros((9,1),np.float32); std=np.ones((9,1),np.float32)
    print("SYNTHETIC SMOKE TEST ONLY",flush=True)

# @title 3. V1 model definitions and V2 statistics head
# WHAT: Use the original V1 encoder and add at most 54 window statistics to the pooled feature vector;
#       there is no change to input shape. Statistics are computed within the model from normalized signals.

class DilatedResCNN(nn.Module):
    def __init__(self, channels: int, n_layers: int, kernel_size: int, dilation: str = "exp",
                 dropout: float = 0.1, in_ch: int = N_CHANNELS, n_classes: int = N_CLASSES):
        super().__init__()
        C, k = channels, kernel_size
        self.stem = nn.Sequential(nn.Conv1d(in_ch, C, k, padding="same"), nn.BatchNorm1d(C), nn.ReLU())
        # dilation 1, 2, 4, 8, ... ("exp") or all 1 ("none", ablation without dilation)
        self.dilations = [2 ** i if dilation == "exp" else 1 for i in range(n_layers)]
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv1d(C, C, k, dilation=d, padding="same"), nn.BatchNorm1d(C), nn.ReLU(), nn.Dropout(dropout))
            for d in self.dilations])
        self.head = nn.Linear(C, n_classes)

    def forward(self, x):
        h = self.stem(x)
        for blk in self.blocks:
            # residual connection: each block only learns a correction to its input
            h = h + blk(h)
        return self.head(h.mean(dim=-1))        # global average pooling (deterministic on CUDA)


# --- Recurrent classifier (LSTM is the main baseline; GRU / RNN / BiLSTM are extras) -------
class RNNClassifier(nn.Module):
    CELLS = {"lstm": nn.LSTM, "gru": nn.GRU, "rnn": nn.RNN}

    def __init__(self, hidden: int, cell: str = "lstm", num_layers: int = 1, bidirectional: bool = False,
                 pooling: str = "last", dropout: float = 0.0, in_ch: int = N_CHANNELS, n_classes: int = N_CLASSES):
        super().__init__()
        kw = dict(nonlinearity="tanh") if cell == "rnn" else {}
        self.rnn = self.CELLS[cell](in_ch, hidden, num_layers=num_layers, batch_first=True,
                                    bidirectional=bidirectional, dropout=dropout if num_layers > 1 else 0.0, **kw)
        self.cell, self.pooling, self.dirs = cell, pooling, 2 if bidirectional else 1
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden * self.dirs, n_classes)

    def forward(self, x):
        # RNNs expect (batch, time, features), so swap the channel and time axes first
        out, h = self.rnn(x.transpose(1, 2))     # (B, T, H*dirs)
        if self.pooling == "mean":
            z = out.mean(dim=1)
        else:
            h_n = h[0] if self.cell == "lstm" else h  # (layers*dirs, B, H)
            z = torch.cat(list(h_n[-self.dirs:]), dim=-1)
        return self.head(self.drop(z))
def build_v1(family):
    a = ARCHES[family]
    if family == "cnn":
        return DilatedResCNN(WIDTHS[family],a["n_layers"],a["kernel_size"],a["dilation"],a["dropout"])
    return RNNClassifier(WIDTHS[family],cell="lstm",num_layers=a["num_layers"],pooling=a["pooling"],dropout=a["dropout"])

def v1_key(family, seed):
    p = dict(spec=dict(family=family,budget=100000,arch=ARCHES[family],window=WIN),
             seed=seed,train_cfg=BASE_CFG,quick=False,v="v1")
    return hashlib.sha1(json.dumps(p,sort_keys=True).encode()).hexdigest()[:12]

def load_v1(family,seed):
    m = build_v1(family)
    p = CACHE / (v1_key(family,seed)+".pt")
    if not p.exists():
        raise FileNotFoundError(f"Missing V1 cached checkpoint: {p}")
    m.load_state_dict(torch.load(p,map_location="cpu",weights_only=True),strict=True)
    return m.to(DEVICE).eval()

MODES = {"head_only":0, "posture":18, "temporal":54}
def stats(x, mode):
    if mode == "head_only":
        return x.new_empty((x.shape[0],0))
    mu = x.mean(dim=-1)
    sd = x.std(dim=-1,unbiased=False)
    out = [mu, torch.log(sd.clamp_min(1e-4))]
    if mode == "temporal":
        out += [x.amin(dim=-1), x.amax(dim=-1), (x[:,:,1:]-x[:,:,:-1]).abs().mean(-1),
                x[:,:,-32:].mean(-1)-x[:,:,:32].mean(-1)]
    return torch.cat(out,dim=1)

class StatsRefit(nn.Module):
    def __init__(self, family, mode):
        super().__init__()
        self.encoder = build_v1(family)
        self.encoder.head = nn.Identity()
        self.mode = mode
        self.head = nn.Linear(WIDTHS[family] + MODES[mode], N_CLASSES)
    def features(self,x):
        return torch.cat([self.encoder(x), stats(x,self.mode)],dim=1)
    def forward(self,x):
        return self.head(self.features(x))

class PairRefit(nn.Module):
    # A compact binary classifier redistributes the original Sit/Stand probability mass.
    # Every other logit is kept exactly unchanged.
    def __init__(self, family, mode):
        super().__init__()
        self.encoder=build_v1(family)
        self.encoder.head=nn.Identity()
        self.original_head=nn.Linear(WIDTHS[family],N_CLASSES)
        self.correction=nn.Linear(WIDTHS[family]+MODES[mode],1)
        self.mode=mode
    def forward(self,x):
        emb=self.encoder(x)
        z=self.original_head(emb)
        q=self.correction(torch.cat([emb,stats(x,self.mode)],1)).squeeze(1)
        mass=torch.logsumexp(z[:,3:5],dim=1)
        out=z.clone()
        out[:,3]=mass-torch.nn.functional.softplus(q)
        out[:,4]=mass-torch.nn.functional.softplus(-q)
        return out

def n_params(m): return sum(p.numel() for p in m.parameters())
def batches(arr, fn, batch=128):
    with torch.inference_mode():
        return torch.cat([fn(torch.from_numpy(arr[i:i+batch]).to(DEVICE)).cpu() for i in range(0,len(arr),batch)]).numpy()

def extract_base(m, X):
    head = m.head
    m.head=nn.Identity()
    emb=batches(X,m)
    m.head=head
    return emb

# @title 4. Training configurations and checkpoint loaders
# WHAT: Each family gets the identical four configurations, three seeds, and 100k parameter budget.
# Mean-only scratch is the control. Compare mean+std pooling and raw-sensor shortcuts, with both combined.
import itertools, random, platform, sys
from sklearn.metrics import confusion_matrix
class PoolingClassifier(nn.Module):
    """V1 encoder + learned temporal dispersion and/or a small raw-sensor summary."""
    def __init__(self,family,mode):
        super().__init__()
        self.family,self.mode=family,mode
        self.encoder=build_v1(family)
        self.encoder.head=nn.Identity()
        w=WIDTHS[family]
        self.head=nn.Linear(w*(2 if mode in ("pool","both") else 1)+(18 if mode in ("raw","both") else 0),6)
    def forward(self,x):
        if self.family=="cnn":
            h=self.encoder.stem(x)
            for blk in self.encoder.blocks:h=h+blk(h)
        else:
            h=self.encoder.rnn(x.transpose(1,2))[0].transpose(1,2)
        f=[h.mean(dim=-1)]
        if self.mode in ("pool","both"):
            # Float32 moments for numerical stability under AMP.
            f.append(torch.sqrt(h.float().var(dim=-1,unbiased=False)+1e-5))
        if self.mode in ("raw","both"):
            f.append(stats(x.float(),"posture"))
        return self.head(torch.cat(f,dim=1))
RECIPES={name:dict(start="scratch",mode=mode,lr=2e-3,noise=0.,gain=0.,posture_weight=1.)
         for name,mode in [("scratch_mean","v1"),("scratch_mean_std","pool"),
                           ("scratch_raw_stats","raw"),("scratch_combined","both")]}
MAX_EPOCHS=1 if args.smoke else args.epochs
PATIENCE=18
BATCH=256
AMP=DEVICE.type=="cuda" and not args.no_amp
V2_MANIFEST=json.loads((V2_DIR/"models/manifest.json").read_text())
def build_mode(family,mode):
    if mode=="v1": return build_v1(family)
    if mode.startswith("pair_"):return PairRefit(family,mode.removeprefix("pair_"))
    if mode in ("pool","raw","both"):return PoolingClassifier(family,mode)
    return StatsRefit(family,mode)
def v2_entry(family,seed):
    e=next(e for e in V2_MANIFEST["models"] if e["family"]==family)
    return next(f for f in e["seed_files"] if f["seed"]==seed)
def load_start(family,seed,start):
    if start=="v1":
        return load_v1(family,seed),"v1",CACHE/(v1_key(family,seed)+".pt")
    e=v2_entry(family,seed)
    mode=e["mode"]; p=V2_DIR/"models"/e["file"]
    m=build_mode(family,mode)
    m.load_state_dict(torch.load(p,map_location="cpu",weights_only=True),strict=True)
    return m.to(DEVICE).eval(),mode,p
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
torch.use_deterministic_algorithms(True,warn_only=True)
Xt=torch.from_numpy(Xtr).to(DEVICE); Yt=torch.from_numpy(ytr.astype(np.int64)).to(DEVICE)
Xv=torch.from_numpy(Xva).to(DEVICE); Yv=torch.from_numpy(yva.astype(np.int64)).to(DEVICE)

@torch.inference_mode()
def validate(m):
    m.eval()
    z=torch.cat([m(Xv[i:i+BATCH]).float().cpu() for i in range(0,len(Xv),BATCH)])
    p=z.argmax(1).numpy()
    pc=f1_score(yva,p,labels=np.arange(6),average=None,zero_division=0)
    return dict(val_f1=float(pc.mean()),val_acc=float(accuracy_score(yva,p)),sit_f1=float(pc[3]),stand_f1=float(pc[4]),per_class_f1=pc.tolist(),confusion=confusion_matrix(yva,p,labels=np.arange(6)).tolist())

def param_macs(fam,mode):
    base={"cnn":12607122,"lstm":12577302}[fam]
    if mode=="v1":return base
    if mode in ("pool","raw","both"):
        return base+6*((WIDTHS[fam] if mode in ("pool","both") else 0)+(18 if mode in ("raw","both") else 0))
    if mode.startswith("pair_"):return base+WIDTHS[fam]+MODES[mode.removeprefix("pair_")]
    return base+6*MODES[mode]

def dump_json(x,p):
    p=Path(p); tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(x,indent=2)); tmp.replace(p)

def save_weights(m,p):
    p=Path(p);tmp=p.with_suffix(p.suffix+".tmp")
    torch.save({k:v.detach().cpu().clone() for k,v in m.state_dict().items()},tmp);tmp.replace(p)

def fit(family,seed,name,cfg):
    set_seed(seed)
    mode=cfg["mode"]; m=build_mode(family,mode).to(DEVICE)
    for p in m.parameters():p.requires_grad_(True)
    params=n_params(m);assert abs(params-100000)/100000<=0.05
    identity=dict(version="auto.1",family=family,seed=seed,recipe=name,config=cfg,epochs=MAX_EPOCHS,patience=PATIENCE,
                  batch=BATCH,amp=AMP,device=str(DEVICE),torch=torch.__version__,initialization="random",
                  smoke=args.smoke,code_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    jp=OUT/"runs"/(key+".json"); wp=OUT/"runs"/(key+".pt")
    if jp.exists() and wp.exists():
        r=json.loads(jp.read_text())
        m.load_state_dict(torch.load(wp,map_location="cpu",weights_only=True),strict=True)
        assert abs(validate(m)["val_f1"]-r["val_f1"])<1e-5
        print("Cached",family,name,seed,round(r["val_f1"],4),flush=True)
        return r
    start=validate(m);best={"val_f1":-1.0};best_epoch=0;best_state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
    optimizer=torch.optim.AdamW(m.parameters(),lr=cfg["lr"],weight_decay=cfg.get("weight_decay",1e-4))
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="max",factor=.5,patience=8)
    weights=torch.ones(6,device=DEVICE);weights[3:5]=cfg["posture_weight"]
    loss_fn=nn.CrossEntropyLoss(weight=weights,label_smoothing=.05)
    scaler=torch.amp.GradScaler("cuda",enabled=AMP)
    gen=torch.Generator().manual_seed(seed)
    bad=0;history=[];t0=time.time()
    for epoch in range(1,MAX_EPOCHS+1):
        m.train();tot=0.0
        inds=torch.randperm(len(Xt),generator=gen).to(DEVICE)
        for idx in inds.split(BATCH):
            xb=Xt[idx]; yb=Yt[idx]
            if cfg["gain"]:
                xb=xb*(1+cfg["gain"]*torch.randn((len(xb),9,1),device=DEVICE))
            if cfg["noise"]:
                xb=xb+cfg["noise"]*torch.randn_like(xb)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type,dtype=torch.float16,enabled=AMP):
                logits=m(xb)
            loss=loss_fn(logits.float(),yb)
            if not torch.isfinite(loss):raise RuntimeError(f"Nonfinite loss: {family} {name} {seed}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(m.parameters(),1.0)
            scaler.step(optimizer);scaler.update()
            tot+=loss.item()*len(idx)
        ev=validate(m);scheduler.step(ev["val_f1"])
        history.append(dict(epoch=epoch,train_loss=tot/len(Xt),lr=optimizer.param_groups[0]["lr"],**ev))
        if ev["val_f1"]>best["val_f1"]+1e-9:
            best=dict(ev);best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in m.state_dict().items()};bad=0
        else:bad+=1
        if epoch==1 or epoch%5==0 or bad>=PATIENCE or epoch==MAX_EPOCHS: print(f"{family:4s} {name:14s} seed {seed} ep {epoch:02d} val {ev['val_f1']:.4f} best {best['val_f1']:.4f}",flush=True)
        if bad>=PATIENCE:break
    m.load_state_dict(best_state,strict=True)
    best=validate(m)
    save_weights(m,wp)
    r=dict(family=family,variant=name,seed=seed,mode=mode,n_params=params,linear_conv_rnn_macs=param_macs(family,mode),
           initial_f1=start["val_f1"],best_epoch=best_epoch,epochs_run=len(history),seconds=time.time()-t0,
           checkpoint=wp.name,config=cfg,identity=identity,history=history,**best)
    dump_json(r,jp);return r


# @title 5. Dynamic architecture and matched parameter budget
# WHAT: Parameter-count search sizes each architecture to about 100k; no access to test data.
import functools
class SearchModel(nn.Module):
    def __init__(self,family,width,arch):
        super().__init__()
        self.family,self.arch,self.width=family,arch,width
        a=arch; w=width
        if family=="cnn":
            k=a["kernel"];drop=a["dropout"]
            self.stem=nn.Sequential(nn.Conv1d(9,w,k,padding="same"),nn.BatchNorm1d(w),nn.ReLU())
            ds=[2**i for i in range(a["layers"])] if a["dilation"]=="exp" else [1]*a["layers"]
            self.blocks=nn.ModuleList([nn.Sequential(nn.Conv1d(w,w,k,padding="same",dilation=d),nn.BatchNorm1d(w),nn.ReLU(),nn.Dropout(drop)) for d in ds])
        else:
            self.rnn=nn.LSTM(9,w,num_layers=a["layers"],batch_first=True,dropout=a["dropout"] if a["layers"]>1 else 0.)
        self.attn=nn.Linear(w,1) if a["pooling"]=="attention" else None
        dim=w*(2 if a["pooling"] in ("mean_std","both") else 1)+(18 if a["pooling"] in ("raw","both") else 0)
        self.drop=nn.Dropout(a["dropout"] if family=="lstm" else 0.)
        self.head=nn.Linear(dim,6)
    def forward(self,x):
        if self.family=="cnn":
            h=self.stem(x)
            for blk in self.blocks:h=h+blk(h)
        else:h=self.rnn(x.transpose(1,2))[0].transpose(1,2)
        p=self.arch["pooling"]
        if p=="attention":
            weights=torch.softmax(self.attn(h.transpose(1,2)).float(),dim=1).transpose(1,2)
            fs=[(h*weights).sum(-1)]
        else:fs=[h.mean(-1)]
        if p in ("mean_std","both"):fs.append(torch.sqrt(h.float().var(dim=-1,unbiased=False)+1e-5))
        if p in ("raw","both"):fs.append(stats(x.float(),"posture"))
        return self.head(self.drop(torch.cat(fs,dim=1)))

def architecture_mode(a):return "auto:"+json.dumps(a,sort_keys=True,separators=(",",":"))
@functools.lru_cache(maxsize=None)
def solve_auto_width(family,mode):
    a=json.loads(mode[5:])
    # Count exact trainable parameters. Preserve RNG so width solving does not alter initialization.
    with torch.random.fork_rng(devices=[]):
        lo,hi=4,512
        while hi-lo>1:
            m=(lo+hi)//2
            if n_params(SearchModel(family,m,a))<100000:lo=m
            else:hi=m
        w=min([lo,hi],key=lambda x:abs(n_params(SearchModel(family,x,a))-100000))
        n=n_params(SearchModel(family,w,a))
    assert abs(n-100000)/100000<=.05, (family,mode,w,n)
    return w
_old_build_mode=build_mode
_old_param_macs=param_macs
def build_mode(family,mode):
    if not mode.startswith("auto:"):return _old_build_mode(family,mode)
    return SearchModel(family,solve_auto_width(family,mode),json.loads(mode[5:]))
def param_macs(family,mode):
    if not mode.startswith("auto:"):return _old_param_macs(family,mode)
    a=json.loads(mode[5:]);w=solve_auto_width(family,mode)
    p=a["pooling"];dim=w*(2 if p in ("mean_std","both") else 1)+(18 if p in ("raw","both") else 0)
    if family=="cnn":base=WIN*a["kernel"]*(9*w+a["layers"]*w*w)
    else:base=WIN*4*w*(9+w+(a["layers"]-1)*2*w)
    return base+dim*6+(WIN*w if p=="attention" else 0)

# @title 6. Reproducible candidate generation (matched trial budget)
# WHAT: Search identical pooling, dropout, LR, weight decay, mild augmentation choices in both families.
# CNN depth/kernel/dilation and LSTM layer count are family-specific. Known best CNN pooling is included.
def candidates(family):
    rng=np.random.default_rng(args.search_seed) # shared sampling of common hyperparameters
    n=4 if args.smoke else args.trials
    base=dict(layers=3,kernel=7,dilation="exp") if family=="cnn" else dict(layers=2)
    recipes=[]
    def add(a,lr,wd,aug,pw):
        r=dict(mode=architecture_mode(a),lr=lr,weight_decay=wd,noise=.015 if aug else 0.,gain=.04 if aug else 0.,posture_weight=pw,start="scratch")
        if r not in recipes:recipes.append(r)
    for p in ("mean_std","mean","both","attention"):
        add({**base,"pooling":p,"dropout":.1 if family=="cnn" else .0},.002,.0001,False,1.)
    while len(recipes)<n:
        p=str(rng.choice(["mean","mean_std","both","raw","attention"]))
        dr=float(rng.choice([0.,.1,.2,.3]));lr=float(rng.choice([.0005,.001,.002,.003]))
        wd=float(rng.choice([.0001,.0005,.001]));aug=bool(rng.integers(0,2));pw=float(rng.choice([1.,1.25]))
        # Sample architecture with a separate deterministic generator; preserve the shared recipe draw sequence.
        arng=np.random.default_rng(int(rng.integers(0,2**31)))
        if family=="cnn":a=dict(layers=int(arng.choice([2,3,4,5])),kernel=int(arng.choice([3,5,7])),dilation=str(arng.choice(["exp","none"])))
        else:a=dict(layers=int(arng.choice([1,2,3])))
        add({**a,"pooling":p,"dropout":dr},lr,wd,aug,pw)
    return {f"trial_{i:02d}":v for i,v in enumerate(recipes[:n])}

# @title 7. Screen then fully train finalists. Every completed run is cached.
screen=[];full=[];references=[];candidate_book={}
def write_table(rows,p):
    cols=["family","variant","seed","mode","n_params","linear_conv_rnn_macs","initial_f1","best_epoch","epochs_run","val_f1","val_acc","sit_f1","stand_f1","seconds","checkpoint"]
    pd.DataFrame([{k:r.get(k) for k in cols} for r in rows]).to_csv(p,index=False)

V4_DIR=PROJECT/"outputs_v4"
V4_MANIFEST=V4_DIR/"models/manifest.json"
if not V4_MANIFEST.exists() and (PROJECT/"HAR_V4_results.zip").exists():
    with zipfile.ZipFile(PROJECT/"HAR_V4_results.zip") as z:
        z.extractall(PROJECT)
v4=json.loads(V4_MANIFEST.read_text()) if V4_MANIFEST.exists() and not args.smoke else None
if v4 and v4.get("stage")!="validation_only":v4=None
print("V4 reference:", "available" if v4 else "not found; V1/V2 still available",flush=True)
for family in ARCHES:
    configs=candidates(family);candidate_book[family]=configs
    dump_json(candidate_book,OUT/"candidate_configs.json")
    for seed in SEEDS:
        for version in ["v1","v2","v4"]:
            if version=="v4":
                if v4 is None:continue
                e=next(e for e in v4["models"] if e["family"]==family)
                fn=next(f["file"] for f in e["files"] if f["seed"]==seed)
                p=V4_DIR/"models"/fn;mode=e["mode"];m=build_mode(family,mode).to(DEVICE)
                m.load_state_dict(torch.load(p,map_location="cpu",weights_only=True),strict=True)
            else:m,mode,p=load_start(family,seed,version)
            ev=validate(m)
            references.append(dict(family=family,variant=version+"_reference",seed=seed,mode=mode,n_params=n_params(m),linear_conv_rnn_macs=param_macs(family,mode),initial_f1=ev["val_f1"],best_epoch=0,epochs_run=0,seconds=0.,checkpoint=str(p.resolve()),**ev))
    write_table(references,OUT/"references.csv")
    MAX_EPOCHS=1 if args.smoke else args.screen_epochs;PATIENCE=10
    for name,cfg in configs.items():
        r=fit(family,0,"screen_"+name,cfg)
        screen.append(r);write_table(screen,OUT/"screen_per_seed.csv")
        print(f"SCREEN {family} {name} F1={r['val_f1']:.4f}",flush=True)
    ranked=sorted([r for r in screen if r["family"]==family],key=lambda r:(-r["val_f1"],r["linear_conv_rnn_macs"],r["variant"]))
    finalists=[r["variant"].removeprefix("screen_") for r in ranked[:min(args.top,len(ranked))]]
    print("FINALISTS",family,finalists,flush=True)
    MAX_EPOCHS=1 if args.smoke else args.epochs;PATIENCE=18
    for name in finalists:
        for seed in SEEDS:
            r=fit(family,seed,"final_"+name,configs[name]);full.append(r);write_table(full,OUT/"final_per_seed.csv")
rows=references+full
df=pd.DataFrame(rows)
summary=df.groupby(["family","variant"],as_index=False).agg(
    val_f1_mean=("val_f1","mean"),val_f1_std=("val_f1","std"),val_acc_mean=("val_acc","mean"),
    sit_f1_mean=("sit_f1","mean"),stand_f1_mean=("stand_f1","mean"),n_params=("n_params","first"),
    macs=("linear_conv_rnn_macs","first"),n_seeds=("seed","nunique")).sort_values(["family","val_f1_mean","n_params"],ascending=[True,False,True])
summary.to_csv(OUT/"validation_summary.csv",index=False)
print("FINAL VALIDATION SUMMARY (NOT TEST)",summary.to_string(index=False),flush=True)
# @title 6. Select, export & verify
# WHAT: Pick one variant per family by mean validation F1. Reference may win; choose smaller model for exact ties.
selected=[]
for family in ARCHES:
    ss=summary[(summary.family==family)&(summary.n_seeds==len(SEEDS))]
    best=ss.iloc[0]
    variant=best.variant
    ref=ss[ss.variant==("v4_reference" if "v4_reference" in ss.variant.values else "v2_reference")].iloc[0]
    e=dict(family=family,variant=variant,mode=None,val_f1_mean=float(best.val_f1_mean),previous_f1_mean=float(ref.val_f1_mean),previous_variant=str(ref.variant),
           delta_pp=float(100*(best.val_f1_mean-ref.val_f1_mean)),n_params=int(best.n_params),macs=int(best.macs),files=[])
    for seed in SEEDS:
        r=next(r for r in rows if r["family"]==family and r["seed"]==seed and r["variant"]==variant)
        mode=r["mode"];e["mode"]=mode
        p=Path(r["checkpoint"]) if variant.endswith("_reference") else OUT/"runs"/r["checkpoint"]
        m=build_mode(family,mode).to(DEVICE)
        m.load_state_dict(torch.load(p,map_location="cpu",weights_only=True),strict=True)
        out=OUT/"models"/f"{family}_seed{seed}.pt"
        save_weights(m,out)
        assert abs(validate(m)["val_f1"]-r["val_f1"])<1e-5
        e["files"].append({"seed":seed,"file":out.name,"val_f1":r["val_f1"],"best_epoch":r["best_epoch"]})
    selected.append(e)
assert abs(selected[0]["n_params"]-selected[1]["n_params"])/max(e["n_params"] for e in selected)<=.05
dump_json(dict(stage="synthetic_smoke" if args.smoke else "validation_only",cache_version="auto.1",candidate_configs=candidate_book,
               max_epochs=MAX_EPOCHS,screen_epochs=args.screen_epochs,seed_list=SEEDS,normalization={"mean":mean.ravel().tolist(),"std":std.ravel().tolist()},
               channels=CHANNEL_NAMES,activities=ACTIVITY_NAMES,window=128,models=selected),OUT/"models"/"manifest.json")
dump_json(selected,OUT/"selection.json")
print("SELECTED:",json.dumps(selected,indent=2),flush=True)

# @title 7. Compare actual inference latency of references and selected V4 (synthetic input)
# WHAT: Interleaved median/P95, CPU single thread and CUDA batch 1, includes correction operations.
torch.set_num_threads(1)
def benchmark(device):
    models={}
    for fam in ARCHES:
        for ver in ("v1","v2"):
            models[fam+"_"+ver]=load_start(fam,0,ver)[0].to(device).eval()
        if v4:
            e4=next(e for e in v4["models"] if e["family"]==fam)
            f4=next(f for f in e4["files"] if f["seed"]==0)
            m4=build_mode(fam,e4["mode"])
            m4.load_state_dict(torch.load(V4_DIR/"models"/f4["file"],map_location="cpu",weights_only=True))
            models[fam+"_v4"]=m4.to(device).eval()
        e=next(e for e in selected if e["family"]==fam)
        m=build_mode(fam,e["mode"])
        m.load_state_dict(torch.load(OUT/"models"/e["files"][0]["file"],map_location="cpu",weights_only=True))
        models[fam+"_selected"]=m.to(device).eval()
    x=torch.randn(1,9,128,device=device)
    times={n:[] for n in models}
    rng=np.random.default_rng(42)
    def sync():
        if device.type=="cuda":torch.cuda.synchronize()
    with torch.inference_mode():
        for m in models.values():
            for _ in range(30):m(x)
        sync()
        for _ in range(5 if args.smoke else 30):
            for n in rng.permutation(list(models)):
                for _ in range(10):
                    sync();t=time.perf_counter_ns();models[n](x);sync()
                    times[n].append((time.perf_counter_ns()-t)/1e6)
    return [dict(device=str(device),model=n,median_ms=float(np.median(t)),p95_ms=float(np.percentile(t,95)),
                 calls=len(t),n_params=n_params(models[n]),threads=1 if device.type=="cpu" else None) for n,t in times.items()]
lat=benchmark(torch.device("cpu"))
if DEVICE.type=="cuda":lat+=benchmark(DEVICE)
pd.DataFrame(lat).to_csv(OUT/"latency.csv",index=False)
print(pd.DataFrame(lat).to_string(index=False),flush=True)
dump_json(dict(torch=torch.__version__,python=platform.python_version(),device=str(DEVICE),
               gpu=torch.cuda.get_device_name(0) if DEVICE.type=="cuda" else None,amp=AMP,smoke=args.smoke),OUT/"environment.json")
# Package only the results and selected weights (not all experiment caches).
archive=PROJECT/("HAR_AUTO_smoke_results.zip" if args.smoke else "HAR_AUTO_results.zip")
with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
    for p in OUT.rglob("*"):
        if p.is_file() and "runs" not in p.relative_to(OUT).parts:z.write(p,Path(OUT.name)/p.relative_to(OUT))
    # Include detailed histories without redundant checkpoint weights.
    for p in (OUT/"runs").glob("*.json"):z.write(p,Path(OUT.name)/"runs"/p.name)
    z.write(Path(__file__),Path(__file__).name)
print("Download:",archive,flush=True)
