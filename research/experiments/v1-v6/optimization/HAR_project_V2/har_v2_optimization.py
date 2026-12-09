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
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "models").mkdir(exist_ok=True)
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
print("Device:", DEVICE, "| V2 output:", OUT)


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


# @title 4. Compare the V1 head and V2 replacement heads
# WHAT: Same three seeds, candidate modes, C values and fitting method for each model family.
#       Embeddings come from V1; freeze encoder while fitting a train-only standardized multinomial
#       linear classifier, then fold the scaler into the new torch head. No official test access.
#       Full model count, not just the newly fitted head, is used for size matching. The pair branch preserves the joint Sit/Stand probability mass while correcting their relative scores.
rows = []
logits_store = {}
heads = {}
C_VALUES = [0.01, 0.1, 1.0, 10.0]
def record(family, seed, variant, logits, total, head_n):
    pred = logits.argmax(1)
    pc = f1_score(yva,pred,labels=np.arange(N_CLASSES),average=None,zero_division=0)
    rows.append(dict(family=family,seed=seed,variant=variant,n_params=total,head_params=head_n,
                     val_f1=float(pc.mean()),val_acc=accuracy_score(yva,pred),
                     sit_f1=pc[3],stand_f1=pc[4]))
    logits_store[(family,seed,variant)] = logits

# Stats are independent of the model and only computed once for each dataset.
S_tr = {mode:batches(Xtr,lambda x:stats(x,mode)) for mode in MODES}
S_va = {mode:batches(Xva,lambda x:stats(x,mode)) for mode in MODES}
for family in ARCHES:
    for seed in SEEDS:
        m = load_v1(family,seed)
        old_w = m.head.weight.detach().cpu().numpy().copy()
        old_b = m.head.bias.detach().cpu().numpy().copy()
        tr_emb, va_emb = extract_base(m,Xtr), extract_base(m,Xva)
        base_logits = va_emb @ old_w.T + old_b
        record(family,seed,"v1",base_logits,n_params(m),old_w.size+old_b.size)
        for mode, extra in MODES.items():
            ft = np.concatenate([tr_emb,S_tr[mode]],axis=1)
            fv = np.concatenate([va_emb,S_va[mode]],axis=1)
            scaler = StandardScaler().fit(ft)
            ft_s = scaler.transform(ft)
            for c in C_VALUES:
                # Limit BLAS parallelism: tiny linear models should remain CPU-efficient.
                with threadpool_limits(limits=2):
                    lr = LogisticRegression(C=c,max_iter=1000,solver="lbfgs").fit(ft_s,ytr)
                w = lr.coef_/scaler.scale_[None,:]
                b = lr.intercept_-w@scaler.mean_
                ow = np.pad(old_w,((0,0),(0,extra)))
                for blend in [1.0, 0.5]:
                    var = f"{mode}_C{c:g}_blend{blend:g}"
                    wf,bf = blend*w+(1-blend)*ow,blend*b+(1-blend)*old_b
                    wf,bf = wf.astype(np.float32),bf.astype(np.float32)
                    logits = fv@wf.T+bf
                    total=n_params(m)+N_CLASSES*extra
                    assert abs(total-100000)/100000<=0.05
                    record(family,seed,var,logits,total,wf.size+bf.size)
                    heads[(family,seed,var)] = (mode,wf,bf)
        pairmask=np.isin(ytr,[3,4])
        for mode,extra in MODES.items():
            ft=np.concatenate([tr_emb,S_tr[mode]],axis=1)
            fv=np.concatenate([va_emb,S_va[mode]],axis=1)
            scaler=StandardScaler().fit(ft[pairmask])
            fs=scaler.transform(ft[pairmask])
            for c in C_VALUES:
                with threadpool_limits(limits=2):
                    lr=LogisticRegression(C=c,max_iter=1000,solver="lbfgs").fit(fs,ytr[pairmask]==4)
                w=lr.coef_/scaler.scale_[None,:]
                b=lr.intercept_-w@scaler.mean_
                old_pair_w=np.pad(old_w[4]-old_w[3],(0,extra))[None,:]
                old_pair_b=np.array([old_b[4]-old_b[3]])
                for blend in [0.25,0.5,0.75,1.0]:
                    var=f"pair_{mode}_C{c:g}_blend{blend:g}"
                    wf=(blend*w+(1-blend)*old_pair_w).astype(np.float32)
                    bf=(blend*b+(1-blend)*old_pair_b).astype(np.float32)
                    q=(fv@wf.T+bf).ravel()
                    mass=np.logaddexp(base_logits[:,3],base_logits[:,4])
                    z=base_logits.copy()
                    z[:,3]=mass-np.logaddexp(0,q)
                    z[:,4]=mass-np.logaddexp(0,-q)
                    total=n_params(m)+wf.size+bf.size
                    assert abs(total-100000)/100000<=.05
                    record(family,seed,var,z,total,wf.size+bf.size)
                    heads[(family,seed,var)]=("pair_"+mode,wf,bf)
        print(family,seed,"V1 F1",round(next(r["val_f1"] for r in rows if r["family"]==family and r["seed"]==seed and r["variant"]=="v1"),4),flush=True)
        pd.DataFrame(rows).to_csv(OUT/"validation_per_seed.csv",index=False)

df=pd.DataFrame(rows)
summary=df.groupby(["family","variant"],as_index=False).agg(
    val_f1_mean=("val_f1","mean"),val_f1_std=("val_f1","std"),
    val_acc_mean=("val_acc","mean"),sit_f1_mean=("sit_f1","mean"),
    stand_f1_mean=("stand_f1","mean"),n_params=("n_params","first"),head_params=("head_params","first"),
    n_seeds=("seed","nunique")).sort_values(["family","val_f1_mean"],ascending=[True,False])
summary.to_csv(OUT/"validation_summary.csv",index=False)
for fam in ARCHES:
    print(summary[summary.family==fam].head(8).to_string(index=False))


# @title 5. Select using validation only and export separate V2 candidates
# WHAT: Keep V1 if no candidate improves its three-seed validation mean.
#       Report improvement in Macro-F1, sitting and standing; verify exported logits.
#       Do not evaluate the official test set during iteration.
winners=[]
for family in ARCHES:
    ss=summary[summary.family==family]
    base=ss[ss.variant=="v1"].iloc[0]
    best=ss.iloc[0]
    if best.val_f1_mean <= base.val_f1_mean:
        best=base
    variant=best.variant
    print(f"{family}: {variant} | {base.val_f1_mean:.4f} -> {best.val_f1_mean:.4f}")
    entry=dict(family=family,variant=variant,val_f1_v1=float(base.val_f1_mean),
               val_f1_v2=float(best.val_f1_mean),delta_pp=float(100*(best.val_f1_mean-base.val_f1_mean)),
               sit_f1_v1=float(base.sit_f1_mean),sit_f1_v2=float(best.sit_f1_mean),
               stand_f1_v1=float(base.stand_f1_mean),stand_f1_v2=float(best.stand_f1_mean),
               n_params=int(best.n_params),head_params=int(best.head_params),
               seed_files=[])
    for seed in SEEDS:
        m=load_v1(family,seed)
        if variant!="v1":
            mode,w,b=heads[(family,seed,variant)]
            if mode.startswith("pair_"):
                new=PairRefit(family,mode.removeprefix("pair_")).to(DEVICE)
                new.original_head.load_state_dict(m.head.state_dict())
                m.head=nn.Identity()
                new.encoder.load_state_dict(m.state_dict(),strict=True)
                target=new.correction
            else:
                new=StatsRefit(family,mode).to(DEVICE)
                m.head=nn.Identity()
                new.encoder.load_state_dict(m.state_dict(),strict=True)
                target=new.head
            with torch.no_grad():
                target.weight.copy_(torch.from_numpy(w).to(DEVICE))
                target.bias.copy_(torch.from_numpy(b).to(DEVICE))
            m=new.eval()
        else:
            mode="v1"
        actual=batches(Xva,m)
        expected=logits_store[(family,seed,variant)]
        np.testing.assert_allclose(actual,expected,rtol=2e-4,atol=2e-4)
        assert n_params(m)==entry["n_params"]
        p=OUT/"models"/f"{family}_seed{seed}.pt"
        torch.save({k:v.detach().cpu() for k,v in m.state_dict().items()},p)
        # Rebuild from disk and verify exactly the same validation outputs.
        rebuilt=(build_v1(family) if mode=="v1" else PairRefit(family,mode.removeprefix("pair_")) if mode.startswith("pair_") else StatsRefit(family,mode)).to(DEVICE).eval()
        rebuilt.load_state_dict(torch.load(p,map_location="cpu",weights_only=True),strict=True)
        np.testing.assert_allclose(batches(Xva[:128],rebuilt),actual[:128],rtol=1e-5,atol=1e-5)
        entry["seed_files"].append(dict(seed=seed,file=p.name,mode=mode))
    winners.append(entry)
assert abs(winners[0]["n_params"]-winners[1]["n_params"])/max(w["n_params"] for w in winners) <= .05
manifest=dict(stage="validation_only",cache_version="v2-head-refit",seeds=SEEDS,
              channels=CHANNEL_NAMES,activities=ACTIVITY_NAMES,norm_mean=mean.ravel().tolist(),
              norm_std=std.ravel().tolist(),window=WIN,models=winners,
              caveat="Frozen V1 encoders; refitted heads. Test set NOT evaluated. Original phone app does not yet support StatsRefit or PairRefit.")
(OUT/"models"/"manifest.json").write_text(json.dumps(manifest,indent=2))
(OUT/"selection.json").write_text(json.dumps(winners,indent=2))
print(json.dumps(winners,indent=2))


# @title 6. Optional CPU latency benchmark (no test data)
# WHAT: Compare V1 vs selected V2 using synthetic windows on the SAME CPU, batch=1,
#       one thread, 50 warmups, 500 interleaved calls per model. Include counted conv/RNN/linear MACs.
manifest=json.loads((OUT/"models"/"manifest.json").read_text())
models={}
macs={}
base_macs={"cnn":12607122,"lstm":12577302}
for e in manifest["models"]:
    family=e["family"]
    models[family+"_v1"]=load_v1(family,0).cpu().eval()
    mode=e["seed_files"][0]["mode"]
    mdl=build_v1(family) if mode=="v1" else PairRefit(family,mode.removeprefix("pair_")) if mode.startswith("pair_") else StatsRefit(family,mode)
    mdl.load_state_dict(torch.load(OUT/"models"/e["seed_files"][0]["file"],map_location="cpu",weights_only=True),strict=True)
    models[family+"_v2"]=mdl.cpu().eval()
    macs[family+"_v1"]=base_macs[family]
    macs[family+"_v2"]=base_macs[family]+(0 if mode=="v1" else WIDTHS[family]+MODES[mode.removeprefix("pair_")] if mode.startswith("pair_") else N_CLASSES*MODES[mode])
torch.set_num_threads(1)
torch.manual_seed(42)
x=torch.randn(1,9,128)
times={k:[] for k in models}
rng=np.random.default_rng(42)
with torch.inference_mode():
    for m in models.values():
        for _ in range(50): m(x)
    for _ in range(50):
        for name in rng.permutation(list(models)):
            for _ in range(10):
                start=time.perf_counter_ns(); models[name](x); times[name].append((time.perf_counter_ns()-start)/1e6)
result=pd.DataFrame([dict(model=k,median_ms=np.median(t),p95_ms=np.percentile(t,95),n_params=n_params(models[k]),linear_conv_rnn_macs=macs[k],n_calls=len(t),threads=1) for k,t in times.items()])
result.to_csv(OUT/"cpu_latency_local.csv",index=False)
print(result.to_string(index=False))
import platform
cpu=platform.processor()
if Path("/proc/cpuinfo").exists():
    cpu=next((r.split(":",1)[1].strip() for r in Path("/proc/cpuinfo").read_text().splitlines() if r.startswith("model name")),cpu)
(OUT/"cpu_benchmark_env.json").write_text(json.dumps(dict(cpu=cpu,torch=torch.__version__,device="cpu",note="Stats and softplus/logsumexp elementwise operations are excluded from MAC counts; measured latency includes them."),indent=2))
