"""UCI HAR leave-one-channel-group-out ablation; original baseline recipe.
Run: python har_feature_ablation.py --dataset <UCI ZIP or extracted directory> --out results
Full run requires CUDA unless --allow-cpu. --smoke is a tiny end-to-end check, not a result.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, io, hashlib, json, time, math, copy, random, zipfile, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
WIN, N_CLASSES, N_CHANNELS = 128, 6, 9
ACTIVITY_NAMES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
CHANNEL_NAMES = [f"{s}_{d}" for s in ("body_acc","body_gyro","total_acc") for d in "xyz"]
TRAIN_SUBJECTS = [1,5,6,7,8,11,14,15,17,19,21,25,26,27,28,29,30]
VAL_SUBJECTS = [3,16,22,23]
TRAIN_CFG = dict(batch_size=256, lr=2e-3, weight_decay=1e-4, max_epochs=150, patience=25,
                 label_smoothing=0.05, grad_clip=1.0, sched_factor=0.5, sched_patience=8)
GROUPS = {"full": [],"no_gyro":[3,4,5],"no_body_acc":[0,1,2],"no_total_acc":[6,7,8]}
SPECS = {"cnn":dict(name="CNN-100k",family="cnn",budget=100000,window=128,arch=dict(n_layers=3,kernel_size=7,dilation="exp",dropout=.1)),
         "lstm":dict(name="LSTM-100k",family="lstm",budget=100000,window=128,arch=dict(num_layers=2,pooling="mean",dropout=0.,bidirectional=False))}
QUICK = False
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True,warn_only=True)
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
# @title 5.1 Model definitions
# WHAT: The two model families. Both take x of shape (batch, 9 channels, T time steps) -> 6 logits.
#
# DilatedResCNN (1D dilated residual CNN):
#   stem conv (9 -> C channels), then L residual blocks. Block i uses dilation 2**i, i.e. the kernel
#   skips 2**i - 1 samples, so each extra layer doubles how far back in time the network can "see"
#   (its receptive field) without adding parameters. All time steps are computed in parallel.
#   Global average pooling over time + a linear layer produce the class scores.
#
# RNNClassifier (LSTM / GRU / vanilla RNN):
#   reads the 128 time steps one after another (sequential). The window is summarised either by the
#   last hidden state ("last") or by averaging the hidden states over time ("mean").
# --- Dilated residual 1D CNN -------------------------------------------------------------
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

# @title 5.2 Parameter counting, width solver, model factory, receptive field, MACs
# WHAT: Tools for a FAIR comparison (professor feedback 1: same number of trainable parameters).
# - count_params: number of trainable weights.
# - solve_width: binary search over the width (CNN channels C or RNN hidden size H) so that the model's
#   parameter count is as close as possible to a budget (e.g. 100k); fails if it is more than 5% off.
# - build_model: turns a "spec" (family + architecture + budget) into a model with the solved width.
# - receptive_field: how many input steps one CNN output can see: 1 + (k-1) * (1 + sum of dilations).
# - count_macs: multiply-accumulate operations of one forward pass = compute cost (hooks on each layer).
# - describe_spec: one table row (width, params, MACs, RF) for any spec.
def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Binary search: parameter count grows monotonically with width, so we can bisect on it.
def solve_width(build_fn, budget: int, lo: int = 4, hi: int = 1024, tol: float = 0.05):
    """Integer width whose parameter count is closest to `budget` (params grow monotonically with width)."""
    memo = {}
    def n(w):
        if w not in memo:
            memo[w] = count_params(build_fn(w))
        return memo[w]
    if n(hi) <= budget:
        best = hi
    elif n(lo) >= budget:
        best = lo
    else:
        a, b = lo, hi                                   # invariant: n(a) < budget <= n(b)
        while b - a > 1:
            m = (a + b) // 2
            a, b = (a, m) if n(m) >= budget else (m, b)
        best = a if abs(n(a) - budget) <= abs(n(b) - budget) else b
    err = abs(n(best) - budget) / budget
    if err > tol:
        raise ValueError(f"budget {budget}: best width {best} has {n(best)} params ({100 * err:.1f}% off, tol {100 * tol:.0f}%)")
    return best, n(best)

# Fill in default values so that two specs describing the same model are identical.
def normalize_spec(spec: dict) -> dict:
    """Copy of spec with defaults filled in, so equivalent specs map to the same cache key."""
    s = copy.deepcopy(spec)
    s.setdefault("window", WIN)
    a = dict(s["arch"])
    if s["family"] == "cnn":
        a.setdefault("dilation", "exp"); a.setdefault("dropout", 0.1)
    else:
        a.setdefault("num_layers", 1); a.setdefault("pooling", "last")
        a.setdefault("dropout", 0.0); a.setdefault("bidirectional", False)
    s["arch"] = a
    return s

def _build_fn(spec: dict):
    s = normalize_spec(spec); a = s["arch"]
    if s["family"] == "cnn":
        return lambda w: DilatedResCNN(w, a["n_layers"], a["kernel_size"], a["dilation"], a["dropout"])
    return lambda w: RNNClassifier(w, s["family"], a["num_layers"], a["bidirectional"], a["pooling"], a["dropout"])

_WIDTH_CACHE = {}
def _spec_core(spec: dict) -> dict:
    s = normalize_spec(spec)
    return {k: s[k] for k in ("family", "budget", "arch", "window")}

# Width is solved once per architecture and cached; the seed fixes the random initial weights.
def build_model(spec: dict, seed=None):
    """Returns (model on CPU, width, n_params). If seed is given, weights are initialised after set_seed(seed)."""
    fn = _build_fn(spec)
    key = json.dumps({k: v for k, v in _spec_core(spec).items() if k != "window"}, sort_keys=True)
    if key not in _WIDTH_CACHE:
        _WIDTH_CACHE[key] = solve_width(fn, spec["budget"])
    width, n_params = _WIDTH_CACHE[key]
    if seed is not None:
        set_seed(seed)
    model = fn(width)
    assert count_params(model) == n_params
    return model, width, n_params

def receptive_field(spec: dict):
    s = normalize_spec(spec)
    if s["family"] != "cnn":
        return None
    a = s["arch"]
    d = [2 ** i if a["dilation"] == "exp" else 1 for i in range(a["n_layers"])]
    return 1 + (a["kernel_size"] - 1) * (1 + sum(d))

# Forward hooks add up the multiply-accumulate operations of conv, linear and recurrent layers.
def count_macs(model: nn.Module, T: int = WIN) -> int:
    total, hooks = [0], []
    def conv_hook(m, inp, out):
        total[0] += m.out_channels * out.shape[-1] * (m.in_channels // m.groups) * m.kernel_size[0]
    def lin_hook(m, inp, out):
        total[0] += m.in_features * m.out_features * (out.numel() // out.shape[-1])
    def rnn_hook(m, inp, out):
        G = {"LSTM": 4, "GRU": 3, "RNN": 1}[type(m).__name__]
        steps, H, dirs = inp[0].shape[1], m.hidden_size, 2 if m.bidirectional else 1
        for layer in range(m.num_layers):
            in_size = m.input_size if layer == 0 else H * dirs
            total[0] += dirs * steps * G * (in_size + H) * H
    for mod in model.modules():
        if isinstance(mod, nn.Conv1d): hooks.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear): hooks.append(mod.register_forward_hook(lin_hook))
        elif isinstance(mod, (nn.LSTM, nn.GRU, nn.RNN)): hooks.append(mod.register_forward_hook(rnn_hook))
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            model(torch.zeros(1, N_CHANNELS, T, device=next(model.parameters()).device))
    finally:
        for h in hooks: h.remove()
        model.train(was_training)
    return int(total[0])

_DESC_CACHE = {}
def describe_spec(spec: dict) -> dict:
    s = normalize_spec(spec)
    key = json.dumps(_spec_core(s), sort_keys=True)
    if key not in _DESC_CACHE:
        model, width, n_params = build_model(s)
        _DESC_CACHE[key] = dict(family=s["family"], budget=s["budget"], width=width, n_params=n_params,
                                macs=count_macs(model, s["window"]), rf=receptive_field(s), window=s["window"],
                                **{f"arch_{k}": v for k, v in s["arch"].items()})
    return {"name": s.get("name", ""), **_DESC_CACHE[key]}

# @title 6.1 Batching, evaluation, metrics
# WHAT: Helpers used by training and evaluation.
# - crop_center: keeps the middle `window` steps (used by the input-window-length ablation).
# - iterate_minibatches: slices GPU tensors with a (seeded) random permutation -> fast, no DataLoader.
# - macro_f1_np: fast Macro-F1 from a confusion matrix (used inside the bootstrap, 1000 repetitions).
# - evaluate: accuracy, Macro-F1 (mean of the per-class F1 scores, so every activity counts equally),
#   per-class F1 and predicted probabilities, always in full fp32 precision.
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

def crop_center(X: torch.Tensor, window: int) -> torch.Tensor:
    T = X.shape[-1]
    if window >= T:
        return X
    start = (T - window) // 2
    return X[..., start:start + window]

def iterate_minibatches(X, y, batch_size: int, gen=None):
    N = X.shape[0]
    idx = torch.randperm(N, generator=gen).to(X.device) if gen is not None else None
    for i in range(0, N, batch_size):
        if idx is None:
            yield X[i:i + batch_size], y[i:i + batch_size]
        else:
            j = idx[i:i + batch_size]
            yield X[j], y[j]

# Macro-F1 = unweighted mean of per-class F1, so rare and frequent activities count equally.
def macro_f1_np(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = N_CLASSES) -> float:
    """Fast macro-F1 (identical to sklearn's f1_score(average='macro') when all classes occur in y_true)."""
    cm = np.bincount(n_classes * y_true + y_pred, minlength=n_classes ** 2).reshape(n_classes, n_classes)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(f1.mean())

@torch.no_grad()
# Evaluation never uses mixed precision and never updates weights (model.eval(), no_grad).
def evaluate(model: nn.Module, X: torch.Tensor, y: torch.Tensor, batch_size: int = 1024) -> dict:
    model.eval()
    logits = torch.cat([model(xb).float() for xb, _ in iterate_minibatches(X, y, batch_size)])
    loss = nn.functional.cross_entropy(logits, y).item()
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    y_true, y_pred = y.cpu().numpy(), probs.argmax(1)
    return {"loss": loss, "acc": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
            "per_class_f1": f1_score(y_true, y_pred, average=None, labels=list(range(N_CLASSES)), zero_division=0).tolist(),
            "y_pred": y_pred, "probs": probs}

# @title 6.2 Training loop with AMP, early stopping, best-weight restore
# WHAT: Train one model with one seed.
# Recipe (identical for every deep model):
#   AdamW optimizer, cross-entropy with label smoothing 0.05, gradient clipping,
#   ReduceLROnPlateau: halve the learning rate when validation Macro-F1 stops improving,
#   early stopping: stop after `patience` epochs without improvement and RESTORE the best weights.
# On CUDA, autocast(fp16) + GradScaler (mixed precision) make training faster.
_AMP_ANNOUNCED = False
LOG_EVERY = 1 if QUICK else 5     # print an epoch line every LOG_EVERY epochs (keeps the output readable)

def train_model(spec: dict, seed: int, train_cfg: dict = None, data: dict = None, verbose: bool = True) -> dict:
    global _AMP_ANNOUNCED
    cfg = train_cfg or TRAIN_CFG
    data = data or DATA_T
    s = normalize_spec(spec)
    Xtr, ytr = crop_center(data["train"][0], s["window"]), data["train"][1]
    Xva, yva = crop_center(data["val"][0], s["window"]), data["val"][1]

    model, width, n_params = build_model(s, seed=seed)
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=cfg["sched_factor"], patience=cfg["sched_patience"])
    crit = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    scaler = torch.amp.GradScaler("cuda") if USE_AMP else None
    if USE_AMP and not _AMP_ANNOUNCED:
        print("AMP enabled (fp16 autocast + GradScaler) for training")
        _AMP_ANNOUNCED = True
    gen = torch.Generator().manual_seed(seed)

    best_f1, best_state, best_epoch, bad, history = -1.0, None, 0, 0, []
    t0 = time.time()
    for epoch in range(1, cfg["max_epochs"] + 1):
        te = time.time()
        model.train()
        tot, n = 0.0, 0
        for xb, yb in iterate_minibatches(Xtr, ytr, cfg["batch_size"], gen):
            opt.zero_grad(set_to_none=True)
            # mixed precision: forward in fp16, loss scaling avoids underflow of small gradients
            if USE_AMP:
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = crit(model(xb), yb)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
                scaler.step(opt); scaler.update()
            else:
                loss = crit(model(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
                opt.step()
            tot += loss.item() * len(yb); n += len(yb)
        ev = evaluate(model, Xva, yva)
        # learning-rate schedule and early stopping both follow validation Macro-F1
        sched.step(ev["macro_f1"])
        lr = opt.param_groups[0]["lr"]
        history.append(dict(epoch=epoch, train_loss=tot / n, val_loss=ev["loss"], val_f1=ev["macro_f1"], val_acc=ev["acc"], lr=lr))
        if verbose and (epoch == 1 or epoch % LOG_EVERY == 0):
            print(f"[{s.get('name', s['family'])} s{seed}] ep {epoch:02d} loss {tot / n:.4f} val_f1 {ev['macro_f1']:.4f} "
                  f"val_acc {ev['acc']:.4f} lr {lr:.1e} {time.time() - te:.1f}s", flush=True)
        # keep a CPU copy of the best weights; they are restored after training
        if ev["macro_f1"] > best_f1 + 1e-6:
            best_f1, best_epoch, bad = ev["macro_f1"], epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_ev = ev
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    return {"model": model, "history": history, "best_epoch": best_epoch, "val_f1": best_ev["macro_f1"],
            "val_acc": best_ev["acc"], "val_per_class_f1": best_ev["per_class_f1"], "train_time_s": time.time() - t0,
            "epochs_run": len(history), "width": width, "n_params": n_params}

def read_training_archive(path):
    """Only read official train files (never load the official test partition)."""
    path=Path(path)
    candidates=["subject_train.txt","y_train.txt"]+[f"Inertial Signals/{c}_train.txt" for c in CHANNEL_NAMES]
    if path.is_dir():
        roots=[p.parent for p in path.rglob("subject_train.txt") if p.parent.name=="train" and "__MACOSX" not in p.parts]
        if len(roots)!=1: raise ValueError(f"Expected one train folder, got {roots}")
        content={c:(roots[0]/c).read_bytes() for c in candidates}
    else:
        with zipfile.ZipFile(path) as outer:
            nested=[p for p in outer.namelist() if p.lower().endswith(".zip") and "__MACOSX" not in p]
            z=zipfile.ZipFile(io.BytesIO(outer.read(nested[0]))) if nested else outer
            try:
                suffix="/train/subject_train.txt"
                rootnames=[p for p in z.namelist() if (p.endswith(suffix) or p=="train/subject_train.txt") and "__MACOSX" not in p]
                if len(rootnames)!=1: raise ValueError(f"Ambiguous train archive {rootnames}")
                base=rootnames[0].rsplit("/",1)[0]
                content={c:z.read(base+"/"+c) for c in candidates}
            finally:
                if z is not outer:z.close()
    fingerprint=hashlib.sha256()
    for c in candidates:fingerprint.update(content[c])
    X=np.stack([np.loadtxt(io.BytesIO(content[f"Inertial Signals/{c}_train.txt"]),dtype=np.float32) for c in CHANNEL_NAMES],axis=1)
    y=np.loadtxt(io.BytesIO(content["y_train.txt"]),dtype=np.int64)-1
    subjects=np.loadtxt(io.BytesIO(content["subject_train.txt"]),dtype=np.int64)
    assert X.shape==(7352,9,128) and y.shape==subjects.shape==(7352,)
    assert set(subjects)==set(TRAIN_SUBJECTS+VAL_SUBJECTS)
    tr=np.isin(subjects,TRAIN_SUBJECTS);va=np.isin(subjects,VAL_SUBJECTS)
    assert (tr.sum(),va.sum())==(5952,1400) and not (tr&va).any()
    mean=X[tr].mean(axis=(0,2),dtype=np.float64)[:,None].astype(np.float32)
    std=np.maximum(X[tr].std(axis=(0,2),dtype=np.float64)[:,None],1e-8).astype(np.float32)
    data={name:((X[m]-mean)/std,y[m],subjects[m]) for name,m in (("train",tr),("val",va))}
    return data,mean,std,fingerprint.hexdigest()

def mask_group(data,group):
    result={}
    for key,(X,y,subject) in data.items():
        x=X.copy();x[:,GROUPS[group],:]=0.
        # All other input channels are bit-identical to FULL baseline.
        keep=[i for i in range(9) if i not in GROUPS[group]]
        assert np.array_equal(x[:,keep,:],X[:,keep,:])
        assert np.count_nonzero(x[:,GROUPS[group],:])==0
        result[key]=(torch.from_numpy(x).to(DEVICE),torch.from_numpy(y).to(DEVICE))
    return result

def write_summary(out):
    rows=[json.loads(p.read_text()) for p in sorted((out/"runs").glob("*/metrics.json"))]
    if not rows:return
    d=pd.DataFrame(rows).sort_values(["family","group","seed"])
    d.to_csv(out/"per_seed.csv",index=False)
    paired=d.merge(d[d.group=="full"][["family","seed","val_f1"]].rename(columns={"val_f1":"full_f1"}),on=["family","seed"],how="left")
    paired["delta_f1_pp"]=(paired.val_f1-paired.full_f1)*100
    paired.to_csv(out/"paired_deltas.csv",index=False)
    metrics=["val_f1","val_acc","delta_f1_pp"]+["f1_"+c for c in ACTIVITY_NAMES]
    grouped=paired.groupby(["family","group"],sort=False)
    summary=grouped[metrics].agg(["mean","std","min"])
    summary.columns=["_".join(c) for c in summary.columns]
    summary["n_seeds"]=grouped.seed.nunique()
    summary.reset_index().to_csv(out/"summary.csv",index=False)
    # Mean row-normalized confusion matrix across seeds.
    cmrows=[]
    for (family,group),g in d.groupby(["family","group"]):
        cms=[np.load(out/"runs"/f"{family}_{group}_s{seed}"/"confusion.npy") for seed in g.seed]
        norms=np.stack([m / np.maximum(m.sum(1,keepdims=True),1) for m in cms])
        for i in range(6):
            for j in range(6):
                cmrows.append(dict(family=family,group=group,true=ACTIVITY_NAMES[i],pred=ACTIVITY_NAMES[j],mean_fraction=norms[:,i,j].mean(),total_count=sum(m[i,j] for m in cms)))
    pd.DataFrame(cmrows).to_csv(out/"confusion_mean.csv",index=False)
    print(summary[["val_f1_mean","val_acc_mean","delta_f1_pp_mean","n_seeds"]].round(4).to_string(),flush=True)
    try:
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(10,5));s=summary.reset_index()
        groups=list(GROUPS); xx=np.arange(len(groups))
        for k,f in enumerate(SPECS):
            n=s[s.family==f].set_index("group").reindex(groups)
            ax.bar(xx+(k-.5)*.36,100*n.val_f1_mean,width=.36,yerr=100*n.val_f1_std.fillna(0),label=f.upper(),capsize=4)
        ax.set_xticks(xx,groups);ax.set_ylabel("Validation Macro-F1 (%)");ax.set_ylim(0,100);ax.legend()
        ax.set_title("SMOKE TEST — not reportable" if "smoke" in out.name else "Input feature ablation")
        fig.tight_layout();fig.savefig(out/"ablation_f1.png",dpi=200);plt.close(fig)
    except ImportError:pass

def run(dataset,out,smoke=False,allow_cpu=False):
    global QUICK,DEVICE,USE_AMP,LOG_EVERY
    QUICK=smoke;LOG_EVERY=1 if smoke else 5
    if DEVICE.type!="cuda" and not smoke and not allow_cpu:
        raise RuntimeError("Full ablation needs CUDA for practical runtime. Use Colab GPU or explicitly allow CPU.")
    if DEVICE.type=="cpu":torch.set_num_threads(min(4,os.cpu_count() or 1))
    out=Path(out);out.mkdir(parents=True,exist_ok=True);(out/"runs").mkdir(exist_ok=True)
    data,mean,std,fp=read_training_archive(dataset)
    cfg=dict(TRAIN_CFG)
    seeds=[0] if smoke else [0,1,2]
    if smoke:
        cfg.update(max_epochs=1,patience=1,batch_size=32)
        # Stratified tiny subset for execution verification only; normalization still fitted on full train.
        for k,(x,y,s) in data.items():
            idx=np.concatenate([np.flatnonzero(y==i)[:16] for i in range(6)])
            data[k]=(x[idx],y[idx],s[idx])
    manifest=dict(protocol="v1-channel-ablation-zero-after-zscore",script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest() if "__file__" in globals() else "notebook",smoke=smoke,data_sha256=fp,train_subjects=TRAIN_SUBJECTS,val_subjects=VAL_SUBJECTS,train_cfg=cfg,seeds=seeds,groups=GROUPS,specs=SPECS,torch=str(torch.__version__),device=str(DEVICE),amp=USE_AMP,train_n=len(data["train"][1]),val_n=len(data["val"][1]),channel_order=CHANNEL_NAMES)
    mp=out/"protocol.json"
    if mp.exists() and json.loads(mp.read_text())!=manifest:raise RuntimeError("Output directory has different protocol. Use a new directory.")
    mp.write_text(json.dumps(manifest,indent=2))
    np.savez(out/"normalization.npz",mean=mean,std=std)
    print("Protocol:",manifest,flush=True)
    for family,spec in SPECS.items():
        desc=describe_spec(spec)
        assert desc["n_params"]=={"cnn":99702,"lstm":100220}[family]
        assert desc["macs"]=={"cnn":12607122,"lstm":12577302}[family]
        for group in GROUPS:
            masked=mask_group(data,group)
            for seed in seeds:
                rd=out/"runs"/f"{family}_{group}_s{seed}";rd.mkdir(exist_ok=True)
                if (rd/"metrics.json").exists() and all((rd/f).exists() for f in ["model.pt","confusion.npy","predictions.csv","history.csv"]):
                    print("Resume: skip completed",rd.name,flush=True);continue
                print("Training",rd.name,flush=True)
                result=train_model({**spec,"name":rd.name},seed,cfg,masked,verbose=True)
                ev=evaluate(result["model"],*masked["val"])
                assert abs(ev["macro_f1"]-result["val_f1"])<1e-6
                y=data["val"][1];pred=ev["y_pred"]
                cm=confusion_matrix(y,pred,labels=list(range(6)))
                np.save(rd/"confusion.npy",cm)
                pd.DataFrame(dict(subject=data["val"][2],true=y,pred=pred)).to_csv(rd/"predictions.csv",index=False)
                pd.DataFrame(result["history"]).to_csv(rd/"history.csv",index=False)
                torch.save(dict(model={k:v.detach().cpu() for k,v in result["model"].state_dict().items()},spec=spec,group=group,mask=GROUPS[group],norm_mean=torch.from_numpy(mean),norm_std=torch.from_numpy(std)),rd/"model.pt")
                row=dict(family=family,group=group,seed=seed,n_params=desc["n_params"],macs=desc["macs"],val_f1=ev["macro_f1"],val_acc=ev["acc"],best_epoch=result["best_epoch"],epochs_run=result["epochs_run"],train_time_s=result["train_time_s"],**{"f1_"+name:v for name,v in zip(ACTIVITY_NAMES,ev["per_class_f1"])})
                (rd/"metrics.json").write_text(json.dumps(row,indent=2))
                write_summary(out)
                del result
    print(f"Completed {len(list((out/'runs').glob('*/metrics.json')))} / {len(SPECS)*len(GROUPS)*len(seeds)} runs")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--allow-cpu",action="store_true")
    a=p.parse_args()
    run(a.dataset,a.out,a.smoke,a.allow_cpu)
