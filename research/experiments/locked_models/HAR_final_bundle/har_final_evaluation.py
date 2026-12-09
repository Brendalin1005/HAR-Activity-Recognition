#!/usr/bin/env python3
"""Locked final HAR evaluation; no training or model selection. Models take normalized (N,9,128) windows."""
import argparse, json, time, os, platform, zipfile, urllib.request, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
N_CHANNELS,N_CLASSES,WIN=9,6,128
WIDTHS={'cnn':67,'lstm':89}
ARCHES={'cnn':dict(dilation='exp',n_layers=3,kernel_size=7,dropout=.1),'lstm':dict(num_layers=2,pooling='mean',dropout=0.,bidirectional=False)}
MODES={'head_only':0,'posture':18,'temporal':54}
CHANNELS=[f'{s}_{a}' for s in ('body_acc','body_gyro','total_acc') for a in 'xyz']
CLASSES=['WALKING','WALKING_UPSTAIRS','WALKING_DOWNSTAIRS','SITTING','STANDING','LAYING']
SHORT=['Walk','Upstairs','Downstairs','Sit','Stand','Lie']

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
        return self.head(h.mean(dim=-1))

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

class MultiBlock(nn.Module):
    def __init__(self,w,d,drop):
        super().__init__(); a=w//2; b=w-a
        self.short=nn.Conv1d(w,a,3,padding='same',dilation=d)
        self.long=nn.Conv1d(w,b,7,padding='same',dilation=d)
        self.post=nn.Sequential(nn.BatchNorm1d(w),nn.ReLU(),nn.Dropout(drop))
    def forward(self,x): return self.post(torch.cat((self.short(x),self.long(x)),1))

class HARModel(nn.Module):
    def __init__(self,family,w,cfg,mu=None,sd=None):
        super().__init__(); self.family=family; self.cfg=cfg; self.width=w
        self.register_buffer('input_mean',torch.tensor(np.zeros(9) if mu is None else mu,dtype=torch.float32).view(1,9,1))
        self.register_buffer('input_std',torch.tensor(np.ones(9) if sd is None else sd,dtype=torch.float32).view(1,9,1))
        if family=='cnn':
            k=cfg['kernel']; self.stem=nn.Sequential(nn.Conv1d(9,w,k,padding='same'),nn.BatchNorm1d(w),nn.ReLU())
            ds=[2**i for i in range(cfg['layers'])]
            self.blocks=nn.ModuleList([MultiBlock(w,d,cfg['dropout']) if cfg['multi'] else nn.Sequential(nn.Conv1d(w,w,k,padding='same',dilation=d),nn.BatchNorm1d(w),nn.ReLU(),nn.Dropout(cfg['dropout'])) for d in ds])
        else:
            self.rnn=nn.LSTM(9,w,num_layers=cfg['layers'],batch_first=True,dropout=cfg['dropout'] if cfg['layers']>1 else 0.)
        self.pose=nn.Sequential(nn.Linear(15,24),nn.ReLU()) if cfg['gravity'] else None
        self.drop=nn.Dropout(cfg['dropout'] if family=='lstm' else 0.)
        self.head=nn.Linear(w*(2 if cfg['pool']=='mean_std' else 1)+(24 if self.pose is not None else 0),6)
    def forward(self,x):
        if self.family=='cnn':
            h=self.stem(x)
            for b in self.blocks:
                z=b(h); h=h+z if self.cfg['residual'] else z
        else: h=self.rnn(x.transpose(1,2))[0].transpose(1,2)
        fs=[h.mean(-1)]
        if self.cfg['pool']=='mean_std': fs.append(torch.sqrt(h.float().var(-1,unbiased=False)+1e-5))
        if self.pose is not None:
            raw=x.float()*self.input_std+self.input_mean
            # total acceleration minus body acceleration approximates gravity in UCI HAR.
            grav=raw[:,6:9]-raw[:,0:3]; gm=grav.mean(-1)
            direction=gm/(gm.norm(dim=1,keepdim=True)+1e-6)
            features=torch.cat((gm,direction,grav.std(-1,unbiased=False),raw[:,0:3].std(-1,unbiased=False),raw[:,3:6].std(-1,unbiased=False)),1)
            fs.append(self.pose(features))
        return self.head(self.drop(torch.cat(fs,1)))

def nparams(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)

ROOT=Path(__file__).resolve().parent

def load_models():
    lock=json.loads((ROOT/'locked_models.json').read_text())
    ref=json.loads((ROOT/'v1_norm_stats.json').read_text())
    models=[]
    for spec in lock:
        ent=spec['entry']; norm=spec['normalization']
        assert spec['channels']==CHANNELS and spec['classes']==CLASSES
        for k in ('mean','std'): np.testing.assert_allclose(norm[k],ref[k],atol=1e-6,rtol=0)
        assert sorted(e['seed'] for e in ent['files'])==[0,1,2]
        for e in ent['files']:
            p=ROOT/spec['directory']/e['file']
            sd=torch.load(p,map_location='cpu',weights_only=True)
            if spec['version']=='V5':
                # The saved stem gives the exact trained channel width.
                m=SearchModel('cnn',sd['stem.0.weight'].shape[0],json.loads(ent['mode'][5:]))
            elif spec['version']=='V6':
                m=HARModel('cnn',ent['width'],ent['config'],norm['mean'],norm['std'])
            elif spec['version']=='V2':
                assert ent['mode']=='pair_temporal'
                m=PairRefit('lstm','temporal')
            else: raise ValueError(spec['version'])
            m.load_state_dict(sd,strict=True); m.eval()
            assert nparams(m)==ent['n_params'],(spec['name'],nparams(m),ent['n_params'])
            models.append(dict(name=spec['name'],seed=e['seed'],model=m,expected_val=e['val_f1'],n_params=ent['n_params'],macs=ent['macs'],sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    return models, np.asarray(ref['mean'],dtype=np.float32).reshape(1,9,1),np.asarray(ref['std'],dtype=np.float32).reshape(1,9,1)

def locate_data(data):
    def find():
        return next((p.parent.parent for p in data.rglob('subject_train.txt') if (p.parent/'Inertial Signals').is_dir() and (p.parent.parent/'test'/'subject_test.txt').exists()),None)
    root=find()
    if root is not None:return root
    data.mkdir(parents=True,exist_ok=True); z=data/'uci_har.zip'
    if not z.exists(): urllib.request.urlretrieve('https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip',z)
    with zipfile.ZipFile(z) as f:f.extractall(data)
    for p in data.rglob('UCI HAR Dataset.zip'):
        with zipfile.ZipFile(p) as f:f.extractall(p.parent)
    root=find()
    if root is None:raise FileNotFoundError('Official UCI HAR dataset not found')
    return root

def load_split(root,split):
    p=root/split
    x=np.stack([np.loadtxt(p/'Inertial Signals'/f'{c}_{split}.txt',dtype=np.float32) for c in CHANNELS],axis=1)
    y=np.loadtxt(p/f'y_{split}.txt',dtype=np.int64)-1
    g=np.loadtxt(p/f'subject_{split}.txt',dtype=np.int64)
    assert len(x)==len(y)==len(g) and x.shape[1:]==(9,128) and np.isfinite(x).all() and set(y)==set(range(6))
    return x,y,g

@torch.inference_mode()
def infer(model,x,device):
    model.to(device).eval()
    return np.concatenate([model(torch.from_numpy(x[i:i+256]).to(device)).float().softmax(1).cpu().numpy() for i in range(0,len(x),256)])

def metrics(y,p):
    pred=p.argmax(1)
    return dict(accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,labels=range(6),average='macro',zero_division=0)),pred

@torch.inference_mode()
def benchmark(models,x,device,calls=500,warmup=75):
    # Model-only, FP32, preallocated batch-one input, sequential execution.
    # Synchronization included for CUDA; no file I/O or preprocessing timed.
    rows=[]; d=torch.device(device)
    if d.type=='cpu': torch.set_num_threads(1)
    t=torch.from_numpy(x[:1]).to(d)
    def sync():
        if d.type=='cuda':torch.cuda.synchronize(d)
    for r in models:
        m=r['model'].to(d).eval()
        for _ in range(warmup):m(t)
        sync(); ms=[]
        for _ in range(calls):
            start=time.perf_counter_ns(); m(t); sync(); ms.append((time.perf_counter_ns()-start)/1e6)
        rows.append(dict(model=r['name'],seed=r['seed'],device=str(d),median_ms=float(np.median(ms)),p95_ms=float(np.percentile(ms,95)),calls=calls,batch_size=1,precision='fp32',cpu_threads=1 if d.type=='cpu' else None,n_params=r['n_params'],linear_conv_rnn_macs=r['macs']))
        m.cpu()
    return rows

def plot_results(out,summary,classes,confusions,latency):
    order=list(summary.model)
    fig,ax=plt.subplots(figsize=(8,4.5)); ax.bar(order,100*summary.test_f1_mean,yerr=100*summary.test_f1_sd,capsize=5,color=['#3877a6','#228c7c','#b78948']); ax.set(ylabel='Test Macro-F1 (%)',ylim=(0,100),title='Mean ± SD over three seeds (single models)'); fig.tight_layout(); fig.savefig(out/'test_macro_f1.png',dpi=170);plt.close(fig)
    c=pd.DataFrame(classes); means=c.groupby(['model','activity']).f1.mean().unstack().reindex(index=order,columns=CLASSES)
    fig,ax=plt.subplots(figsize=(10,5)); means.T.mul(100).plot.bar(ax=ax); ax.set_xticklabels(SHORT,rotation=0);ax.set(ylabel='Test F1 (%)',ylim=(0,105),title='Per-class F1 (mean across seeds)');fig.tight_layout();fig.savefig(out/'per_class_f1.png',dpi=170);plt.close(fig)
    for name,cm in confusions.items():
        # Sum of the three single-model confusion matrices, then row normalization.
        frac=cm/np.maximum(cm.sum(1,keepdims=True),1); fig,ax=plt.subplots(figsize=(7,6));im=ax.imshow(frac,cmap='Blues',vmin=0,vmax=1)
        ax.set(xticks=range(6),yticks=range(6),xticklabels=SHORT,yticklabels=SHORT,xlabel='Predicted activity',ylabel='True activity',title=name+' · row-normalized test confusion (3 seeds)')
        for i in range(6):
            for j in range(6):ax.text(j,i,f'{frac[i,j]:.1%}',ha='center',va='center',color='white' if frac[i,j]>.55 else 'black',fontsize=9)
        fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(out/(name.replace(' ','_')+'_confusion.png'),dpi=170);plt.close(fig)
    l=pd.DataFrame(latency).groupby(['model','device']).median_ms.mean().unstack().reindex(order)
    for dev in l.columns:
        fig,ax=plt.subplots(figsize=(7,4)); l[dev].plot.bar(ax=ax,rot=0,color='#3877a6');ax.set(ylabel='Mean seed median (ms)',title=f'{dev.upper()} · batch-one FP32 model latency');fig.tight_layout();fig.savefig(out/('latency_'+dev.replace(':','_')+'.png'),dpi=170);plt.close(fig)
    for spec in json.loads((ROOT/'locked_models.json').read_text()):
        histories=json.loads((ROOT/spec['directory']/'histories.json').read_text())
        fig,ax=plt.subplots(figsize=(8,4)); plotted=False
        for h in sorted(histories,key=lambda h:h['seed']):
            hh=h.get('history',[]); vals=[(e['epoch'],e.get('val_f1',e.get('f1'))) for e in hh if e.get('val_f1',e.get('f1')) is not None]
            if vals: ax.plot(*zip(*vals),label=f"Seed {h['seed']}");plotted=True
        if plotted:
            ax.set(xlabel='Epoch',ylabel='Validation Macro-F1',title=spec['name']+' · recorded training history');ax.legend();fig.tight_layout();fig.savefig(out/(spec['name'].replace(' ','_')+'_training.png'),dpi=170)
        plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=ROOT/'data');p.add_argument('--out',type=Path,default=ROOT/'final_results');p.add_argument('--smoke',action='store_true');p.add_argument('--calls',type=int,default=500);a=p.parse_args()
    torch.set_num_threads(1); models,mu,sd=load_models();device='cuda' if torch.cuda.is_available() else 'cpu'
    if a.smoke:
        x=np.random.default_rng(1).normal(size=(12,9,128)).astype(np.float32)
        for r in models:
            y=infer(r['model'],x,device); assert y.shape==(12,6) and np.isfinite(y).all() and np.allclose(y.sum(1),1,atol=1e-5);print(r['name'],r['seed'],r['n_params'],'OK',flush=True)
        print('Checkpoint and synthetic forward smoke check passed. No real dataset evaluated.');return
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'test_evaluation_started.json').exists():raise RuntimeError('Test evaluation was already started in this output directory. Inspect saved results; do not silently repeat or tune on test.')
    root=locate_data(a.data); split=json.loads((ROOT/'v1_splits.json').read_text())
    # Check the fixed validation results and normalizer before opening the official test data.
    x,y,g=load_split(root,'train'); tr=np.isin(g,split['train']);va=np.isin(g,split['val']);assert len(x)==7352 and tr.sum()==5952 and va.sum()==1400 and np.all(tr|va) and not np.any(tr&va)
    np.testing.assert_allclose(mu.ravel(),x[tr].mean((0,2),dtype=np.float64),atol=1e-6,rtol=0);np.testing.assert_allclose(sd.ravel(),x[tr].std((0,2),dtype=np.float64),atol=1e-6,rtol=0)
    xv=((x[va]-mu)/sd).astype(np.float32); pre=[]
    for r in models:
        probs=infer(r['model'],xv,device); val,_=metrics(y[va],probs);r['model'].cpu(); delta=val['macro_f1']-r['expected_val'];pre.append(dict(model=r['name'],seed=r['seed'],expected_f1=r['expected_val'],reloaded_f1=val['macro_f1'],delta=delta,sha256=r['sha256']));print('Validation preflight',pre[-1],flush=True)
    pd.DataFrame(pre).to_csv(out/'validation_preflight.csv',index=False)
    if max(abs(r['delta']) for r in pre)>.005:raise RuntimeError('Checkpoint validation mismatch >0.5 percentage points; test remains unopened. Investigate preprocessing or numerical differences.')
    # Fixed checkpoint hashes and selection are recorded BEFORE accessing test labels.
    (out/'test_evaluation_started.json').write_text(json.dumps({'selection_locked':True,'models':pre,'note':'V1 official test was previously evaluated; no V5/V6 selection on test. No further tuning after this run.'},indent=2))
    xt,yt,gt=load_split(root,'test');assert len(xt)==2947 and set(gt)==set(split['test']) and not set(gt)&set(g);xt=((xt-mu)/sd).astype(np.float32)
    rows=[];classes=[];preds=[];subject_rows=[];confusions={};probs_by={}
    for r in models:
        name=r['name']; probs=infer(r['model'],xt,device);r['model'].cpu();score,pred=metrics(yt,probs)
        rows.append(dict(model=name,seed=r['seed'],**score,n_params=r['n_params'],linear_conv_rnn_macs=r['macs'],validation_f1=r['expected_val'])); print('Locked test result:',rows[-1],flush=True)
        cm=confusion_matrix(yt,pred,labels=range(6));confusions[name]=confusions.get(name,np.zeros((6,6),dtype=int))+cm
        f=f1_score(yt,pred,labels=range(6),average=None,zero_division=0)
        classes.extend(dict(model=name,seed=r['seed'],activity=c,f1=float(v)) for c,v in zip(CLASSES,f))
        for s in np.unique(gt):
            m=gt==s; sc,_=metrics(yt[m],probs[m]);subject_rows.append(dict(model=name,seed=r['seed'],subject=int(s),windows=int(m.sum()),**sc))
        probs_by.setdefault(name,[]).append(probs)
        for i,(true,p) in enumerate(zip(yt,pred)):preds.append(dict(model=name,seed=r['seed'],window=i,subject=int(gt[i]),true=int(true)+1,predicted=int(p)+1,**{f'p{j+1}':float(probs[i,j]) for j in range(6)}))
    df=pd.DataFrame(rows);df.to_csv(out/'test_per_seed.csv',index=False);pd.DataFrame(classes).to_csv(out/'per_class_f1.csv',index=False);pd.DataFrame(subject_rows).to_csv(out/'test_per_subject.csv',index=False);pd.DataFrame(preds).to_csv(out/'test_predictions.csv',index=False)
    for name,cm in confusions.items():pd.DataFrame(cm,index=CLASSES,columns=CLASSES).to_csv(out/(name.replace(' ','_')+'_confusion_counts.csv'))
    summary=df.groupby('model',sort=False).agg(test_accuracy_mean=('accuracy','mean'),test_accuracy_sd=('accuracy','std'),test_f1_mean=('macro_f1','mean'),test_f1_sd=('macro_f1','std'),n_params=('n_params','first'),linear_conv_rnn_macs=('linear_conv_rnn_macs','first'),validation_f1_mean=('validation_f1','mean')).reset_index()
    # Separately label the ensemble; latency is for individual models only.
    summary['test_ensemble_f1']=[metrics(yt,np.mean(probs_by[n],axis=0))[0]['macro_f1'] for n in summary.model]
    summary.to_csv(out/'test_summary.csv',index=False)
    # Paired subject-cluster bootstrap of the mean single-seed macro-F1 difference.
    rng=np.random.default_rng(42);subjects=np.unique(gt);groups={s:np.flatnonzero(gt==s) for s in subjects};bp=[]
    pred_by={n:[p.argmax(1) for p in pp] for n,pp in probs_by.items()}
    for _ in range(2000):
        ix=np.concatenate([groups[s] for s in rng.choice(subjects,len(subjects),replace=True)])
        scores={n:np.mean([f1_score(yt[ix],p[ix],labels=range(6),average='macro',zero_division=0) for p in pp]) for n,pp in pred_by.items()}
        bp.append([scores['V5 CNN']-scores['V2 LSTM'],scores['V6 CNN']-scores['V2 LSTM'],scores['V6 CNN']-scores['V5 CNN']])
    bs=np.array(bp); comparisons=[('V5 CNN','V2 LSTM'),('V6 CNN','V2 LSTM'),('V6 CNN','V5 CNN')]; sm=summary.set_index('model').test_f1_mean
    pd.DataFrame([dict(a=aa,b=bb,delta_f1=sm[aa]-sm[bb],ci95_low=np.quantile(bs[:,j],.025),ci95_high=np.quantile(bs[:,j],.975),bootstrap_unit='subject',n_subjects=9,n_resamples=2000) for j,(aa,bb) in enumerate(comparisons)]).to_csv(out/'paired_subject_bootstrap.csv',index=False)
    with threadpool_limits(limits=1):
        lat=benchmark(models,xv,'cpu',a.calls)
        if device=='cuda':lat+=benchmark(models,xv,'cuda',a.calls)
    pd.DataFrame(lat).to_csv(out/'latency_per_seed.csv',index=False)
    pd.DataFrame(lat).groupby(['model','device'],sort=False).agg(mean_seed_median_ms=('median_ms','mean'),mean_seed_p95_ms=('p95_ms','mean'),sd_seed_median_ms=('median_ms','std')).reset_index().to_csv(out/'latency_summary.csv',index=False)
    env={'python':platform.python_version(),'torch':str(torch.__version__),'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,'cpu':platform.processor(),'cpu_model':next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),None) if Path('/proc/cpuinfo').exists() else None,'batch':1,'precision':'fp32','cpu_threads':1,'latency_calls':a.calls,'note':'Latency is model forward only; no preprocessing, window collection or ensemble included.'};(out/'environment.json').write_text(json.dumps(env,indent=2))
    plot_results(out,summary,classes,confusions,lat)
    import shutil
    for n in ('locked_models.json','v1_splits.json','v1_norm_stats.json','v1_final_summary.csv','v1_test_per_seed.csv'):shutil.copy2(ROOT/n,out/n)
    (out/'README.txt').write_text('Final locked comparison: V5 CNN (latency-oriented), V6 CNN (accuracy-oriented), V2 LSTM. V1 historical reference is copied separately, not re-benchmarked. All optimized models use seeds 0,1,2 and the same fixed 17/4/9 subject split. F1/accuracy are fractions; std is sample SD across seeds. Bootstrap resamples 9 test subjects, keeping all windows and all seeds together; descriptive uncertainty, not a prespecified non-inferiority test. V1 test was previously accessed. V5/V6 searched extensively on the same validation subjects. No further tuning after official test. GPU latency omitted if no CUDA. Training curves are recorded V5/V6 histories; V2 LSTM is a fitted correction head, not an epoch-wise deep training run. MACs approximate linear/conv/recurrent matmul only. Different architectures may have additional overhead.\n')
    (out/'complete.json').write_text(json.dumps({'complete':True,'n_models':len(models),'n_test_windows':len(xt),'n_test_subjects':len(set(gt))},indent=2))
    dest=out.parent/'HAR_FINAL_results.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file():z.write(f,f.relative_to(out.parent))
    print(summary.to_string(index=False),flush=True); print('Saved:',dest,flush=True)

if __name__=='__main__':main()
