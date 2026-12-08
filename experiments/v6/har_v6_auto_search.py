#!/usr/bin/env python3
"""HAR V6: matched-budget architecture search, grouped CV, validation-only export.
No official test signals or labels are read. Run with --smoke for synthetic checks.
"""
import argparse, os, json, hashlib, random, time, zipfile, urllib.request, shutil, platform
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

CHANNELS=[f'{s}_{a}' for s in ('body_acc','body_gyro','total_acc') for a in 'xyz']
CLASSES=['WALKING','WALKING_UPSTAIRS','WALKING_DOWNSTAIRS','SITTING','STANDING','LAYING']

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',default='/content/HAR_project_V2')
    p.add_argument('--screen-epochs',type=int,default=45)
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--top',type=int,default=2,help='Top non-control recipes per family for CV')
    p.add_argument('--folds',type=int,default=3)
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--no-amp',action='store_true')
    p.add_argument('--smoke',action='store_true')
    return p.parse_args()

def atomic_json(path,obj):
    path=Path(path); tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2)); tmp.replace(path)

def atomic_csv(path,rows):
    path=Path(path); tmp=path.with_suffix('.tmp'); pd.DataFrame(rows).to_csv(tmp,index=False); tmp.replace(path)

def atomic_weights(path,m):
    path=Path(path); tmp=path.with_suffix('.tmp'); torch.save({k:v.detach().cpu() for k,v in m.state_dict().items()},tmp); tmp.replace(path)

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def load_data(project,smoke):
    if smoke:
        rng=np.random.default_rng(6); g=np.repeat(np.arange(12),24); y=np.tile(np.arange(24)%6,12)
        x=rng.normal(size=(len(y),9,128)).astype(np.float32); x[:,0,:]+=y[:,None]*.25
        return x,y,g,np.flatnonzero(g<9),np.flatnonzero(g>=9)
    data=project/'data'; data.mkdir(parents=True,exist_ok=True)
    def locate(): return next((p.parent for p in data.rglob('subject_train.txt') if (p.parent/'Inertial Signals').is_dir()),None)
    root=locate()
    if root is None:
        z=data/'uci_har.zip'
        if not z.exists(): urllib.request.urlretrieve('https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip',z)
        with zipfile.ZipFile(z) as f: f.extractall(data)
        for p in data.rglob('UCI HAR Dataset.zip'):
            with zipfile.ZipFile(p) as f: f.extractall(p.parent)
        root=locate()
    if root is None: raise FileNotFoundError('Cannot locate official UCI HAR training files')
    x=np.stack([np.loadtxt(root/'Inertial Signals'/f'{c}_train.txt',dtype=np.float32) for c in CHANNELS],axis=1)
    y=np.loadtxt(root/'y_train.txt',dtype=np.int64)-1; g=np.loadtxt(root/'subject_train.txt',dtype=np.int64)
    split=json.loads((project/'baseline_v1/results/splits.json').read_text())
    tr=np.flatnonzero(np.isin(g,split['train'])); va=np.flatnonzero(np.isin(g,split['val']))
    assert x.shape==(7352,9,128) and len(tr)==5952 and len(va)==1400 and len(np.unique(g))==21
    assert not set(g[tr])&set(g[va]) and len(tr)+len(va)==len(g)
    return x,y,g,tr,va

def norm(x,idx):
    mu=x[idx].mean((0,2),dtype=np.float64).astype(np.float32)
    sd=np.maximum(x[idx].std((0,2),dtype=np.float64),1e-8).astype(np.float32)
    return mu,sd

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

def macs_for(family,w,cfg):
    # Approximate linear/conv/recurrent matrix multiply MACs, excluding pooling, BN and elementwise ops.
    if family=='cnn':
        per_block=w*(3*(w//2)+7*(w-w//2)) if cfg['multi'] else cfg['kernel']*w*w
        base=128*(9*w*cfg['kernel']+cfg['layers']*per_block)
    else: base=128*4*w*(9+w+(cfg['layers']-1)*2*w)
    return base+(15*24 if cfg['gravity'] else 0)+6*(w*(2 if cfg['pool']=='mean_std' else 1)+(24 if cfg['gravity'] else 0))

def width_for(family,cfg):
    with torch.random.fork_rng(devices=[]):
        lo,hi=4,512
        while hi-lo>1:
            mid=(lo+hi)//2
            if nparams(HARModel(family,mid,cfg))<100000: lo=mid
            else: hi=mid
        w=min((lo,hi),key=lambda t:abs(nparams(HARModel(family,t,cfg))-100000))
        assert abs(nparams(HARModel(family,w,cfg))-100000)<=2500
    return w

def recipes(family):
    # CNN control exactly follows V5 architecture and training recipe; LSTM control is a scratch 2-layer model,
    # not the V2 fitted correction head. Same number of recipes per family.
    base=dict(layers=3 if family=='cnn' else 2,kernel=3,pool='mean_std' if family=='cnn' else 'mean',multi=False,gravity=False,residual=True,dropout=.1 if family=='cnn' else 0.,lr=.002,wd=.0001,noise=.015,gain=.04,posture_weight=1.)
    modifications={
        'control':{},
        'multiscale' if family=='cnn' else 'mean_std':{'multi':True} if family=='cnn' else {'pool':'mean_std'},
        'gravity':{'gravity':True},
        'no_residual' if family=='cnn' else 'one_layer':{'residual':False} if family=='cnn' else {'layers':1},
        'posture_weight':{'posture_weight':1.3},
        'no_augmentation':{'noise':0.,'gain':0.},
        'combined':{'multi':family=='cnn','gravity':True,'pool':'mean_std'},
        'combined_weighted':{'multi':family=='cnn','gravity':True,'pool':'mean_std','posture_weight':1.3},
        'combined_deeper':{'multi':family=='cnn','gravity':True,'pool':'mean_std','layers':4 if family=='cnn' else 3},
        'combined_regularized':{'multi':family=='cnn','gravity':True,'pool':'mean_std','dropout':.2,'wd':.0005,'lr':.001},
    }
    return {n:{**base,**v} for n,v in modifications.items()}

class Runner:
    def __init__(self,args):
        self.a=args; self.project=Path(args.project); self.out=self.project/('outputs_v6_smoke' if args.smoke else 'outputs_v6'); self.out.mkdir(parents=True,exist_ok=True)
        self.runs=self.out/'runs'; self.runs.mkdir(exist_ok=True); self.models=self.out/'models'; self.models.mkdir(exist_ok=True)
        self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); self.amp=self.device.type=='cuda' and not args.no_amp
        self.x,self.y,self.g,self.tr,self.va=load_data(self.project,args.smoke)
        self.datahash=hashlib.sha256(self.x.tobytes()+self.y.tobytes()+self.g.tobytes()).hexdigest()
        self.codehash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        print('Device:',self.device,'AMP:',self.amp,'Training windows:',len(self.tr),'Validation windows:',len(self.va),flush=True)
        if args.smoke: print('SYNTHETIC ONLY: no actual HAR scores',flush=True)
        else:
            mu,sd=norm(self.x,self.tr); saved=json.loads((self.project/'baseline_v1/results/norm_stats.json').read_text())
            assert np.allclose(mu,saved['mean'],atol=1e-6) and np.allclose(sd,saved['std'],atol=1e-6)
    def prepare(self,idx,mu,sd):
        return torch.from_numpy(((self.x[idx]-mu[None,:,None])/sd[None,:,None]).astype(np.float32)).to(self.device),torch.from_numpy(self.y[idx]).long().to(self.device)
    @torch.inference_mode()
    def evaluate(self,m,data):
        m.eval(); x,y=data
        p=torch.cat([m(b).float().argmax(1).cpu() for b in x.split(self.a.batch)]).numpy(); y=y.cpu().numpy()
        pc=f1_score(y,p,labels=np.arange(6),average=None,zero_division=0)
        return dict(f1=float(pc.mean()),accuracy=float(accuracy_score(y,p)),sitting_f1=float(pc[3]),standing_f1=float(pc[4]),per_class_f1=pc.tolist(),confusion=confusion_matrix(y,p,labels=np.arange(6)).tolist())
    def fit(self,family,name,cfg,seed,train,val,stage,epochs,outer=None):
        assert not set(self.g[train])&set(self.g[val])
        if outer is not None: assert not set(self.g[outer])&(set(self.g[train])|set(self.g[val]))
        ident=dict(family=family,name=name,cfg=cfg,seed=seed,stage=stage,epochs=epochs,batch=self.a.batch,train=train.tolist(),val=val.tolist(),outer=None if outer is None else outer.tolist(),data=self.datahash,code=self.codehash,device=str(self.device),amp=self.amp,torch=torch.__version__)
        key=hashlib.sha256(json.dumps(ident,sort_keys=True).encode()).hexdigest()[:18]; jp=self.runs/(key+'.json'); wp=self.runs/(key+'.pt')
        mu,sd=norm(self.x,train); seed_all(seed); w=width_for(family,cfg); m=HARModel(family,w,cfg,mu,sd).to(self.device)
        if jp.exists() and wp.exists():
            r=json.loads(jp.read_text()); print('Cached',stage,family,name,seed,round(r['f1'],4),flush=True); return r
        td=self.prepare(train,mu,sd); vd=self.prepare(val,mu,sd)
        opt=torch.optim.AdamW(m.parameters(),lr=cfg['lr'],weight_decay=cfg['wd']); sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=8)
        weights=torch.ones(6,device=self.device); weights[3:5]=cfg['posture_weight']; loss_fn=nn.CrossEntropyLoss(weight=weights,label_smoothing=.05)
        scaler=torch.amp.GradScaler('cuda',enabled=self.amp); gen=torch.Generator().manual_seed(seed)
        best=-1.; stale=0; history=[]; t0=time.time(); best_epoch=0
        for ep in range(1,epochs+1):
            m.train(); total=0.
            for idx in torch.randperm(len(train),generator=gen).split(self.a.batch):
                idx=idx.to(self.device); xb=td[0][idx]; yb=td[1][idx]
                if cfg['gain']: xb=xb*(1+cfg['gain']*torch.randn(len(idx),9,1,device=self.device))
                if cfg['noise']: xb=xb+cfg['noise']*torch.randn_like(xb)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=self.device.type,dtype=torch.float16,enabled=self.amp): logits=m(xb)
                loss=loss_fn(logits.float(),yb)
                if not torch.isfinite(loss): raise RuntimeError('Non-finite loss')
                scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(m.parameters(),1.); scaler.step(opt); scaler.update(); total+=loss.item()*len(idx)
            ev=self.evaluate(m,vd); sched.step(ev['f1']); history.append(dict(epoch=ep,loss=total/len(train),f1=ev['f1'],lr=opt.param_groups[0]['lr']))
            if ev['f1']>best+1e-9:
                best=ev['f1']; best_epoch=ep; stale=0; atomic_weights(wp,m)
            else: stale+=1
            if ep==1 or ep%10==0 or stale>= (10 if stage=='screen' else 18): print(f'{stage} {family} {name} seed={seed} epoch={ep} F1={ev["f1"]:.4f} best={best:.4f}',flush=True)
            if stale>=(10 if stage=='screen' else 18): break
        m.load_state_dict(torch.load(wp,map_location='cpu',weights_only=True),strict=True)
        ev=self.evaluate(m,vd); assert abs(ev['f1']-best)<1e-6
        outer_ev=self.evaluate(m,self.prepare(outer,mu,sd)) if outer is not None else None
        r=dict(family=family,recipe=name,stage=stage,seed=seed,width=w,n_params=nparams(m),macs=macs_for(family,w,cfg),best_epoch=best_epoch,epochs_run=ep,seconds=time.time()-t0,checkpoint=wp.name,config=cfg,train_subjects=np.unique(self.g[train]).tolist(),val_subjects=np.unique(self.g[val]).tolist(),outer_subjects=[] if outer is None else np.unique(self.g[outer]).tolist(),outer_metrics=outer_ev,outer_f1=None if outer_ev is None else outer_ev['f1'],history=history,**ev)
        atomic_json(jp,r); return r
    def table(self,rows,filename):
        keys=['family','recipe','stage','seed','width','n_params','macs','best_epoch','epochs_run','seconds','f1','accuracy','sitting_f1','standing_f1','outer_f1','checkpoint','train_subjects','val_subjects','outer_subjects']
        atomic_csv(self.out/filename,[{k:r.get(k) for k in keys} for r in rows])
    def benchmark(self,selected):
        results=[]; torch.set_num_threads(1)
        for device in [torch.device('cpu')]+([self.device] if self.device.type=='cuda' else []):
            models={}
            for e in selected:
                m=HARModel(e['family'],e['width'],e['config']); m.load_state_dict(torch.load(self.models/e['files'][0]['file'],map_location='cpu',weights_only=True)); models[e['family']]=m.to(device).eval()
            x=torch.randn(1,9,128,device=device); ts={k:[] for k in models}; rng=np.random.default_rng(42)
            def sync():
                if device.type=='cuda': torch.cuda.synchronize()
            with torch.inference_mode():
                for m in models.values():
                    for _ in range(30): m(x)
                sync()
                for _ in range(2 if self.a.smoke else 30):
                    for k in rng.permutation(list(models)):
                        for _ in range(10):
                            sync(); start=time.perf_counter_ns(); models[k](x); sync(); ts[k].append((time.perf_counter_ns()-start)/1e6)
            for k,t in ts.items(): results.append(dict(family=k,device=str(device),median_ms=float(np.median(t)),p95_ms=float(np.percentile(t,95)),calls=len(t),n_params=nparams(models[k]),batch=1,threads=1 if device.type=='cpu' else None))
        atomic_csv(self.out/'latency.csv',results)
    def run(self):
        a=self.a; configs={f:recipes(f) for f in ('cnn','lstm')}
        if a.smoke: configs={f:{k:v[k] for k in ('control','combined')} for f,v in configs.items()}
        atomic_json(self.out/'recipes.json',configs)
        screen=[]; cv=[]; final=[]; candidates={}; selected=[]
        for f,cs in configs.items():
            for n,c in cs.items():
                screen.append(self.fit(f,n,c,0,self.tr,self.va,'screen',1 if a.smoke else a.screen_epochs)); self.table(screen,'screen.csv')
            ranked=sorted((r for r in screen if r['family']==f and r['recipe']!='control'),key=lambda r:-r['f1'])
            candidates[f]=['control']+[r['recipe'] for r in ranked[:a.top]]
        atomic_json(self.out/'cv_candidates.json',candidates)
        # Supplemental CV uses ONLY the original training subjects (17), not the four fixed validation subjects.
        # Candidate screening is adaptive, so CV remains exploratory, not an unbiased final estimate.
        folds=[(self.tr[t],self.tr[v]) for t,v in GroupKFold(n_splits=2 if a.smoke else a.folds).split(self.x[self.tr],self.y[self.tr],self.g[self.tr])]
        for i,(outer_train,outer_val) in enumerate(folds):
            groups=np.unique(self.g[outer_train]); rng=np.random.default_rng(2026+i)
            inner_groups=rng.choice(groups,size=max(2,round(len(groups)*.2)),replace=False)
            inner_val=outer_train[np.isin(self.g[outer_train],inner_groups)]; inner_train=outer_train[~np.isin(self.g[outer_train],inner_groups)]
            for f,names in candidates.items():
                for n in names:
                    cv.append(self.fit(f,n,configs[f][n],i,inner_train,inner_val,f'cv_fold{i}',1 if a.smoke else a.epochs,outer_val)); self.table(cv,'cv_per_fold.csv')
        cvdf=pd.DataFrame(cv); summ=cvdf.groupby(['family','recipe'],as_index=False).agg(cv_f1_mean=('outer_f1','mean'),cv_f1_std=('outer_f1','std'),n_folds=('outer_f1','count'),n_params=('n_params','first'),macs=('macs','first')).sort_values(['family','cv_f1_mean'],ascending=[True,False]); summ.to_csv(self.out/'cv_summary.csv',index=False)
        print('CV selection (exploratory):\n',summ.to_string(index=False),flush=True)
        for f in configs:
            n=str(summ[summ.family==f].iloc[0].recipe); c=configs[f][n]; rows=[]
            for s in ([0] if a.smoke else [0,1,2]):
                r=self.fit(f,n,c,s,self.tr,self.va,'final_original_split',1 if a.smoke else a.epochs); rows.append(r); final.append(r); self.table(final,'final_per_seed.csv')
            files=[]
            for r in rows:
                dest=f'{f}_seed{r["seed"]}.pt'; shutil.copy2(self.runs/r['checkpoint'],self.models/dest); files.append(dict(seed=r['seed'],file=dest,val_f1=r['f1'],best_epoch=r['best_epoch']))
            selected.append(dict(family=f,recipe=n,config=c,width=rows[0]['width'],n_params=rows[0]['n_params'],macs=rows[0]['macs'],cv_f1_mean=float(summ[summ.family==f].iloc[0].cv_f1_mean),val_f1_mean=float(np.mean([r['f1'] for r in rows])),val_f1_std=float(np.std([r['f1'] for r in rows],ddof=1)) if len(rows)>1 else None,files=files))
        assert abs(selected[0]['n_params']-selected[1]['n_params'])/max(e['n_params'] for e in selected)<=.05
        mu,sd=norm(self.x,self.tr)
        atomic_json(self.models/'manifest.json',dict(stage='synthetic_smoke' if a.smoke else 'validation_only',channels=CHANNELS,classes=CLASSES,normalization=dict(mean=mu.tolist(),std=sd.tolist()),models=selected))
        atomic_json(self.out/'selection.json',selected)
        atomic_csv(self.out/'validation_summary.csv',[{k:v for k,v in e.items() if k not in ('files','config')} for e in selected])
        self.benchmark(selected)
        atomic_json(self.out/'environment.json',dict(torch=torch.__version__,python=platform.python_version(),device=str(self.device),gpu=torch.cuda.get_device_name(0) if self.device.type=='cuda' else None,amp=self.amp,smoke=a.smoke,code_sha256=self.codehash))
        archive=self.project/('HAR_V6_smoke_results.zip' if a.smoke else 'HAR_V6_results.zip')
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for p in self.out.rglob('*'):
                if p.is_file() and p.suffix!='.tmp' and not (p.parent==self.runs and p.suffix=='.pt'): z.write(p,p.relative_to(self.project))
            z.write(Path(__file__),Path(__file__).name)
        print('Selected V6 candidates (not a final test result):',json.dumps(selected,indent=2),flush=True)
        print('Saved',archive,flush=True)

if __name__=='__main__':
    args=parse(); os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8'); torch.set_num_threads(min(4,os.cpu_count() or 1)); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True; torch.use_deterministic_algorithms(True,warn_only=True)
    Runner(args).run()
