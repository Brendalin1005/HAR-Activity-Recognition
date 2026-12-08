import sys, pathlib, json, random, copy
import numpy as np, pandas as pd, torch
from torch import nn
from sklearn.metrics import f1_score, confusion_matrix, accuracy_score
from torch.utils.data import DataLoader, TensorDataset
root=pathlib.Path('/content/phone_data')
new=root/'HAR_real_data_20261203'; old=root/'HAR_real_data_v2'
sys.path.insert(0,str(new/'code'))
import har_core as h
from evaluate_real_data import load_windows
from har_feature_ablation import build_model, SPECS, set_seed
out=pathlib.Path('/content/HAR_V18_V20_results'); out.mkdir(exist_ok=True)
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
assert DEVICE=='cuda' or '--smoke' in sys.argv, 'Select T4 GPU'
TRAIN_OLD=['145053','153410','154138']
TRAIN_NEW=['165130','165706','170310','171621','174323','174841']
SPLITS={'train':[(old,'20261130-'+i) for i in TRAIN_OLD]+[(new,'20261203-'+i) for i in TRAIN_NEW], 'val':[(new,'20261203-172703')], 'test':[(new,'20261203-'+i) for i in ['173318','173818']], 'stress':[(new,'20261203-170938')], 'historical':[(old,'20261202-145558')]}
def prepare(base, ident, filter_train=False):
    d=base/'data'/(ident+'_rec')
    rec,_=h.load_recording(h.collect_files([str(d/f) for f in ['acc.csv','gyro.csv','labels.csv']]),'generic','android')
    x,c=h.preprocess_recording(rec); labels=pd.read_csv(d/'labels.csv')
    y=h.labels_at(h.parse_labels(labels),c); keep=y>=0
    if filter_train:
        half=h.WIN/h.FS/2
        keep &= np.any((c[:,None]-half>=labels.start_s.to_numpy())&(c[:,None]+half<=labels.end_s.to_numpy()),axis=1)
        for key in ['acc','gyro']:
            t=np.unique(rec['t_'+key]); gaps=np.flatnonzero(np.diff(t)>.25)
            for i in gaps: keep &= ~((c+half>=t[i]-1)&(c-half<=t[i+1]+1))
    return x[keep].astype('float32'),y[keep].astype('int64')

# Same 9-channel representation and train/validation/test split as V17.
CONFIGS=['full','rotation','invariant','no_gyro','no_body_acc','no_total_acc']
DROP={'no_body_acc':slice(0,3),'no_gyro':slice(3,6),'no_total_acc':slice(6,9)}
SMOKE='--smoke' in sys.argv

def invariant(x):
    # Gravity-relative projections: magnitudes, signed vertical, horizontal magnitude.
    # Use one shared estimated gravity vector per window. No absolute phone-axis direction.
    body,gyro,total=x[:,0:3],x[:,3:6],x[:,6:9]
    g=(total-body).mean(-1,keepdims=True)
    u=g/np.maximum(np.linalg.norm(g,axis=1,keepdims=True),1e-6)
    parts=[]
    for a in (body,gyro,total):
        mag=np.linalg.norm(a,axis=1,keepdims=True)
        vert=(a*u).sum(1,keepdims=True)
        horiz=np.linalg.norm(a-vert*u,axis=1,keepdims=True)
        parts.extend([mag,vert,horiz])
    return np.concatenate(parts,axis=1).astype('float32')

def rotate(x):
    # One proper rotation per window, shared across ALL vector groups and time steps.
    # Half of windows are unchanged; other windows rotate up to 90 degrees.
    b=x.shape[0]; a=torch.randn(b,3,device=x.device)
    a=a/a.norm(dim=1,keepdim=True).clamp_min(1e-8)
    theta=torch.rand(b,device=x.device)*torch.pi/2*(torch.rand(b,device=x.device)<.5)
    ax,ay,az=a.unbind(1); z=torch.zeros_like(ax)
    K=torch.stack([z,-az,ay,az,z,-ax,-ay,ax,z],1).reshape(b,3,3)
    R=torch.eye(3,device=x.device)[None]+theta.sin()[:,None,None]*K+(1-theta.cos())[:,None,None]*(K@K)
    return torch.einsum('bij,bgjt->bgit',R,x.reshape(b,3,3,-1)).reshape_as(x)

def run():
    data={}; audit=[]
    for split,sessions in SPLITS.items():
        data[split]={}
        for base,ident in sessions:
            x,y=prepare(base,ident,split=='train'); data[split][ident]=(x,y)
            audit.append(dict(split=split,session=ident,n=len(y),**{h.ACTIVITY_NAMES[k]:int((y==k).sum()) for k in range(6)}))
    pd.DataFrame(audit).to_csv(out/'split_counts.csv',index=False)
    assert set(data['train']).isdisjoint(set().union(*(set(data[s]) for s in data if s!='train')))
    def combine(s): return tuple(np.concatenate([a[i] for a in data[s].values()]) for i in [0,1])
    X,Y=combine('train'); V,VY=combine('val'); assert len(np.unique(Y))==6
    rows=[]; preds=[]; weights=torch.tensor(len(Y)/(6*np.bincount(Y,minlength=6)),dtype=torch.float32,device=DEVICE)
    for config in CONFIGS:
        transform=invariant if config=='invariant' else lambda x:x
        train_x=transform(X); mean=torch.tensor(train_x.mean((0,2),keepdims=True),device=DEVICE); std=torch.tensor(train_x.std((0,2),keepdims=True).clip(1e-5),device=DEVICE)
        def norm(t):
            t=(t-mean)/std
            if config in DROP: t[:,DROP[config]]=0
            return t
        def tx(x): return norm(torch.tensor(transform(x),device=DEVICE))
        xv=tx(V)
        train=TensorDataset(torch.tensor(train_x,device=DEVICE),torch.tensor(Y,device=DEVICE))
        for family in ['cnn','lstm']:
            spec=copy.deepcopy(SPECS[family]); spec['budget']=10000
            for seed in range(1 if SMOKE else 3):
                set_seed(seed); model,width,nparams=build_model(spec,seed=seed); model=model.to(DEVICE)
                opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
                loader=DataLoader(train,batch_size=64,shuffle=True,num_workers=0)
                best=-1; stale=0; best_epoch=0
                for epoch in range(1 if SMOKE else 80):
                    model.train()
                    for x,y in loader:
                        if config=='rotation': x=rotate(x)
                        x=norm(x); opt.zero_grad(); loss=nn.functional.cross_entropy(model(x),y,weight=weights); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
                        if SMOKE: break
                    model.eval()
                    with torch.no_grad(): p=model(xv).argmax(1).cpu().numpy()
                    score=f1_score(VY,p,labels=list(range(6)),average='macro',zero_division=0)
                    if score>best: best=score; best_epoch=epoch+1; stale=0; state=copy.deepcopy(model.state_dict())
                    else: stale+=1
                    if stale>=15: break
                model.load_state_dict(state); model.eval()
                torch.save(dict(model={k:v.cpu() for k,v in state.items()},norm_mean=mean.cpu(),norm_std=std.cpu(),spec=spec,width=width,config=config),out/f'{config}_{family}_seed{seed}.pt')
                for split in ['val','test','stress','historical']:
                    pairs=dict(data[split]); pairs['ALL']=combine(split)
                    for ident,(x,y) in pairs.items():
                        with torch.no_grad(): p=model(tx(x)).argmax(1).cpu().numpy()
                        labels=np.unique(y)
                        rows.append(dict(config=config,family=family,seed=seed,params=nparams,epoch=best_epoch,split=split,session=ident,n=len(y),accuracy=accuracy_score(y,p),macro_f1=f1_score(y,p,labels=labels,average='macro',zero_division=0),**{f'recall_{h.ACTIVITY_NAMES[k]}':float((p[y==k]==k).mean()) if k in labels else np.nan for k in range(6)}))
                        if ident!='ALL': preds.extend(dict(config=config,family=family,seed=seed,split=split,session=ident,window=i,true=int(a),pred=int(b)) for i,(a,b) in enumerate(zip(y,p)))
                pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False); pd.DataFrame(preds).to_csv(out/'predictions.csv',index=False)
                print(config,family,seed,best_epoch,best,flush=True)
    df=pd.DataFrame(rows); summary=df[df.session=='ALL'].groupby(['config','family','split'])[['accuracy','macro_f1']].agg(['mean','std']); summary.to_csv(out/'summary.csv'); print(summary)
    # Paired seed deltas on identical recordings, relative to full baseline.
    a=df[df.session=='ALL'].copy(); b=a[a.config=='full'][['family','seed','split','macro_f1']].rename(columns={'macro_f1':'full_f1'})
    a=a.merge(b,on=['family','seed','split']); a['delta_f1_pp']=100*(a.macro_f1-a.full_f1); a.to_csv(out/'paired_deltas.csv',index=False)
if __name__=='__main__': run()
