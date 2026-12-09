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
out=pathlib.Path('/content/HAR_V17_results'); out.mkdir(exist_ok=True)
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
assert DEVICE=='cuda', 'Select T4 GPU'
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
def run():
    data={}; audit=[]
    for split, sessions in SPLITS.items():
        data[split]={}
        for base,ident in sessions:
            x,y=prepare(base,ident,split=='train'); data[split][ident]=(x,y)
            audit.append(dict(split=split,session=ident,n=len(y),**{h.ACTIVITY_NAMES[k]:int((y==k).sum()) for k in range(6)}))
    pd.DataFrame(audit).to_csv(out/'split_counts.csv',index=False); print(pd.DataFrame(audit).to_string(index=False))
    def combine(s): return tuple(np.concatenate([a[i] for a in data[s].values()]) for i in [0,1])
    X,Y=combine('train'); assert len(np.unique(Y))==6
    mean=X.mean((0,2),keepdims=True); std=X.std((0,2),keepdims=True).clip(1e-5)
    def tx(x): return torch.tensor((x-mean)/std,device=DEVICE)
    V,VY=combine('val'); xv=tx(V)
    train=TensorDataset(tx(X),torch.tensor(Y,device=DEVICE))
    weights=torch.tensor(len(Y)/(6*np.bincount(Y,minlength=6)),dtype=torch.float32,device=DEVICE)
    rows=[]; preds=[]
    for family in ['cnn','lstm']:
        spec=copy.deepcopy(SPECS[family]); spec['budget']=10000
        for seed in range(3):
            set_seed(seed); model,width,nparams=build_model(spec,seed=seed); model=model.to(DEVICE)
            opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
            loader=DataLoader(train,batch_size=64,shuffle=True,num_workers=0)
            best=-1; stale=0; best_epoch=0
            for epoch in range(80):
                model.train()
                for x,y in loader:
                    opt.zero_grad(); loss=nn.functional.cross_entropy(model(x),y,weight=weights); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
                model.eval()
                with torch.no_grad(): p=model(xv).argmax(1).cpu().numpy()
                score=f1_score(VY,p,labels=list(range(6)),average='macro',zero_division=0)
                if score>best:
                    best=score; best_epoch=epoch+1; stale=0; state=copy.deepcopy(model.state_dict())
                else: stale+=1
                if stale>=15: break
            model.load_state_dict(state); model.eval()
            torch.save(dict(model={k:v.cpu() for k,v in state.items()},norm_mean=torch.tensor(mean),norm_std=torch.tensor(std),spec=spec,width=width),out/f'{family}_seed{seed}.pt')
            for split in ['val','test','stress','historical']:
                pairs=dict(data[split]); pairs['ALL']=combine(split)
                for ident,(x,y) in pairs.items():
                    with torch.no_grad(): p=model(tx(x)).argmax(1).cpu().numpy()
                    labels=np.unique(y); cm=confusion_matrix(y,p,labels=list(range(6)))
                    rows.append(dict(family=family,seed=seed,params=nparams,epoch=best_epoch,split=split,session=ident,n=len(y),accuracy=accuracy_score(y,p),macro_f1=f1_score(y,p,labels=labels,average='macro',zero_division=0),**{f'recall_{h.ACTIVITY_NAMES[k]}':float((p[y==k]==k).mean()) if k in labels else np.nan for k in range(6)}))
                    if ident!='ALL': preds.extend(dict(family=family,seed=seed,split=split,session=ident,window=i,true=int(a),pred=int(b)) for i,(a,b) in enumerate(zip(y,p)))
            pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False); pd.DataFrame(preds).to_csv(out/'predictions.csv',index=False)
            print(family,seed,best_epoch,best,flush=True)
    df=pd.DataFrame(rows); summary=df[df.session=='ALL'].groupby(['family','split'])[['accuracy','macro_f1']].agg(['mean','std']); summary.to_csv(out/'summary.csv'); print(summary)
if __name__=='__main__': run()
