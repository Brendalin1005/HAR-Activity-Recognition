"""Dec 3 only, session-heldout CNN/LSTM comparison, 3 seeds; train-only normalization."""
import argparse, copy, pathlib, sys, time
import numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score, accuracy_score
from scipy.spatial.transform import Rotation
from har_feature_ablation import DilatedResCNN, RNNClassifier, solve_width, count_params, set_seed
p=argparse.ArgumentParser()
p.add_argument('--data',required=True,type=pathlib.Path,help='directory containing code/ and data/')
p.add_argument('--out',type=pathlib.Path,default=pathlib.Path('clean_results'))
p.add_argument('--threads',type=int,default=2)
p.add_argument('--family',choices=['cnn','lstm'],default='cnn')
args=p.parse_args()
sys.path.insert(0,str(args.data/'code'))
import har_core as h
torch.set_num_threads(args.threads)
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
out=args.out;out.mkdir(parents=True,exist_ok=True)
splits={'train':['165130','165706','170310','171621','174323','174841'],'val':['172703'],'test':['173318','173818']}
def prepare(ident,filter_train=False):
    d=args.data/'data'/('20261203-'+ident+'_rec')
    rec,_=h.load_recording(h.collect_files([str(d/f) for f in ['acc.csv','gyro.csv','labels.csv']]),'generic','android')
    x,c=h.preprocess_recording(rec); labels=pd.read_csv(d/'labels.csv')
    y=h.labels_at(h.parse_labels(labels),c); keep=y>=0
    if filter_train:
        half=h.WIN/h.FS/2
        keep &= np.any((c[:,None]-half>=labels.start_s.to_numpy())&(c[:,None]+half<=labels.end_s.to_numpy()),axis=1)
        for key in ['acc','gyro']:
            t=np.unique(rec['t_'+key])
            for i in np.flatnonzero(np.diff(t)>.25):
                keep &= ~((c+half>=t[i]-1)&(c-half<=t[i+1]+1))
    return x[keep].astype('float32'),y[keep].astype('int64')
def rotate(x):
    b=x.shape[0];a=torch.randn(b,3,device=x.device);a=a/a.norm(dim=1,keepdim=True).clamp_min(1e-8)
    theta=torch.rand(b,device=x.device)*torch.pi/2*(torch.rand(b,device=x.device)<.5)
    ax,ay,az=a.unbind(1);z=torch.zeros_like(ax)
    K=torch.stack([z,-az,ay,az,z,-ax,-ay,ax,z],1).reshape(b,3,3)
    R=torch.eye(3,device=x.device)[None]+theta.sin()[:,None,None]*K+(1-theta.cos())[:,None,None]*(K@K)
    return torch.einsum('bij,bgjt->bgit',R,x.reshape(b,3,3,-1)).reshape_as(x)
def features(x,cfg):
    if cfg!='hybrid':return x
    body,gyro,total=x[:,0:3],x[:,3:6],x[:,6:9]
    g=(total-body).mean(-1,keepdim=True);u=g/g.norm(dim=1,keepdim=True).clamp_min(1e-6)
    parts=[x]
    for a in (body,gyro,total):
        v=(a*u).sum(1,keepdim=True)
        parts.extend([a.norm(dim=1,keepdim=True),v,(a-v*u).norm(dim=1,keepdim=True)])
    return torch.cat(parts,dim=1)
data={};audit=[]
for s,ids in splits.items():
    data[s]={}
    for ident in ids:
        x,y=prepare(ident,s=='train');data[s][ident]=(torch.tensor(x,device=device),y)
        audit.append(dict(split=s,session=ident,n=len(y),**{h.ACTIVITY_NAMES[k]:int((y==k).sum()) for k in range(6)}))
pd.DataFrame(audit).to_csv(out/'split_counts.csv',index=False)
def combine(s):
    return torch.cat([v[0] for v in data[s].values()]),np.concatenate([v[1] for v in data[s].values()])
X,Y=combine('train');V,VY=combine('val');T,TY=combine('test')
print('split sizes',len(Y),len(VY),len(TY),'device',device,flush=True)
weights=torch.tensor(len(Y)/(6*np.bincount(Y,minlength=6)),dtype=torch.float32,device=device)
train=TensorDataset(X,torch.tensor(Y,device=device))
rows=[];preds=[];rotrows=[]
for cfg in ['full','rotation','hybrid']:
    fx=features(X,cfg);mean=fx.mean((0,2),keepdim=True);std=fx.std((0,2),unbiased=False,keepdim=True).clamp_min(1e-5)
    def tx(x):return (features(x,cfg)-mean)/std
    build=lambda w: DilatedResCNN(w,3,7,'exp',.1,in_ch=fx.shape[1]) if args.family=='cnn' else RNNClassifier(w,'lstm',2,False,'mean',0.,in_ch=fx.shape[1])
    width,params=solve_width(build,10000)
    xv=tx(V)
    for seed in range(3):
        start=time.time();set_seed(seed)
        model=build(width).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
        loader=DataLoader(train,batch_size=64,shuffle=True,num_workers=0)
        best=-1;stale=0
        for epoch in range(80):
            model.train()
            for x,y in loader:
                if cfg!='full':x=rotate(x)
                opt.zero_grad();loss=nn.functional.cross_entropy(model(tx(x)),y,weight=weights);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            model.eval()
            with torch.no_grad():pr=model(xv).argmax(1).cpu().numpy()
            score=f1_score(VY,pr,labels=list(range(6)),average='macro',zero_division=0)
            if score>best:best=score;state=copy.deepcopy(model.state_dict());best_epoch=epoch+1;stale=0
            else:stale+=1
            if stale>=15:break
        model.load_state_dict(state);model.eval()
        torch.save(dict(model={k:v.cpu() for k,v in state.items()},norm_mean=mean.cpu(),norm_std=std.cpu(),config=cfg,family=args.family,width=width,in_ch=int(fx.shape[1]),params=params),out/f'{cfg}_{args.family}_seed{seed}.pt')
        for s in ['val','test']:
            pairs=dict(data[s]);pairs['ALL']=combine(s)
            for ident,(x,y) in pairs.items():
                with torch.no_grad():pr=model(tx(x)).argmax(1).cpu().numpy()
                rows.append(dict(config=cfg,seed=seed,params=params,epoch=best_epoch,split=s,session=ident,n=len(y),accuracy=accuracy_score(y,pr),macro_f1=f1_score(y,pr,average='macro'),**{f'recall_{h.ACTIVITY_NAMES[k]}':float((pr[y==k]==k).mean()) for k in range(6)}))
                if ident!='ALL':
                    preds.extend(dict(config=cfg,seed=seed,split=s,session=ident,window=i,true=int(a),pred=int(b)) for i,(a,b) in enumerate(zip(y,pr)))
        for deg in [0,10,30,60,90]:
            for axis in range(3) if deg else [0]:
                for sign in [-1,1] if deg else [1]:
                    r=torch.tensor(Rotation.from_rotvec(np.eye(3)[axis]*np.deg2rad(deg*sign)).as_matrix(),dtype=T.dtype,device=device)
                    z=torch.einsum('ij,bgjt->bgit',r,T.reshape(-1,3,3,128)).reshape_as(T)
                    with torch.no_grad(): pr=model(tx(z)).argmax(1).cpu().numpy()
                    rotrows.append(dict(config=cfg,seed=seed,deg=deg,axis=axis,sign=sign,macro_f1=f1_score(TY,pr,average='macro'),walking_recall=(pr[TY==0]==0).mean()))
        pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
        pd.DataFrame(preds).to_csv(out/'predictions.csv',index=False)
        pd.DataFrame(rotrows).to_csv(out/'rotation_test.csv',index=False)
        print(cfg,seed,'best epoch',best_epoch,'val',round(best,4),'test',round(rows[-1]['macro_f1'],4),'s',round(time.time()-start,1),flush=True)
d=pd.DataFrame(rows);d[d.session=='ALL'].groupby(['config','split'])[['accuracy','macro_f1']].agg(['mean','std']).to_csv(out/'summary.csv')
print(d[d.session=='ALL'].groupby(['config','split'])[['accuracy','macro_f1']].agg(['mean','std']),flush=True)
print(pd.DataFrame(rotrows).groupby(['config','deg'])[['macro_f1','walking_recall']].mean(),flush=True)
