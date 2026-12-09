"""V22 mixed-domain experiment: UCI train subjects + Dec03 recording train only."""
import argparse, pathlib,sys,io,zipfile,copy,time
import numpy as np,pandas as pd,torch
from torch import nn
from sklearn.metrics import f1_score,accuracy_score,confusion_matrix
from har_feature_ablation import DilatedResCNN,solve_width,set_seed,CHANNEL_NAMES,ACTIVITY_NAMES,TRAIN_SUBJECTS,VAL_SUBJECTS
p=argparse.ArgumentParser()
p.add_argument('--uci',type=pathlib.Path,required=True)
p.add_argument('--phone',type=pathlib.Path,required=True)
p.add_argument('--out',type=pathlib.Path,required=True)
p.add_argument('--seed',type=int,required=True)
p.add_argument('--config',choices=['rotation','hybrid'],required=True)
p.add_argument('--threads',type=int,default=2)
a=p.parse_args();sys.path.insert(0,str(a.phone/'code'))
import har_core as h
torch.set_num_threads(a.threads)
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
set_seed(a.seed);a.out.mkdir(parents=True,exist_ok=True)
def uci(split):
    with zipfile.ZipFile(a.uci) as z:
        def read(rel,dtype):return np.loadtxt(io.BytesIO(z.read('UCI HAR Dataset/'+rel)),dtype=dtype)
        x=np.stack([read(f'{split}/Inertial Signals/{c}_{split}.txt',np.float32) for c in CHANNEL_NAMES],axis=1)
        y=read(f'{split}/y_{split}.txt',int)-1;s=read(f'{split}/subject_{split}.txt',int)
    return x,y,s
def prepare(ident,filter_train=False):
    d=a.phone/'data'/('20261203-'+ident+'_rec')
    rec,_=h.load_recording(h.collect_files([str(d/f) for f in ['acc.csv','gyro.csv','labels.csv']]),'generic','android')
    x,c=h.preprocess_recording(rec);labels=pd.read_csv(d/'labels.csv')
    y=h.labels_at(h.parse_labels(labels),c);keep=y>=0
    if filter_train:
        half=h.WIN/h.FS/2
        keep &= np.any((c[:,None]-half>=labels.start_s.to_numpy())&(c[:,None]+half<=labels.end_s.to_numpy()),axis=1)
        for key in ['acc','gyro']:
            t=np.unique(rec['t_'+key])
            for i in np.flatnonzero(np.diff(t)>.25):keep &= ~((c+half>=t[i]-1)&(c-half<=t[i+1]+1))
    return x[keep].astype('float32'),y[keep].astype('int64')
def phone(ids,filter_train=False):
    pairs=[prepare(i,filter_train) for i in ids]
    return np.concatenate([v[0] for v in pairs]),np.concatenate([v[1] for v in pairs])
def rotate(x):
    b=x.shape[0];axis=torch.randn(b,3,device=x.device);axis=axis/axis.norm(dim=1,keepdim=True).clamp_min(1e-8)
    theta=torch.rand(b,device=x.device)*torch.pi/2*(torch.rand(b,device=x.device)<.5)
    ax,ay,az=axis.unbind(1);z=torch.zeros_like(ax)
    K=torch.stack([z,-az,ay,az,z,-ax,-ay,ax,z],1).reshape(b,3,3)
    R=torch.eye(3,device=x.device)[None]+theta.sin()[:,None,None]*K+(1-theta.cos()[:,None,None])*(K@K)
    return torch.einsum('bij,bgjt->bgit',R,x.reshape(b,3,3,-1)).reshape_as(x)
def features(x):
    if a.config!='hybrid':return x
    body,gyro,total=x[:,0:3],x[:,3:6],x[:,6:9]
    g=(total-body).mean(-1,keepdim=True);u=g/g.norm(dim=1,keepdim=True).clamp_min(1e-6)
    parts=[x]
    for b in (body,gyro,total):
        v=(b*u).sum(1,keepdim=True)
        parts.extend([b.norm(dim=1,keepdim=True),v,(b-v*u).norm(dim=1,keepdim=True)])
    return torch.cat(parts,dim=1)
ux,uy,us=uci('train')
train=np.isin(us,TRAIN_SUBJECTS);val=np.isin(us,VAL_SUBJECTS)
assert train.sum()==5952 and val.sum()==1400 and not np.any(train&val)
px,py=phone(['165130','165706','170310','171621','174323','174841'],True)
pv,pvy=phone(['172703']);pt,pty=phone(['173318','173818'])
assert (len(py),len(pvy),len(pty))==(893,164,328)
# No test read before fitting. The phone test from fixed recordings is loaded but never used during training.
XU=torch.tensor(ux[train],device=device);YU=torch.tensor(uy[train],device=device)
XP=torch.tensor(px,device=device);YP=torch.tensor(py,device=device)
fu,fp=features(XU),features(XP)
mean=(fu.mean((0,2),keepdim=True)+fp.mean((0,2),keepdim=True))/2
std=((fu.square().mean((0,2),keepdim=True)+fp.square().mean((0,2),keepdim=True))/2-mean.square()).clamp_min(1e-10).sqrt()
def tx(x):return (features(x)-mean)/std
uv=tx(torch.tensor(ux[val],device=device));pv=tx(torch.tensor(pv,device=device))
width,params=solve_width(lambda w:DilatedResCNN(w,3,7,'exp',.1,in_ch=fu.shape[1]),10000)
set_seed(a.seed)
model=DilatedResCNN(width,3,7,'exp',.1,in_ch=fu.shape[1]).to(device)
opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
# Uniform allocation to each domain; uniform class sampling within each domain.
wu=(1/torch.bincount(YU).float())[YU];wp=(1/torch.bincount(YP).float())[YP]
@torch.no_grad()
def predict(x):return torch.cat([model(b).argmax(1) for b in x.split(256)]).cpu().numpy()
def f1(y,p):return f1_score(y,p,labels=list(range(6)),average='macro',zero_division=0)
best=-1;stale=0;history=[]
for epoch in range(60):
    model.train()
    # 48 steps x 64 windows = 3072 draws per epoch (1536 from each domain).
    for j in range(48):
        iu=torch.multinomial(wu,32,replacement=True);ip=torch.multinomial(wp,32,replacement=True)
        x=torch.cat([XU[iu],XP[ip]]);y=torch.cat([YU[iu],YP[ip]])
        opt.zero_grad();loss=nn.functional.cross_entropy(model(tx(rotate(x))),y);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
    model.eval();uf=f1(uy[val],predict(uv));pf=f1(pvy,predict(pv));score=(uf+pf)/2
    history.append(dict(epoch=epoch+1,uci_val_f1=uf,phone_val_f1=pf,selection_score=score))
    if score>best:best=score;state=copy.deepcopy(model.state_dict());best_epoch=epoch+1;stale=0
    else:stale+=1
    if (epoch+1)%5==0:print(a.config,a.seed,'epoch',epoch+1,'UCI',round(uf,3),'phone',round(pf,3),'best',round(best,3),flush=True)
    if stale>=10:break
model.load_state_dict(state);model.eval()
stem=f'{a.config}_cnn_seed{a.seed}'
torch.save(dict(model={k:v.cpu() for k,v in state.items()},norm_mean=mean.cpu(),norm_std=std.cpu(),config=a.config,width=width,in_ch=int(fu.shape[1]),params=params),a.out/f'{stem}.pt')
pd.DataFrame(history).to_csv(a.out/f'{stem}_history.csv',index=False)
ut,uty,uts=uci('test')
assert len(uty)==2947 and not set(uts).intersection(us)
rows=[];pred=[]
for domain,split,x,y,s in [('uci','val',uv,uy[val],us[val]),('phone','val',pv,pvy,np.full(len(pvy),172703)),('uci','test',tx(torch.tensor(ut,device=device)),uty,uts),('phone','test',tx(torch.tensor(pt,device=device)),pty,np.repeat([173318,173818],164))]:
    pr=predict(x)
    rows.append(dict(config=a.config,seed=a.seed,params=params,epoch=best_epoch,domain=domain,split=split,n=len(y),accuracy=accuracy_score(y,pr),macro_f1=f1(y,pr),**{f'recall_{name}':float((pr[y==k]==k).mean()) for k,name in enumerate(ACTIVITY_NAMES)}))
    pred.extend(dict(config=a.config,seed=a.seed,domain=domain,split=split,window=i,group=int(g),true=int(t),pred=int(q)) for i,(g,t,q) in enumerate(zip(s,y,pr)))
pd.DataFrame(rows).to_csv(a.out/f'{stem}_metrics.csv',index=False)
pd.DataFrame(pred).to_csv(a.out/f'{stem}_predictions.csv',index=False)
print('DONE',a.config,a.seed,'best',best_epoch,pd.DataFrame(rows)[['domain','split','accuracy','macro_f1']].to_string(index=False),flush=True)
