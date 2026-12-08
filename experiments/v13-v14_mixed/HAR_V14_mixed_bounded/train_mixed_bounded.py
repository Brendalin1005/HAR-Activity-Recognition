"""UCI source replay plus phone adaptation, fixed original subject split.
Select phone weight exclusively using original UCI validation retention constraints.
The official UCI test is not loaded. Dongxu 145558 is scored only after selection.
"""
import argparse,copy,io,json,sys,zipfile,time
from pathlib import Path
import numpy as np,pandas as pd,torch
import torch.nn.functional as F
p=argparse.ArgumentParser()
for k in ['uci','app','data','v10','v12','out']:p.add_argument('--'+k,type=Path,required=True)
a=p.parse_args();sys.path.insert(0,str(a.app.resolve()))
import har_core as h
from evaluate_real_data import load_windows,scores
torch.set_num_threads(2);torch.manual_seed(42)
a.out.mkdir(parents=True,exist_ok=True);assets=a.out.parent/'candidate_models';assets.mkdir(exist_ok=True)
def reader(p):
 if p.is_dir():
  m=list(p.rglob('subject_train.txt'));assert len(m)==1;return lambda x:(m[0].parent/x).read_bytes()
 z=zipfile.ZipFile(p);m=[n for n in z.namelist() if n.endswith('/train/subject_train.txt')]
 if not m:
  inner=[n for n in z.namelist() if n.lower().endswith('.zip') and '__MACOSX' not in n];assert len(inner)==1
  z=zipfile.ZipFile(io.BytesIO(z.read(inner[0])));m=[n for n in z.namelist() if n.endswith('/train/subject_train.txt')]
 assert len(m)==1;root=m[0].rsplit('/',1)[0];return lambda x:z.read(root+'/'+x)
get=reader(a.uci);s=np.loadtxt(io.BytesIO(get('subject_train.txt')),dtype=int);y=np.loadtxt(io.BytesIO(get('y_train.txt')),dtype=int)-1
train=np.isin(s,[1,5,6,7,8,11,14,15,17,19,21,25,26,27,28,29,30]);val=np.isin(s,[3,16,22,23])
assert (sum(train),sum(val))==(5952,1400)
raw=np.stack([np.loadtxt(io.BytesIO(get('Inertial Signals/'+c+'_train.txt')),dtype=np.float32) for c in h.CHANNEL_NAMES],axis=1)
assert raw.shape==(7352,9,128)
assert np.allclose(raw[train].mean((0,2)),h.NORM_MEAN.reshape(-1),rtol=1e-3,atol=1e-5)
assert np.allclose(raw[train].std((0,2)),h.NORM_STD.reshape(-1),rtol=1e-3,atol=1e-5)
xsrc,xval=raw[train],raw[val];ysrc=torch.tensor(y[train]);yval=y[val]
def rec(k):
 ds=[d for d in a.data.iterdir() if k in d.name and (d/'labels.csv').exists()];assert len(ds)==1
 return load_windows(ds[0])
ks=['145053','153410','154138'];phone={k:rec(k) for k in ks}
mixes=[.10,.25,.50,.75]; blends=[.10,.25,.50,.75,1.]
def balanced(y):
 c=torch.bincount(y,minlength=6).float();w=torch.zeros(6);w[c>0]=1/c[c>0];return w
def features(m,x):
 cap=[];handle=m.head.register_forward_pre_hook(lambda layer,inputs:cap.append(inputs[0].detach().clone()))
 with torch.inference_mode():
  for i in range(0,len(x),256):m(torch.from_numpy(h.normalize(x[i:i+256],h.NORM_MEAN,h.NORM_STD)))
 handle.remove()
 # clone outside inference-mode to permit head gradient computation
 return torch.cat(cap).clone().detach()
def fit(base,xs,ys,xp,yp,alpha):
 head=copy.deepcopy(base);w0=base.weight.detach();b0=base.bias.detach()
 opt=torch.optim.Adam(head.parameters(),lr=.001)
 sw=balanced(ys);pw=balanced(yp)
 for _ in range(40):
  opt.zero_grad()
  loss=(1-alpha)*F.cross_entropy(head(xs),ys,weight=sw)+alpha*F.cross_entropy(head(xp),yp,weight=pw)+.1*((head.weight-w0).square().sum()+(head.bias-b0).square().sum())
  loss.backward();opt.step()
 return head
def blend(base,new,beta):
 head=copy.deepcopy(base)
 with torch.no_grad():
  head.weight.copy_((1-beta)*base.weight+beta*new.weight);head.bias.copy_((1-beta)*base.bias+beta*new.bias)
 return head
def pred(head,x):
 with torch.no_grad():return head(x).argmax(1).numpy()
vrows=[];holdpred=[];models={};full={}
for seed in range(5):
 nm=f'V9-V6-CNN-A-s{seed}';m=h.get_model(nm)
 fs=features(m,xsrc);fv=features(m,xval);fp={k:(features(m,w),torch.tensor(y)) for k,(w,y) in phone.items()}
 xp=torch.cat([fp[k][0] for k in ks]);yp=torch.cat([fp[k][1] for k in ks])
 vrows.append(dict(seed=seed,variant='V9-A',alpha=-1,beta=0,**scores(yval,pred(m.head,fv))))
 full[seed]={};models[seed]=m
 for alpha in mixes:
  head=fit(m.head,fs,ysrc,xp,yp,alpha)
  for beta in blends:
   candidate=blend(m.head,head,beta);full[seed][alpha,beta]=candidate
   vrows.append(dict(seed=seed,variant='mixed_bounded',alpha=alpha,beta=beta,**scores(yval,pred(candidate,fv))))
  for held in ks:
   tx=torch.cat([fp[k][0] for k in ks if k!=held]);ty=torch.cat([fp[k][1] for k in ks if k!=held]);vx,vy=fp[held]
   fold=fit(m.head,fs,ysrc,tx,ty,alpha)
   for beta in blends:
    pr=pred(blend(m.head,fold,beta),vx)
    holdpred.extend(dict(seed=seed,alpha=alpha,beta=beta,session=held,window=i,true=int(t),pred=int(v)) for i,(t,v) in enumerate(zip(vy.numpy(),pr)))
 print('finished seed',seed,flush=True)
v=pd.DataFrame(vrows);v.to_csv(a.out/'uci_val_per_seed.csv',index=False)
r=pd.DataFrame(holdpred);r.to_csv(a.out/'phone_loso_predictions.csv',index=False)
ph=pd.DataFrame([dict(seed=seed,alpha=alpha,beta=beta,**scores(d.true.to_numpy(),d.pred.to_numpy())) for (seed,alpha,beta),d in r.groupby(['seed','alpha','beta'])]);ph.to_csv(a.out/'phone_loso_per_seed.csv',index=False)
metrics=[c for c in v if c in ['accuracy','macro_f1'] or c.startswith('recall_')]
summary=v.groupby(['alpha','beta'])[metrics].agg(['mean','std','min']);summary.to_csv(a.out/'uci_val_summary.csv')
ph.groupby(['alpha','beta'])[[c for c in ph if c in ['accuracy','macro_f1'] or c.startswith('recall_')]].agg(['mean','std','min']).to_csv(a.out/'phone_loso_summary.csv')
means=v.groupby(['alpha','beta'])[metrics].mean();b=means.loc[(-1,0)]
# Maximize permitted phone weight while preserving source validation: <=1pp macro F1 loss, <=5pp each stair recall loss.
eligible=means[(means.index.get_level_values('alpha')>0)&(means.macro_f1>=b.macro_f1-.01)&(means.recall_WALKING_UPSTAIRS>=b.recall_WALKING_UPSTAIRS-.05)&(means.recall_WALKING_DOWNSTAIRS>=b.recall_WALKING_DOWNSTAIRS-.05)]
chosen=max(eligible.index,key=lambda x:(x[0]*x[1],-x[0])) if len(eligible) else None
(a.out/'selection.json').write_text(json.dumps(dict(chosen_alpha_beta=chosen,rule='largest alpha*beta subject to UCI validation macro F1 drop <= 1pp and each stair recall drop <= 5pp versus V9-A; tie smaller alpha; no test used',eligible_alpha_beta=list(eligible.index),test_used_for_selection=False),indent=2))
print('UCI validation means\n',means.to_string(),flush=True);print('phone LOSO means\n',ph.groupby(['alpha','beta'])[['accuracy','macro_f1','recall_WALKING']].mean().to_string(),flush=True);print('locked alpha',chosen,flush=True)
entries=[];eval_models=[]
for seed,m in models.items():
 eval_models.append(('V9-A',seed,m))
 for family,folder in [('V10',a.v10),('V12',a.v12)]:
  e=next(e for e in json.loads((folder/'manifest_entries.json').read_text()) if e['seed']==seed)
  ck=h._builder(e)();ck.load_state_dict(torch.load(folder/e['file'],weights_only=True),strict=True);eval_models.append((family,seed,ck.eval()))
 if chosen is None:continue
 mdl=copy.deepcopy(m);mdl.head.load_state_dict(full[seed][chosen].state_dict());n=f'V14-mixed-bounded-CNN-s{seed}'
 e=copy.deepcopy(next(e for e in h.MANIFEST['models'] if e['name']==f'V9-V6-CNN-A-s{seed}'));e.pop('val_f1',None)
 e.update(name=n,file=n+'.pt',source=f'V14 UCI replay plus three clean phone sessions, alpha and beta {chosen}')
 torch.save(mdl.state_dict(),assets/e['file']);rebuild=h._builder(e)();rebuild.load_state_dict(torch.load(assets/e['file'],weights_only=True),strict=True);assert h.count_params(rebuild)==e['n_params']
 entries.append(e);eval_models.append(('V14',seed,rebuild.eval()))
(assets/'manifest_entries.json').write_text(json.dumps(entries,indent=2))
# 145558 is evaluation-only and previously inspected; don't tune against it.
xt,yt=rec('145558');rr=[];pp=[]
for family,seed,m in eval_models:
 pr=h.predict_batched(m,xt)[0];rr.append(dict(family=family,seed=seed,**scores(yt,pr)));pp.extend(dict(family=family,seed=seed,window=i,true=int(t),pred=int(v)) for i,(t,v) in enumerate(zip(yt,pr)))
r=pd.DataFrame(rr);r.to_csv(a.out/'145558_per_seed.csv',index=False);pd.DataFrame(pp).to_csv(a.out/'145558_predictions.csv',index=False)
summary=r.groupby('family')[[c for c in r if c in ['accuracy','macro_f1'] or c.startswith('recall_')]].agg(['mean','std','min']);summary.to_csv(a.out/'145558_summary.csv')
print('Dongxu stress\n',r.groupby('family')[[c for c in r if c in ['accuracy','macro_f1'] or c.startswith('recall_')]].mean().to_string(),flush=True)
