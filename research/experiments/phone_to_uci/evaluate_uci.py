"""Frozen Dec03-only models on UCI official test set. No fitting or test-domain normalization."""
import argparse,io,zipfile,pathlib,sys
import numpy as np,pandas as pd,torch
from sklearn.metrics import f1_score,accuracy_score,confusion_matrix
p=argparse.ArgumentParser()
p.add_argument('--uci',type=pathlib.Path,required=True,help='inner UCI HAR Dataset.zip')
p.add_argument('--models',type=pathlib.Path,required=True,help='V21 directory containing output and lstm_output')
p.add_argument('--out',type=pathlib.Path,default=pathlib.Path('uci_results'))
a=p.parse_args()
sys.path.insert(0,str(a.models.resolve()))
from har_feature_ablation import DilatedResCNN,RNNClassifier,CHANNEL_NAMES,ACTIVITY_NAMES
torch.set_num_threads(2)
a.out.mkdir(exist_ok=True,parents=True)
with zipfile.ZipFile(a.uci) as z:
    def read(rel,dtype):
        name=[n for n in z.namelist() if not n.startswith('__MACOSX') and n.endswith('/'+rel)]
        assert len(name)==1,(rel,name)
        return np.loadtxt(io.BytesIO(z.read(name[0])),dtype=dtype)
    X=torch.tensor(np.stack([read(f'test/Inertial Signals/{c}_test.txt',np.float32) for c in CHANNEL_NAMES],axis=1))
    y=read('test/y_test.txt',int)-1
    subject=read('test/subject_test.txt',int)
assert X.shape==(2947,9,128) and len(np.unique(subject))==9 and set(y)==set(range(6))
print('data',X.shape,'subjects',np.unique(subject),'class counts',np.bincount(y),flush=True)
def hybrid(x):
    body,gyro,total=x[:,0:3],x[:,3:6],x[:,6:9]
    g=(total-body).mean(-1,keepdim=True);u=g/g.norm(dim=1,keepdim=True).clamp_min(1e-6)
    parts=[x]
    for a in (body,gyro,total):
        v=(a*u).sum(1,keepdim=True)
        parts.extend([a.norm(dim=1,keepdim=True),v,(a-v*u).norm(dim=1,keepdim=True)])
    return torch.cat(parts,dim=1)
H=hybrid(X)
metrics=[];preds=[];confs=[];subs=[]
for family,folder in [('cnn','output'),('lstm','lstm_output')]:
    for config in ['full','rotation','hybrid']:
        for seed in range(3):
            ck=torch.load(a.models/folder/f'{config}_{family}_seed{seed}.pt',map_location='cpu',weights_only=True)
            assert ck['config']==config
            model=DilatedResCNN(ck['width'],3,7,'exp',.1,in_ch=ck['in_ch']) if family=='cnn' else RNNClassifier(ck['width'],'lstm',2,False,'mean',0.,in_ch=ck['in_ch'])
            model.load_state_dict(ck['model']);model.eval()
            xx=H if config=='hybrid' else X
            xx=(xx-ck['norm_mean'])/ck['norm_std']
            with torch.inference_mode(): pr=torch.cat([model(b).argmax(1) for b in xx.split(256)]).numpy()
            m=dict(family=family,config=config,seed=seed,params=ck['params'],n=len(y),accuracy=accuracy_score(y,pr),macro_f1=f1_score(y,pr,labels=list(range(6)),average='macro'),**{f'recall_{act}':(pr[y==k]==k).mean() for k,act in enumerate(ACTIVITY_NAMES)})
            metrics.append(m)
            print(family,config,seed, f"acc {m['accuracy']:.4f} f1 {m['macro_f1']:.4f}",flush=True)
            preds.extend(dict(family=family,config=config,seed=seed,window=i,subject=int(s),true=int(t),pred=int(p)) for i,(s,t,p) in enumerate(zip(subject,y,pr)))
            for k in np.unique(subject):
                select=subject==k
                subs.append(dict(family=family,config=config,seed=seed,subject=k,n=int(select.sum()),accuracy=accuracy_score(y[select],pr[select]),macro_f1=f1_score(y[select],pr[select],average='macro',labels=list(range(6)),zero_division=0)))
            cm=confusion_matrix(y,pr,labels=list(range(6)))
            confs.extend(dict(family=family,config=config,seed=seed,true=ACTIVITY_NAMES[i],pred=ACTIVITY_NAMES[j],n=cm[i,j]) for i in range(6) for j in range(6))
d=pd.DataFrame(metrics);d.to_csv(a.out/'metrics.csv',index=False)
pd.DataFrame(preds).to_csv(a.out/'predictions.csv',index=False)
pd.DataFrame(confs).to_csv(a.out/'confusion.csv',index=False)
pd.DataFrame(subs).to_csv(a.out/'per_subject.csv',index=False)
cols=['accuracy','macro_f1']+[f'recall_{x}' for x in ACTIVITY_NAMES]
d.groupby(['family','config'])[cols].agg(['mean','std']).to_csv(a.out/'summary.csv')
print(d.groupby(['family','config'])[cols].mean().mul(100).round(2).to_string())
