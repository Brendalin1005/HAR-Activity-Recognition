"""Compare frozen checkpoints on the original 4 validation subjects ONLY.
Does not read official UCI test members or train/update any model.
"""
import argparse, io, json, zipfile, sys
from pathlib import Path
import numpy as np,pandas as pd,torch
p=argparse.ArgumentParser()
for n in ['uci','app','v10','v12','out']:p.add_argument('--'+n,type=Path,required=True)
a=p.parse_args();sys.path.insert(0,str(a.app.resolve()))
import har_core as h
from evaluate_real_data import scores
torch.set_num_threads(2)
a.out.mkdir(parents=True,exist_ok=True)
# Official archive may contain the original zip. Only open validation source files under train/.
def roots(p):
 if p.is_dir():
  matches=list(p.rglob('subject_train.txt'));assert len(matches)==1,matches
  r=matches[0].parent
  return lambda x:(r/x).read_bytes()
 z=zipfile.ZipFile(p);matches=[x for x in z.namelist() if x.endswith('/train/subject_train.txt') or x=='train/subject_train.txt']
 if not matches:
  inner=[x for x in z.namelist() if x.lower().endswith('.zip') and '__MACOSX' not in x]
  assert len(inner)==1,inner
  z=zipfile.ZipFile(io.BytesIO(z.read(inner[0])))
  matches=[x for x in z.namelist() if x.endswith('/train/subject_train.txt') or x=='train/subject_train.txt']
 assert len(matches)==1,matches
 root=matches[0].rsplit('/',1)[0]
 return lambda x:z.read(root+'/'+x)
get=roots(a.uci)
s=np.loadtxt(io.BytesIO(get('subject_train.txt')),dtype=int)
y=np.loadtxt(io.BytesIO(get('y_train.txt')),dtype=int)-1
val=np.isin(s,[3,16,22,23]);train=np.isin(s,[1,5,6,7,8,11,14,15,17,19,21,25,26,27,28,29,30])
assert (len(s),sum(train),sum(val))==(7352,5952,1400)
raw=np.stack([np.loadtxt(io.BytesIO(get('Inertial Signals/'+c+'_train.txt')),dtype=np.float32) for c in h.CHANNEL_NAMES],axis=1)
assert raw.shape==(7352,9,128)
# Original source train-only normalization; verify using source data before inference.
mu=raw[train].mean(axis=(0,2));sd=raw[train].std(axis=(0,2))
assert np.allclose(mu,h.NORM_MEAN.reshape(-1),rtol=1e-3,atol=1e-5)
assert np.allclose(sd,h.NORM_STD.reshape(-1),rtol=1e-3,atol=1e-5)
X,y,subjects=raw[val],y[val],s[val]
models=[('V1-CNN',0,h.get_model('CNN-100k')),('V1-LSTM',0,h.get_model('LSTM-100k'))]+[('V9-A',i,h.get_model(f'V9-V6-CNN-A-s{i}')) for i in range(5)]
for family,folder in [('V10',a.v10),('V12',a.v12)]:
 for entry in json.loads((folder/'manifest_entries.json').read_text()):
  model=h._builder(entry)();model.load_state_dict(torch.load(folder/entry['file'],map_location='cpu',weights_only=True),strict=True)
  models.append((family,entry['seed'],model.eval()))
rows=[];pp=[]
for family,seed,model in models:
 pred=h.predict_batched(model,X)[0];rows.append(dict(family=family,seed=seed,**scores(y,pred)))
 pp.extend(dict(family=family,seed=seed,subject=int(sub),window=i,true=int(t),pred=int(pr)) for i,(sub,t,pr) in enumerate(zip(subjects,y,pred)))
df=pd.DataFrame(rows);df.to_csv(a.out/'uci_val_per_seed.csv',index=False);pd.DataFrame(pp).to_csv(a.out/'uci_val_predictions.csv',index=False)
summary=df.groupby('family')[[c for c in df if c in ['accuracy','macro_f1'] or c.startswith('recall_')]].agg(['mean','std','min'])
summary.to_csv(a.out/'uci_val_summary.csv');print(summary.to_string())
