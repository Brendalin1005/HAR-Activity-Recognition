"""Fixed-angle synthetic test of frozen V22 models on Dec03 test recordings."""
import argparse,pathlib,sys,torch,numpy as np,pandas as pd
from scipy.spatial.transform import Rotation
from sklearn.metrics import f1_score
from har_feature_ablation import DilatedResCNN
p=argparse.ArgumentParser();p.add_argument('--phone',type=pathlib.Path,required=True);p.add_argument('--models',type=pathlib.Path,required=True);a=p.parse_args()
sys.path.insert(0,str(a.phone/'code'));import har_core as h
torch.set_num_threads(2)
X=[];Y=[]
for ident in ['173318','173818']:
 d=a.phone/'data'/('20261203-'+ident+'_rec')
 rec,_=h.load_recording(h.collect_files([str(d/f) for f in ['acc.csv','gyro.csv','labels.csv']]),'generic','android')
 x,c=h.preprocess_recording(rec);y=h.labels_at(h.parse_labels(pd.read_csv(d/'labels.csv')),c)
 X.append(x[y>=0]);Y.append(y[y>=0])
X=torch.tensor(np.concatenate(X));Y=np.concatenate(Y);rows=[]
def features(x,cfg):
 if cfg!='hybrid':return x
 b,g,t=x[:,0:3],x[:,3:6],x[:,6:9];u=(t-b).mean(-1,keepdim=True);u=u/u.norm(dim=1,keepdim=True).clamp_min(1e-6)
 parts=[x]
 for v in (b,g,t):
  w=(v*u).sum(1,keepdim=True);parts.extend([v.norm(dim=1,keepdim=True),w,(v-w*u).norm(dim=1,keepdim=True)])
 return torch.cat(parts,dim=1)
for file in sorted(a.models.glob('*.pt')):
 ck=torch.load(file,map_location='cpu',weights_only=True);cfg=ck['config'];seed=int(file.stem[-1]);model=DilatedResCNN(ck['width'],3,7,'exp',.1,in_ch=ck['in_ch']);model.load_state_dict(ck['model']);model.eval()
 for deg in [0,10,30,60,90]:
  for axis in range(3) if deg else [0]:
   for sign in [-1,1] if deg else [1]:
    r=torch.tensor(Rotation.from_rotvec(np.eye(3)[axis]*np.deg2rad(deg*sign)).as_matrix(),dtype=X.dtype)
    z=torch.einsum('ij,bgjt->bgit',r,X.reshape(-1,3,3,128)).reshape_as(X)
    with torch.no_grad():pr=model((features(z,cfg)-ck['norm_mean'])/ck['norm_std']).argmax(1).numpy()
    rows.append(dict(config=cfg,seed=seed,deg=deg,axis=axis,sign=sign,macro_f1=f1_score(Y,pr,average='macro'),walking_recall=(pr[Y==0]==0).mean()))
pd.DataFrame(rows).to_csv(a.models/'rotation_test.csv',index=False)
print(pd.DataFrame(rows).groupby(['config','deg'])[['macro_f1','walking_recall']].mean().mul(100).round(2))
