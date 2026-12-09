"""Raw-window wrappers for V18/V21/V22 CNN checkpoints."""
import torch
from torch import nn

def hybrid_features(x):
    body,gyro,total=x[:,0:3],x[:,3:6],x[:,6:9]
    g=(total-body).mean(-1,keepdim=True)
    u=g/g.norm(dim=1,keepdim=True).clamp_min(1e-6)
    parts=[x]
    for b in (body,gyro,total):
        v=(b*u).sum(1,keepdim=True)
        parts.extend([b.norm(dim=1,keepdim=True),v,(b-v*u).norm(dim=1,keepdim=True)])
    return torch.cat(parts,dim=1)

class PhoneCNN(nn.Module):
    # har_core.predict_windows must skip global UCI normalization for this wrapper.
    takes_raw_windows=True
    def __init__(self,cnn_cls,width,in_ch,mode):
        super().__init__()
        self.mode=mode
        self.net=cnn_cls(width,3,7,'exp',.1,in_ch=in_ch)
        self.register_buffer('input_mean',torch.zeros(1,in_ch,1))
        self.register_buffer('input_std',torch.ones(1,in_ch,1))
    def forward(self,x):
        if self.mode=='hybrid':x=hybrid_features(x)
        return self.net((x-self.input_mean)/self.input_std)
