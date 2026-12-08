"""V8: lightweight, rotation-invariant motion gate and optional gait expert."""
import torch
from torch import nn

def features(raw, include_gait=True):
    # raw in physical units: accel in g, gyro in rad/s
    body,gyro,total=raw[:,:3],raw[:,3:6],raw[:,6:9]
    gravity=total-body
    eps=1e-8
    def rms(x): return (x.square().sum(1).mean(-1)+eps).sqrt()
    gate=torch.stack([rms(body).log(),rms(gyro).log(),
                      rms(body[:,:,1:]-body[:,:,:-1]).log(),
                      rms(gyro[:,:,1:]-gyro[:,:,:-1]).log()],dim=1)
    if not include_gait: return gate, None
    g=gravity.mean(-1); unit=g/(g.norm(dim=1,keepdim=True)+eps)
    gait=[]
    for x in [body,gyro]:
        # Directional energy fraction and normalized multi-lag correlation.
        proj=(x*unit[:,:,None]).sum(1)
        gait.append(proj.square().mean(-1)/(x.square().sum(1).mean(-1)+eps))
        z=x-x.mean(-1,keepdim=True)
        for lag in [10,20,30,40,50]:
            left,right=z[:,:,:-lag],z[:,:,lag:]
            numerator=(left*right).sum((1,2))
            denom=(left.square().sum((1,2))*right.square().sum((1,2))+eps).sqrt()
            gait.append(numerator/denom)
    return gate,torch.stack(gait,dim=1)

class HierarchicalHAR(nn.Module):
    def __init__(self,base,mu,sd,gate_blend,gait_blend):
        super().__init__()
        self.base=base
        self.register_buffer("norm_mean",torch.as_tensor(mu,dtype=torch.float32).reshape(1,9,1))
        self.register_buffer("norm_std",torch.as_tensor(sd,dtype=torch.float32).reshape(1,9,1))
        self.gate_blend=float(gate_blend); self.gait_blend=float(gait_blend)
        self.gate=nn.Linear(4,1)
        self.gait=nn.Linear(12,3) if self.gait_blend else None
    def forward(self,x):
        z=self.base(x).float()
        raw=x.float()*self.norm_std+self.norm_mean
        fg,fd=features(raw,include_gait=self.gait is not None)
        # P(dynamic) and within-group probabilities, all normalized.
        base=z.softmax(-1)
        q=(1-self.gate_blend)*base[:,:3].sum(1,keepdim=True)+self.gate_blend*self.gate(fg).sigmoid()
        md=z[:,:3].softmax(-1)
        if self.gait is not None:
            md=(1-self.gait_blend)*md+self.gait_blend*self.gait(fd).softmax(-1)
        ms=z[:,3:].softmax(-1)
        p=torch.cat([q*md,(1-q)*ms],1)
        return p.clamp_min(1e-10).log()
