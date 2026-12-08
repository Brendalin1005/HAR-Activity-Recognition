"""V9 training-only input shifts and rotation/amplitude-resistant spectral targets."""
import numpy as np
from augmentation import transform

# No inference wrapper or new deployable parameters.
RECIPES = {
    "C0": (False, False, False),
    "A": (True, False, False),
    "B": (False, True, False),
    "C": (False, False, True),
    "D": (True, True, True),
}

def walking_scale(x, y, rng, probability=.65, fixed=None):
    """Scale only body acceleration for flat walking; gyro and gravity stay unchanged."""
    x = np.array(x, dtype=np.float32, copy=True)
    mask = (np.asarray(y) == 0) & (rng.random(len(x)) < probability)
    factors = np.full(len(x), fixed) if fixed is not None else rng.uniform(.5,1.2,len(x))
    body = x[mask,:3].copy()
    x[mask,:3] *= factors[mask,None,None].astype(np.float32)
    x[mask,6:9] += x[mask,:3] - body
    return x

def spectral_targets(x):
    """Six band-power fractions (three bands each from body acceleration and gyro).
    Across-axis spectral energy is rotationally invariant; ratios remove uniform amplitude.
    50 Hz, 128 samples, Hann taper; no use of phone labels.
    """
    n,_,t=x.shape
    x=x[:,:6].astype(np.float64).reshape(n,2,3,t)
    x=(x-x.mean(-1,keepdims=True))*np.hanning(t)
    p=(np.abs(np.fft.rfft(x,axis=-1))**2).sum(2)
    f=np.fft.rfftfreq(t,d=1/50.)
    bands=np.stack([p[..., (f>=lo)&(f<hi)].sum(-1) for lo,hi in [(.39,1.2),(1.2,2.5),(2.5,5.)]],axis=-1)
    return (bands / np.maximum(bands.sum(-1,keepdims=True),1e-12)).reshape(n,6).astype(np.float32)

def validation_views(x,y):
    # Fixed UCI-only stress cases; each class retains its label.
    return {
      "clean": x,
      "walk_light": walking_scale(x,y,np.random.default_rng(901),1.,.55),
      "walk_slow": transform(walking_scale(x,y,np.random.default_rng(902),1.,.7),y,np.random.default_rng(903),"t",1.,{"speed":.85}),
      "mixed": transform(x,y,np.random.default_rng(904),"atr",1.,{"scale":.75,"speed":1.1,"angle":8}),
    }
