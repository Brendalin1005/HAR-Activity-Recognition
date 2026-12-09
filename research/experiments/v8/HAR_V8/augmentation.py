"""Physical-unit HAR augmentation. Input (N,9,128): body accel, gyro, total accel."""
import numpy as np

RECIPES = {"E0": "", "E1": "a", "E2": "t", "E3": "r", "E4": "at", "E5": "ar", "E6": "atr"}

def transform(x, y, rng, operations, probability=0.65, fixed=None):
    """Apply transforms to copies of raw windows. Dynamic classes 0-2 get scaling/speed.
    Rotate all 3 vector groups consistently for all six classes. Fixed parameters are
    used for synthetic validation scenarios, not sampled from real phone labels."""
    x = np.array(x, dtype=np.float32, copy=True)
    n, _, T = x.shape
    active = rng.random(n) < probability
    moving = active & (np.asarray(y) < 3)
    if "t" in operations:
        speed = np.full(n, fixed["speed"]) if fixed and "speed" in fixed else rng.uniform(.85,1.15,n)
        speed = np.where(moving, speed, 1.)
        pos = np.clip((np.arange(T)[None,:] - (T-1)/2) * speed[:,None] + (T-1)/2, 0, T-1)
        lo = np.floor(pos).astype(int)
        hi = np.minimum(lo+1,T-1)
        w = (pos-lo).astype(np.float32)[:,None,:]
        x = np.take_along_axis(x,lo[:,None,:],axis=2)*(1-w) + np.take_along_axis(x,hi[:,None,:],axis=2)*w
    if "a" in operations:
        scale = np.full(n,fixed["scale"]) if fixed and "scale" in fixed else rng.uniform(.5,1.2,n)
        scale = np.where(moving,scale,1.).astype(np.float32)[:,None,None]
        # Preserve gravity = total acceleration - body acceleration.
        gravity = x[:,6:9]-x[:,:3]
        x[:,:3] *= scale
        x[:,3:6] *= scale
        x[:,6:9] = gravity + x[:,:3]
    if "r" in operations:
        axis = rng.normal(size=(n,3))
        axis /= np.maximum(np.linalg.norm(axis,axis=1,keepdims=True),1e-12)
        deg = np.full(n,fixed["angle"]) if fixed and "angle" in fixed else rng.uniform(-10,10,n)
        theta = np.deg2rad(np.where(active,deg,0.))
        ux,uy,uz = axis.T
        K = np.zeros((n,3,3))
        K[:,0,1]=-uz; K[:,0,2]=uy
        K[:,1,0]=uz; K[:,1,2]=-ux
        K[:,2,0]=-uy; K[:,2,1]=ux
        R = (np.eye(3)[None,:,:] + np.sin(theta)[:,None,None]*K + (1-np.cos(theta))[:,None,None]*(K@K)).astype(np.float32)
        x = np.einsum("nij,ngjt->ngit",R,x.reshape(n,3,3,T)).reshape(n,9,T)
    return x.astype(np.float32,copy=False)
