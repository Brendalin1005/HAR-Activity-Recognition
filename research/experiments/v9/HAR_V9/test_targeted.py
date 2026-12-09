"""NumPy-only checks. No synthetic results should be reported as model performance."""
import numpy as np
from targeted import walking_scale, spectral_targets, validation_views
from augmentation import transform
rng=np.random.default_rng(55)
x=rng.normal(size=(12,9,128)).astype(np.float32)
y=np.arange(12)%6
z=walking_scale(x,y,rng,1.,.5)
np.testing.assert_array_equal(x[y!=0],z[y!=0])
np.testing.assert_allclose(z[y==0,:3],.5*x[y==0,:3])
np.testing.assert_array_equal(z[:,3:6],x[:,3:6])
np.testing.assert_allclose(z[:,6:9]-z[:,:3],x[:,6:9]-x[:,:3],atol=5e-7)
np.testing.assert_array_equal(walking_scale(x,y,rng,0),x)
t=spectral_targets(x)
assert t.shape==(12,6) and np.isfinite(t).all()
np.testing.assert_allclose(t.reshape(12,2,3).sum(-1),1,atol=1e-6)
np.testing.assert_allclose(t,spectral_targets(x*.5),atol=1e-6)
rot=transform(x,y,rng,"r",1.,{"angle":10})
np.testing.assert_allclose(t,spectral_targets(rot),atol=1e-6)
assert np.all(spectral_targets(np.zeros_like(x))==0)
# Frequency separation check with synthetic sinusoids, not clinical or phone data.
ts=np.arange(128)/50.
s=np.zeros((3,9,128),np.float32)
for i,f in enumerate([.78,1.95,3.52]):
    s[i,0]=np.sin(2*np.pi*f*ts)
assert np.array_equal(spectral_targets(s)[:,:3].argmax(1),np.arange(3))
views=validation_views(x,y)
assert len(views)==4
assert all(v.shape==x.shape and np.isfinite(v).all() for v in views.values())
np.testing.assert_array_equal(views["clean"],x)
print("PASS: mask, unchanged gyro and gravity, no-op, spectral shape/finiteness, band separation, amplitude/rotation invariance, fixed validation views")
