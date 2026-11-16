import h5py, numpy as np
f = h5py.File('data/raw/bbci/VPae.mat', 'r')
x = f['cnt/x']
names = [''.join(chr(c) for c in f[r[0]][:].ravel()) for r in f['cnt/clab'][:]]
fs = 200.0
mrk = f['mrk']
cls = [''.join(chr(c) for c in f[r[0]][:].ravel()) for r in mrk['className'][:]]
y = mrk['y'][:].argmax(axis=1)
t = mrk['time'][:].ravel()
brk = t[y == cls.index('car_brake')]

def onset(sig, ms):
    i = int(ms/1000*fs)
    base = sig[i-int(2*fs):i-int(1.5*fs)]
    mu, sd = base.mean(), base.std() + 1e-9
    seg = sig[i-int(2*fs):i+int(1*fs)]
    z = np.abs(seg - mu) / sd
    hit = np.where(z > 3)[0]
    return (hit[0]/fs - 2.0) if hit.size else np.nan   # seconds rel. to marker

for v in ['lead_gas', 'lead_brake', 'dist_to_lead', 'brake', 'gas']:
    sig = np.asarray(x[names.index(v), :], dtype=float)
    o = np.array([onset(sig, ms) for ms in brk])
    o = o[~np.isnan(o)]
    print('%-13s n=%3d  onset rel. marker (s): median %+.2f  IQR %+.2f..%+.2f' %
          (v, len(o), np.median(o), *np.percentile(o, [25, 75])))
