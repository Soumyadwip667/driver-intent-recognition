import h5py, numpy as np
from sklearn.metrics import roc_auc_score
f = h5py.File('data/raw/bbci/VPae.mat', 'r')
x = f['cnt/x']
names = [''.join(chr(c) for c in f[r[0]][:].ravel()) for r in f['cnt/clab'][:]]
fs = 200.0
mrk = f['mrk']
cls = [''.join(chr(c) for c in f[r[0]][:].ravel()) for r in mrk['className'][:]]
y = mrk['y'][:].argmax(axis=1)
t = mrk['time'][:].ravel()
VEH = ['gas','brake','dist_to_lead','wheel_X','wheel_Y','lead_gas','lead_brake']
for v in VEH:
    sig = np.asarray(x[names.index(v), :], dtype=float)
    F, L = [], []
    for lab, c in [(1,'car_brake'),(0,'car_normal')]:
        for ms in t[y == cls.index(c)]:
            i = int(ms/1000*fs)
            if i-200 < 0 or i > sig.shape[0]: continue
            w = sig[i-200:i]
            F.append([w.mean(), w.std()]); L.append(lab)
    F, L = np.array(F), np.array(L)
    print('%-14s mean-AUC %.3f   std-AUC %.3f' % (v, roc_auc_score(L, F[:,0]), roc_auc_score(L, F[:,1])))
