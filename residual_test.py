import h5py, numpy as np
from scipy.signal import butter, lfilter
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

f = h5py.File('data/raw/bbci/VPae.mat', 'r')
x = f['cnt/x']
names = [''.join(chr(c) for c in f[r[0]][:].ravel()) for r in f['cnt/clab'][:]]
fs = 200.0
VEH = ['gas','brake','dist_to_lead','wheel_X','wheel_Y','lead_gas','lead_brake']
EXCL = set(['EOGv','EOGh','EMGf'] + VEH)
eeg_idx = [i for i,n in enumerate(names) if n not in EXCL]
b, a = butter(4, [0.5/(fs/2), 45/(fs/2)], btype='band')
eeg = lfilter(b, a, x[eeg_idx, :].astype(float), axis=1)
veh = np.stack([np.asarray(x[names.index(v), :], dtype=float) for v in VEH])

mrk = f['mrk']
cls = [''.join(chr(c) for c in f[r[0]][:].ravel()) for r in mrk['className'][:]]
y = mrk['y'][:].argmax(axis=1)
t = mrk['time'][:].ravel()

def build(t0, t1):
    E, V, Y, T = [], [], [], []
    for lab, c in [(1,'car_brake'), (0,'car_normal')]:
        for ms in t[y == cls.index(c)]:
            m = ms/1000*fs
            i0, i1 = int(m + t0*fs), int(m + t1*fs)
            if i0 < 0 or i1 > eeg.shape[1]: continue
            E.append(eeg[:, i0:i1][:, ::10].ravel())
            V.append(np.concatenate([veh[:, i0:i1].mean(1), veh[:, i0:i1].std(1)]))
            Y.append(lab); T.append(ms)
    return np.array(E), np.array(V), np.array(Y), np.array(T)

E, V, Y, T = build(-2.0, -1.5)
rank = np.argsort(np.argsort(T)); groups = rank*5//len(T)
aucs = []
for tr, te in GroupKFold(5).split(E, Y, groups):
    mu, sd = V[tr].mean(0), V[tr].std(0) + 1e-9
    Vz = (V - mu) / sd
    reg = Ridge(alpha=10.0).fit(Vz[tr], E[tr])          # EEG explained by vehicle, fit on train only
    Rtr = E[tr] - reg.predict(Vz[tr])
    Rte = E[te] - reg.predict(Vz[te])
    clf = LDA(solver='lsqr', shrinkage='auto').fit(Rtr, Y[tr])
    aucs.append(roc_auc_score(Y[te], clf.decision_function(Rte)))
print('EEG residual after vehicle regression, -2.0..-1.5 s: AUC %.3f +/- %.3f' % (np.mean(aucs), np.std(aucs)))
