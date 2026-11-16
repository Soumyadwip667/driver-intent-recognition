import sys, glob, h5py, numpy as np
from scipy.signal import butter, lfilter
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

fs = 200.0
VEH = ['gas','brake','dist_to_lead','wheel_X','wheel_Y','lead_gas','lead_brake']
WINDOWS = [(-2.0,-1.5), (-1.0,-0.5), (-0.5,0.0)]

def load(path):
    f = h5py.File(path, 'r')
    x = f['cnt/x']
    names = [''.join(chr(c) for c in f[r[0]][:].ravel()) for r in f['cnt/clab'][:]]
    excl = set(['EOGv','EOGh','EMGf'] + VEH)
    eeg_idx = [i for i,n in enumerate(names) if n not in excl]
    b, a = butter(4, [0.5/(fs/2), 45/(fs/2)], btype='band')
    eeg = lfilter(b, a, x[eeg_idx, :].astype(float), axis=1)
    veh = np.stack([np.asarray(x[names.index(v), :], dtype=float) for v in VEH])
    mrk = f['mrk']
    cls = [''.join(chr(c) for c in f[r[0]][:].ravel()) for r in mrk['className'][:]]
    y = mrk['y'][:].argmax(axis=1)
    t = mrk['time'][:].ravel()
    return eeg, veh, cls, y, t

def build(eeg, veh, cls, y, t, t0, t1):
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

def cv(X, Y, groups):
    aucs = []
    for tr, te in GroupKFold(5).split(X, Y, groups):
        clf = LDA(solver='lsqr', shrinkage='auto').fit(X[tr], Y[tr])
        aucs.append(roc_auc_score(Y[te], clf.decision_function(X[te])))
    return np.mean(aucs)

def cv_resid(E, V, Y, groups):
    aucs = []
    for tr, te in GroupKFold(5).split(E, Y, groups):
        mu, sd = V[tr].mean(0), V[tr].std(0) + 1e-9
        Vz = (V - mu) / sd
        reg = Ridge(alpha=10.0).fit(Vz[tr], E[tr])
        clf = LDA(solver='lsqr', shrinkage='auto').fit(E[tr] - reg.predict(Vz[tr]), Y[tr])
        aucs.append(roc_auc_score(Y[te], clf.decision_function(E[te] - reg.predict(Vz[te]))))
    return np.mean(aucs)

files = sys.argv[1:] or sorted(glob.glob('data/raw/bbci/VP*.mat'))
rows = []
for p in files:
    eeg, veh, cls, y, t = load(p)
    out = []
    for t0, t1 in WINDOWS:
        E, V, Y, T = build(eeg, veh, cls, y, t, t0, t1)
        groups = np.argsort(np.argsort(T)) * 5 // len(T)
        out.append((cv(E,Y,groups), cv(V,Y,groups), cv_resid(E,V,Y,groups)))
    rows.append(out)
    print(p.split('/')[-1], ' | '.join('EEG %.2f veh %.2f res %.2f' % o for o in out), flush=True)

if rows:
    print('\nMEAN over %d subjects' % len(rows))
    for k, (t0, t1) in enumerate(WINDOWS):
        a = np.array([r[k] for r in rows]).mean(0)
        print('%.1f..%.1f s: EEG %.3f  vehicle %.3f  EEG-residual %.3f' % (t0, t1, *a))
