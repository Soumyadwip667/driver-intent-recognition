import h5py, numpy as np
from scipy.signal import butter, lfilter
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

f = h5py.File('data/raw/bbci/VPae.mat', 'r')
x = f['cnt/x']
names = [''.join(chr(c) for c in f[r[0]][:].ravel()) for r in f['cnt/clab'][:]]
fs = 200.0
VEH = ['gas','brake','dist_to_lead','wheel_X','wheel_Y','lead_gas','lead_brake']
EXCL = set(['EOGv','EOGh','EMGf'] + VEH)
eeg_idx = [i for i,n in enumerate(names) if n not in EXCL]
veh_idx = [names.index(n) for n in VEH]

b, a = butter(4, [0.5/(fs/2), 45/(fs/2)], btype='band')
eeg = lfilter(b, a, x[eeg_idx, :].astype(float), axis=1)   # causal
order = np.argsort(veh_idx); veh = x[np.sort(veh_idx), :].astype(float)[np.argsort(order)]

mrk = f['mrk']
cls = [''.join(chr(c) for c in f[r[0]][:].ravel()) for r in mrk['className'][:]]
y = mrk['y'][:].argmax(axis=1)
t = mrk['time'][:].ravel()

def build(sig, feat, pre_s, post_s):
    X, Y, T = [], [], []
    for lab, cname in [(1,'car_brake'), (0,'car_normal')]:
        for ms in t[y == cls.index(cname)]:
            i = int(ms/1000*fs)
            i0, i1 = i - int(pre_s*fs), i + int(post_s*fs)
            if i0 < 0 or i1 > sig.shape[1]: continue
            X.append(feat(sig[:, i0:i1])); Y.append(lab); T.append(ms)
    return np.array(X), np.array(Y), np.array(T)

eeg_feat = lambda w: w[:, ::10].ravel()
veh_feat = lambda w: np.concatenate([w.mean(1), w.std(1)])

def cv(X, Y, T, block):
    aucs = []
    if block:
        rank = np.argsort(np.argsort(T))
        groups = rank * 5 // len(T)
        splits = GroupKFold(5).split(X, Y, groups)
    else:
        splits = StratifiedKFold(5, shuffle=True, random_state=0).split(X, Y)
    for tr, te in splits:
        clf = LDA(solver='lsqr', shrinkage='auto').fit(X[tr], Y[tr])
        aucs.append(roc_auc_score(Y[te], clf.decision_function(X[te])))
    return np.mean(aucs), np.std(aucs)

Xe, Ye, Te = build(eeg, eeg_feat, 1.0, 0.0)
Xv, Yv, Tv = build(veh, veh_feat, 1.0, 0.0)
print('n epochs:', len(Ye))

m, s = cv(Xe, Ye, Te, block=True)
print('EEG pre-stim, causal, block CV     AUC %.3f +/- %.3f' % (m, s))
m, s = cv(Xe, Ye, Te, block=False)
print('EEG pre-stim, causal, random CV    AUC %.3f +/- %.3f' % (m, s))
m, s = cv(Xv, Yv, Tv, block=True)
print('Vehicle only pre-stim, block CV    AUC %.3f +/- %.3f' % (m, s))
