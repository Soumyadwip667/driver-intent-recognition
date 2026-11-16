import h5py, numpy as np
from scipy.signal import butter, filtfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

f = h5py.File('data/raw/bbci/VPae.mat', 'r')
x = f['cnt/x']
names = [''.join(chr(c) for c in f[r[0]][:].ravel()) for r in f['cnt/clab'][:]]
fs = 200.0
eeg_idx = [i for i, n in enumerate(names) if n not in
           ('EOGv','EOGh','EMGf','lead_gas','lead_brake','dist_to_lead','wheel_X','wheel_Y','gas','brake')]
b, a = butter(4, [0.5/(fs/2), 45/(fs/2)], btype='band')
eeg = filtfilt(b, a, x[eeg_idx, :].astype(float), axis=1)

mrk = f['mrk']
cls = [''.join(chr(c) for c in f[r[0]][:].ravel()) for r in mrk['className'][:]]
y = mrk['y'][:].argmax(axis=1)
t = mrk['time'][:].ravel()

pre, post = int(1.0*fs), int(0.2*fs)
def epoch(ms):
    i = int(ms/1000*fs)
    return eeg[:, i-pre:i+post] if i-pre >= 0 and i+post <= eeg.shape[1] else None

X, Y = [], []
for lab, cname in [(1, 'car_brake'), (0, 'car_normal')]:
    for ms in t[y == cls.index(cname)]:
        e = epoch(ms)
        if e is None: continue
        X.append(e[:, ::10].ravel()); Y.append(lab)
X, Y = np.array(X), np.array(Y)
print('epochs:', X.shape, 'targets:', Y.sum(), 'nontargets:', (Y == 0).sum())

aucs = []
for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, Y):
    clf = LDA(solver='lsqr', shrinkage='auto').fit(X[tr], Y[tr])
    aucs.append(roc_auc_score(Y[te], clf.decision_function(X[te])))
print('5-fold AUC (within-subject, epoch-level): %.3f +/- %.3f' % (np.mean(aucs), np.std(aucs)))
