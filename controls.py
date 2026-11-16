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

def build(pre_s, post_s):
    X, Y = [], []
    for lab, cname in [(1, 'car_brake'), (0, 'car_normal')]:
        for ms in t[y == cls.index(cname)]:
            i = int(ms/1000*fs)
            i0, i1 = i - int(pre_s*fs), i + int(post_s*fs)
            if i0 < 0 or i1 > eeg.shape[1]: continue
            X.append(eeg[:, i0:i1][:, ::10].ravel()); Y.append(lab)
    return np.array(X), np.array(Y)

def cv_auc(X, Y, shuffle=False):
    rng = np.random.default_rng(0)
    if shuffle: Y = rng.permutation(Y)
    aucs = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, Y):
        clf = LDA(solver='lsqr', shrinkage='auto').fit(X[tr], Y[tr])
        aucs.append(roc_auc_score(Y[te], clf.decision_function(X[te])))
    return np.mean(aucs), np.std(aucs)

for name, pre_s, post_s, sh in [
    ('full window  -1.0 to +0.2 s', 1.0, 0.2, False),
    ('pre-stimulus -1.0 to 0 s   ', 1.0, 0.0, False),
    ('shuffled labels (baseline) ', 1.0, 0.2, True)]:
    X, Y = build(pre_s, post_s)
    m, s = cv_auc(X, Y, sh)
    print('%s  n=%d  AUC %.3f +/- %.3f' % (name, len(Y), m, s))
