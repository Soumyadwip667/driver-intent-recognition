import glob, h5py, numpy as np
from scipy.signal import butter, lfilter
from scipy.stats import wilcoxon
from sklearn.linear_model import Ridge
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
import multi_subject_lib as L

FRONT = ['Fp1', 'Fp2', 'AF3', 'AF4', 'F7', 'F8']

def rich(veh, i0, i1):
    w = veh[:, i0:i1]
    bm = np.concatenate([b.mean(1) for b in np.array_split(w, 10, axis=1)])
    tt = np.arange(w.shape[1]) - w.shape[1] / 2
    return np.concatenate([bm, (w * tt).sum(1) / (tt ** 2).sum(), w.std(1)])

def load(path):
    f = h5py.File(path, 'r'); x = f['cnt/x']
    names = [''.join(chr(c) for c in f[r[0]][:].ravel()) for r in f['cnt/clab'][:]]
    excl = set(['EOGv', 'EOGh', 'EMGf'] + L.VEH)
    idx = [i for i, n in enumerate(names) if n not in excl]
    enames = [names[i] for i in idx]
    b, a = butter(4, [0.5 / 100, 45 / 100], btype='band')
    eeg = lfilter(b, a, x[idx, :].astype(float), axis=1)
    eog = np.stack([np.asarray(x[names.index(v), :], dtype=float) for v in ['EOGv', 'EOGh']])
    eog = lfilter(b, a, eog, axis=1)
    veh = np.stack([np.asarray(x[names.index(v), :], dtype=float) for v in L.VEH])
    mrk = f['mrk']
    cls = [''.join(chr(c) for c in f[r[0]][:].ravel()) for r in mrk['className'][:]]
    return eeg, eog, veh, enames, cls, mrk['y'][:].argmax(axis=1), mrk['time'][:].ravel()

def cv_res(E, C, Y, g):
    aucs = []
    for tr, te in GroupKFold(5).split(E, Y, g):
        mu, sd = C[tr].mean(0), C[tr].std(0) + 1e-9
        Cz = (C - mu) / sd
        reg = Ridge(alpha=10.0).fit(Cz[tr], E[tr])
        clf = LDA(solver='lsqr', shrinkage='auto').fit(E[tr] - reg.predict(Cz[tr]), Y[tr])
        aucs.append(roc_auc_score(Y[te], clf.decision_function(E[te] - reg.predict(Cz[te]))))
    return np.mean(aucs)

def run(path):
    eeg, eog, veh, enames, cls, y, t = load(path)
    keep = [i for i, n in enumerate(enames) if n not in FRONT]
    out = []
    for t0, t1 in L.WINDOWS:
        E, Ek, Cv, Co, Y, T = [], [], [], [], [], []
        for lab, c in [(1, 'car_brake'), (0, 'car_normal')]:
            for ms in t[y == cls.index(c)]:
                m = ms / 1000 * L.fs
                i0, i1 = int(m + t0 * L.fs), int(m + t1 * L.fs)
                if i0 < 0 or i1 > eeg.shape[1]: continue
                E.append(eeg[:, i0:i1][:, ::10].ravel())
                Ek.append(eeg[keep, i0:i1][:, ::10].ravel())
                Cv.append(rich(veh, i0, i1))
                Co.append(eog[:, i0:i1][:, ::10].ravel())
                Y.append(lab); T.append(ms)
        E, Ek, Cv, Co, Y, T = map(np.array, (E, Ek, Cv, Co, Y, T))
        g = np.argsort(np.argsort(T)) * 5 // len(T)
        Cb = np.hstack([Cv, Co])
        out.append((cv_res(E, Cv, Y, g), cv_res(E, Cb, Y, g), cv_res(Ek, Cb, Y, g)))
    return out

allr = []
for p in sorted(glob.glob('data/raw/bbci/VP*.mat')):
    r = run(p); allr.append(r)
    print(p.split('/')[-1], ' | '.join('A %.2f B %.2f C %.2f' % x for x in r), flush=True)
A = np.array(allr)
print('\nMEAN over %d subjects' % len(A))
for k, (t0, t1) in enumerate(L.WINDOWS):
    for j, nm in enumerate(['A rich-vehicle', 'B +EOG', 'C +EOG, no frontal']):
        r = A[:, k, j]
        print('%.1f..%.1f s  %-20s mean %.3f  >0.5: %2d/%d  Wilcoxon p=%.4f' %
              (t0, t1, nm, r.mean(), (r > 0.5).sum(), len(r),
               wilcoxon(r - 0.5, alternative='greater').pvalue))
