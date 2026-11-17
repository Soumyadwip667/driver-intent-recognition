import glob, numpy as np
from scipy.stats import wilcoxon
from sklearn.linear_model import Ridge
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
import multi_subject_lib as L

def rich(veh, i0, i1):
    w = veh[:, i0:i1]
    bins = np.array_split(w, 10, axis=1)
    bm = np.concatenate([b.mean(1) for b in bins])
    tt = np.arange(w.shape[1]) - w.shape[1] / 2
    slope = (w * tt).sum(1) / (tt ** 2).sum()
    return np.concatenate([bm, slope, w.std(1)])

def run(path):
    eeg, veh, cls, y, t = L.load(path)
    res = []
    for t0, t1 in L.WINDOWS:
        E, Vs, Vr, Y, T = [], [], [], [], []
        for lab, c in [(1, 'car_brake'), (0, 'car_normal')]:
            for ms in t[y == cls.index(c)]:
                m = ms / 1000 * L.fs
                i0, i1 = int(m + t0 * L.fs), int(m + t1 * L.fs)
                if i0 < 0 or i1 > eeg.shape[1]: continue
                E.append(eeg[:, i0:i1][:, ::10].ravel())
                Vs.append(np.concatenate([veh[:, i0:i1].mean(1), veh[:, i0:i1].std(1)]))
                Vr.append(rich(veh, i0, i1)); Y.append(lab); T.append(ms)
        E, Vs, Vr, Y, T = map(np.array, (E, Vs, Vr, Y, T))
        g = np.argsort(np.argsort(T)) * 5 // len(T)
        res.append((L.cv_resid(E, Vs, Y, g), L.cv_resid(E, Vr, Y, g)))
    return res

allr = []
for p in sorted(glob.glob('data/raw/bbci/VP*.mat')):
    r = run(p); allr.append(r)
    print(p.split('/')[-1], ' | '.join('old %.2f rich %.2f' % x for x in r), flush=True)
A = np.array(allr)
print('\nMEAN over %d subjects' % len(A))
for k, (t0, t1) in enumerate(L.WINDOWS):
    rich_r = A[:, k, 1]
    print('%.1f..%.1f s: old %.3f  rich %.3f  rich>0.5: %d/%d  Wilcoxon p=%.4f' %
          (t0, t1, A[:, k, 0].mean(), rich_r.mean(), (rich_r > 0.5).sum(), len(rich_r),
           wilcoxon(rich_r - 0.5, alternative='greater').pvalue))
