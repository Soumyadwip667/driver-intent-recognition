import glob, numpy as np
from scipy.stats import wilcoxon
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import GroupKFold

z = lambda A: (A - A.mean(0)) / (A.std(0) + 1e-9)
subs = []
for p in sorted(glob.glob('data/features/VP*.npz')):
    d = np.load(p)
    subs.append((p.split('/')[-1][:-4], z(d['E']), z(d['V']), d['Y']))
n = len(subs)

def scores(Etr, Vtr, Ytr, Ete, Vte, mode):
    if mode == 'veh':
        Xtr, Xte = Vtr, Vte
    elif mode == 'eeg':
        Xtr, Xte = Etr, Ete
    else:
        reg = Ridge(alpha=10.0).fit(Vtr, Etr)
        Xtr, Xte = Etr - reg.predict(Vtr), Ete - reg.predict(Vte)
    clf = LDA(solver='lsqr', shrinkage='auto').fit(Xtr, Ytr)
    return clf.decision_function(Xte)

def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean())
               for b in range(bins) if (idx == b).any())

COV = [1.0, 0.8, 0.6, 0.4, 0.2]
store = {}
for mode in ['eeg', 'eeg_resid', 'veh']:
    P, Yall, aucs = [], [], []
    for k in range(n):
        tr = [i for i in range(n) if i != k]
        Etr = np.vstack([subs[i][1] for i in tr]); Vtr = np.vstack([subs[i][2] for i in tr])
        Ytr = np.concatenate([subs[i][3] for i in tr])
        G = np.concatenate([[i] * len(subs[i][3]) for i in tr])
        oof = np.zeros(len(Ytr))
        for a, b in GroupKFold(5).split(Etr, Ytr, G):
            oof[b] = scores(Etr[a], Vtr[a], Ytr[a], Etr[b], Vtr[b], mode)
        platt = LogisticRegression().fit(oof[:, None], Ytr)
        s = scores(Etr, Vtr, Ytr, subs[k][1], subs[k][2], mode)
        P.append(platt.predict_proba(s[:, None])[:, 1]); Yall.append(subs[k][3])
        aucs.append(roc_auc_score(subs[k][3], s))
        print(mode, subs[k][0], 'AUC %.3f' % aucs[-1], flush=True)
    p, y = np.concatenate(P), np.concatenate(Yall)
    store[mode] = (p, y)
    a = np.array(aucs)
    conf = np.maximum(p, 1 - p); err = (p > 0.5) != y; order = np.argsort(-conf)
    rc = [err[order[:int(c * len(y))]].mean() for c in COV]
    print('\n== %s ==' % mode)
    print('per-subject AUC mean %.3f  >0.5: %d/%d  Wilcoxon p=%.4f' %
          (a.mean(), (a > 0.5).sum(), n, wilcoxon(a - 0.5, alternative='greater').pvalue))
    print('pooled AUC %.3f  ECE %.3f  Brier %.3f' % (roc_auc_score(y, p), ece(p, y), brier_score_loss(y, p)))
    print('error at coverage ' + '  '.join('%d%%: %.3f' % (c * 100, r) for c, r in zip(COV, rc)), '\n', flush=True)
np.savez('results_loso_probs.npz', **{m + '_p': store[m][0] for m in store}, **{m + '_y': store[m][1] for m in store})
