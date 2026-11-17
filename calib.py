import glob, numpy as np
from scipy.stats import wilcoxon
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

z = lambda A: (A - A.mean(0)) / (A.std(0) + 1e-9)
subs = []
for p in sorted(glob.glob('data/features/VP*.npz')):
    d = np.load(p); o = np.argsort(d['T'])
    subs.append((p.split('/')[-1][:-4], z(d['E'])[o], z(d['V'])[o], d['Y'][o]))
n = len(subs)
TEST_FROM, REP = 200, 10

def fit_score(Etr, Vtr, Ytr, Ete, Vte):
    reg = Ridge(alpha=10.0).fit(Vtr, Etr)
    clf = LDA(solver='lsqr', shrinkage='auto').fit(Etr - reg.predict(Vtr), Ytr)
    return clf.decision_function(Ete - reg.predict(Vte))

MS = [0, 40, 100, 200]
pool, only = {m: [] for m in MS}, {m: [] for m in MS if m}
for k in range(n):
    name, E, V, Y = subs[k]
    Ete, Vte, Yte = E[TEST_FROM:], V[TEST_FROM:], Y[TEST_FROM:]
    Eo = np.vstack([subs[i][1] for i in range(n) if i != k])
    Vo = np.vstack([subs[i][2] for i in range(n) if i != k])
    Yo = np.concatenate([subs[i][3] for i in range(n) if i != k])
    for m in MS:
        if m == 0:
            Etr, Vtr, Ytr = Eo, Vo, Yo
        else:
            Etr = np.vstack([Eo] + [E[:m]] * REP); Vtr = np.vstack([Vo] + [V[:m]] * REP)
            Ytr = np.concatenate([Yo] + [Y[:m]] * REP)
        pool[m].append(roc_auc_score(Yte, fit_score(Etr, Vtr, Ytr, Ete, Vte)))
        if m:
            only[m].append(roc_auc_score(Yte, fit_score(E[:m], V[:m], Y[:m], Ete, Vte)))
    print(name, ' '.join('pool%d %.2f' % (m, pool[m][-1]) for m in MS),
          '|', ' '.join('only%d %.2f' % (m, only[m][-1]) for m in only), flush=True)

print('\nVehicle-controlled EEG, tested on trials after the first %d' % TEST_FROM)
for label, d in [('pooled + new-person trials', pool), ('new-person trials only', only)]:
    for m, v in d.items():
        a = np.array(v)
        print('%-28s m=%3d  mean AUC %.3f  >0.5: %2d/%d  Wilcoxon p=%.4f' %
              (label, m, a.mean(), (a > 0.5).sum(), len(a), wilcoxon(a - 0.5, alternative='greater').pvalue))
