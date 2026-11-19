import glob, numpy as np
from scipy.stats import wilcoxon
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict

z = lambda A: (A - A.mean(0)) / (A.std(0) + 1e-9)
def resid_auc(model, E, V, Y, g):
    aucs = []
    for tr, te in GroupKFold(5).split(E, Y, g):
        oof = cross_val_predict(model, V[tr], E[tr], cv=5)
        model.fit(V[tr], E[tr])
        clf = LDA(solver='lsqr', shrinkage='auto').fit(E[tr] - oof, Y[tr])
        aucs.append(roc_auc_score(Y[te], clf.decision_function(E[te] - model.predict(V[te]))))
    return np.mean(aucs)

R = []
for p in sorted(glob.glob('data/features/VP*.npz')):
    d = np.load(p)
    E = PCA(50, random_state=0).fit_transform(z(d['E'])); V = z(d['V']); Y = d['Y']
    g = np.argsort(np.argsort(d['T'])) * 5 // len(Y)
    r = resid_auc(Ridge(alpha=10.0), E, V, Y, g)
    t = resid_auc(ExtraTreesRegressor(n_estimators=100, min_samples_leaf=3, n_jobs=-1, random_state=0), E, V, Y, g)
    R.append((r, t)); print(p.split('/')[-1][:-4], 'ridge %.3f  trees %.3f' % (r, t), flush=True)
R = np.array(R)
print('\nMEAN over %d subjects (window -1.0..-0.5 s)' % len(R))
for j, nm in enumerate(['ridge residual', 'nonlinear residual']):
    a = R[:, j]
    print('%-20s mean %.3f  >0.5: %d/%d  Wilcoxon p=%.4f' %
          (nm, a.mean(), (a > 0.5).sum(), len(a), wilcoxon(a - 0.5, alternative='greater').pvalue))
