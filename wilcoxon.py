import re, numpy as np
from scipy.stats import wilcoxon

rows = []
for line in open('results_all_subjects.txt'):
    if line.startswith('VP'):
        rows.append([float(v) for v in re.findall(r'res (\d\.\d+)', line)])
R = np.array(rows)
print('subjects:', len(R))
for k, w in enumerate(['-2.0..-1.5', '-1.0..-0.5', '-0.5..0.0']):
    r = R[:, k]
    p = wilcoxon(r - 0.5, alternative='greater').pvalue
    print('%s s: mean %.3f  median %.3f  above 0.5: %d/%d  Wilcoxon p=%.4f' %
          (w, r.mean(), np.median(r), (r > 0.5).sum(), len(r), p))
