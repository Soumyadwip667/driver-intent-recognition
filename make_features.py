import glob, os, numpy as np
import multi_subject_lib as L

def rich(veh, i0, i1):
    w = veh[:, i0:i1]
    bm = np.concatenate([b.mean(1) for b in np.array_split(w, 10, axis=1)])
    tt = np.arange(w.shape[1]) - w.shape[1] / 2
    return np.concatenate([bm, (w * tt).sum(1) / (tt ** 2).sum(), w.std(1)])

os.makedirs('data/features', exist_ok=True)
for p in sorted(glob.glob('data/raw/bbci/VP*.mat')):
    eeg, veh, cls, y, t = L.load(p)
    E, V, Y, T = [], [], [], []
    for lab, c in [(1, 'car_brake'), (0, 'car_normal')]:
        for ms in t[y == cls.index(c)]:
            m = ms / 1000 * L.fs
            i0, i1 = int(m - 1.0 * L.fs), int(m - 0.5 * L.fs)
            if i0 < 0 or i1 > eeg.shape[1]: continue
            E.append(eeg[:, i0:i1][:, ::10].ravel())
            V.append(rich(veh, i0, i1)); Y.append(lab); T.append(ms)
    name = os.path.basename(p).replace('.mat', '')
    np.savez('data/features/%s.npz' % name, E=np.array(E), V=np.array(V), Y=np.array(Y), T=np.array(T))
    print(name, len(Y), 'epochs', flush=True)
