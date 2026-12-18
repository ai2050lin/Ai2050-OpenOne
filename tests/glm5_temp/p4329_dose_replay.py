# per-layer dose of projected deltas: ||D_L(frame) @ P_src(L).T|| curves
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..', 'glm5'), HERE]
import numpy as np

RES = os.path.join(HERE, '..', 'glm5', 'result', 'p4329_layerloc')
for mdl, nl in (('qwen', 40), ('gemma', 34)):
    z = {k: np.load(os.path.join(RES, f'{k}_{mdl}.npy'))
         for k in ('src_r', 'src_d', 'p19_r', 'p19_d')}
    U_src = np.load(os.path.join(RES, f'U_src_{mdl}.npy'))  # (nl,3,hid)
    curves = {}
    for fname, sl in (('g0', slice(0, 156)), ('g5', slice(312, 468))):
        Hr = z['p19_r'][:, sl].astype(np.float64)
        Hd = z['p19_d'][:, sl].astype(np.float64)
        dose = np.zeros(nl)
        raw = np.zeros(nl)
        for L in range(nl):
            D = Hd[L] - Hr[L]
            P = U_src[L].T @ U_src[L]
            proj = D @ P.T
            dose[L] = float(np.linalg.norm(proj, axis=1).mean())
            raw[L] = float(np.linalg.norm(D, axis=1).mean())
        curves[fname] = dict(dose_proj=[round(float(x), 2) for x in dose],
                             dose_raw=[round(float(x), 2) for x in raw])
        print(f'== {mdl} {fname}: proj dose per layer (every 4th):',
              [round(float(x), 1) for x in dose[::4]])
        print(f'   raw delta norm (every 4th):',
              [round(float(x), 1) for x in raw[::4]])
    np.savez(os.path.join(RES, f'dose_curves_{mdl}.npz'), **{
        f'{f}_{k}': np.array(v[k]) for f, v in curves.items() for k in v})
print('REPLAY_EXIT=0', flush=True)
