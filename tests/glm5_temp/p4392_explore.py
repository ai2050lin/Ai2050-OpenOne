import numpy as np
z = np.load('tests/glm5/result/p4387_push_delta/raw_gemma.npz')
r40 = np.load('tests/glm5/result/p4340_src_dm/raw_gemma.npz')
kd = r40['kd'].astype(int)
ks = r40['ks'].astype(int)
wrong = np.load('tests/glm5/result/p4374_wrongdonor_ctrl/raw_gemma.npz')['wrong'].astype(int)
dc = kd[wrong]
EP_P, EP_M = 1, 0
print('dc uniq', np.bincount(dc, minlength=3).tolist())
STEPS = (1, 2, 3, 4)
print('== gemma sum arms per-ks landing (g8) ==')
for pre, ep in (('sumP', EP_P), ('sumM', EP_M)):
    for g in (8, 4):
        for grp, name in ((ks, 'ks'), (dc, 'dc')):
            for gv in (0, 1, 2):
                am = np.concatenate([z[f'{s}:{pre}_g{g}_am'].astype(int)
                                     for s in STEPS])
                m = np.tile(grp == gv, 4)
                land = np.bincount(am[m], minlength=3)
                print(f'{pre}_g{g} {name}={gv} n={int(m.sum())} landing={land.tolist()} '
                      f'dir={land[ep] / m.sum():.3f} con={land[gv] / m.sum():.3f}')
    print()
