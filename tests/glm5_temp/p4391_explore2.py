import numpy as np
z = np.load('tests/glm5/result/p4387_push_delta/raw_qwen.npz')
r40 = np.load('tests/glm5/result/p4340_src_dm/raw_qwen.npz')
kd = r40['kd'].astype(int)
wrong = np.load('tests/glm5/result/p4374_wrongdonor_ctrl/raw_qwen.npz')['wrong'].astype(int)
dc = kd[wrong]
dc0 = (dc == 0)
print('== dc0 rows (content conflicts with BOTH endpoints) ==')
for g in (8, 4):
    dp = []
    dm = []
    for s in (1, 2, 3, 4):
        sp = z[f'{s}:sumP_g{g}_am'].astype(int)
        sm = z[f'{s}:sumM_g{g}_am'].astype(int)
        dp.append(round(float((sp[dc0] == 2).mean()), 3))
        dm.append(round(float((sm[dc0] == 1).mean()), 3))
    print(f'g{g}: sumP dirwin on dc0 =', dp, ' sumM dirwin on dc0 =', dm)
print()
print('== per-dc conflict dirwin (g8 pooled) ==')
dc4 = np.tile(dc, 4)
for g in (8, 4):
    for dcg, tag in ((0, 'dc0'), (1, 'dc1'), (2, 'dc2')):
        m = dc == dcg
        sp = np.concatenate([z[f'{s}:sumP_g{g}_am'].astype(int) for s in (1, 2, 3, 4)])
        sm = np.concatenate([z[f'{s}:sumM_g{g}_am'].astype(int) for s in (1, 2, 3, 4)])
        m4 = np.tile(m, 4)
        confP = m4 & (dc4 != 2)
        confM = m4 & (dc4 != 1)
        dp = float((sp[confP] == 2).mean()) if confP.any() else float('nan')
        dm = float((sm[confM] == 1).mean()) if confM.any() else float('nan')
        cp = float((sp[confP] == dc4[confP]).mean()) if confP.any() else float('nan')
        cm = float((sm[confM] == dc4[confM]).mean()) if confM.any() else float('nan')
        print(f'g{g} {tag}: sumP conf dir={dp:.3f} con={cp:.3f} | sumM conf dir={dm:.3f} con={cm:.3f}')
print()
print('== dc0-only paired diff: sumP dirwin - sumM dirwin (same rows) ==')
for g in (8, 4):
    sp = np.concatenate([z[f'{s}:sumP_g{g}_am'].astype(int) for s in (1, 2, 3, 4)])
    sm = np.concatenate([z[f'{s}:sumM_g{g}_am'].astype(int) for s in (1, 2, 3, 4)])
    m4 = np.tile(dc0, 4)
    dp = float((sp[m4] == 2).mean())
    dm = float((sm[m4] == 1).mean())
    print(f'g{g}: P={dp:.3f} M={dm:.3f} diff={dp - dm:+.3f}')
