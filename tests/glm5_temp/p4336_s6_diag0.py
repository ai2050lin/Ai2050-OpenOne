# P4336 前置诊断（零 GPU）——S6 退化帧定位：材料缺陷还是真实语义效应？
# 从 P4331 冻结 raw/states 直接剖析，不采新数据。
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GLM5 = os.path.join(os.path.dirname(HERE), 'glm5')
sys.path[:0] = [GLM5, os.path.join(os.path.dirname(GLM5), 'gpt5')]

import numpy as np  # noqa: E402

import p4319_m2_xmaterial as P19  # noqa: E402
import p4314_m2_subspace_race as P14  # noqa: E402

RES = os.path.join(GLM5, 'result', 'p4331_suffix_grid')
FR = ['S3', 'S4', 'S5', 'S6', 'S7', 'S8']
S6I = 3
CLS = P19.CLS_WORDS
ents = P19.new_entities()

# rebuild row metadata (verbatim P4331.build_rows order)
rows6 = []
for ks in CLS:
    for kd in CLS:
        if kd == ks:
            continue
        for _d, _c, e in ents:
            rows6.append((ks, kd, e))
assert len(rows6) == 156
ks_arr = np.array([CLS.index(r[0]) for r in rows6])
kd_arr = np.array([CLS.index(r[1]) for r in rows6])

z = np.load(os.path.join(RES, 'raw_qwen.npz'))
Hr = np.load(os.path.join(RES, 'states_qwen.npz'))
sl6 = slice(S6I * 156, (S6I + 1) * 156)
mg = z['mg_base'][sl6]
self6 = z['mg_self_S6']
Hr6 = Hr['Hr_S6'].astype(np.float64)
Hd6 = Hr['Hd_S6'].astype(np.float64)

valid = np.argmax(mg, axis=1) == ks_arr
print('valid', valid.sum(), '/156')
print('\n[1] invalid rows: argmax class distribution (0..3 =', CLS, ')')
inv = np.argmax(mg, axis=1)[~valid]
import collections
print('  ', collections.Counter(inv.tolist()))
print('    kd of invalid rows:', collections.Counter(kd_arr[~valid].tolist()))
print('    ks of invalid rows:', collections.Counter(ks_arr[~valid].tolist()))

print('\n[2] base logit margins (ks logit - top other class logit), valid vs invalid')
srt = np.sort(mg, axis=1)
marg = mg[np.arange(156), ks_arr] - srt[:, -2]
print(f'  valid rows   margin mean={marg[valid].mean():.3f} min={marg[valid].min():.3f}')
print(f'  invalid rows margin mean={marg[~valid].mean():.3f} max={marg[~valid].max():.3f}')

print('\n[3] delta structure S6 vs other frames (qwen)')
zq = np.load(os.path.join(RES, 'states_qwen.npz'))
for nm in FR:
    hr = zq[f'Hr_{nm}'].astype(np.float64)
    hd = zq[f'Hd_{nm}'].astype(np.float64)
    d = hd - hr
    nrm = np.linalg.norm(d, axis=1)
    hrn = np.linalg.norm(hr, axis=1)
    print(f'  {nm}: |delta| med={np.median(nrm):.2f} '
          f'q25={np.percentile(nrm,25):.2f} q75={np.percentile(nrm,75):.2f} '
          f'|Hr| med={np.median(hrn):.1f} ratio med={np.median(nrm/hrn):.4f}')

print('\n[4] S6 delta by ks class (valid vs invalid rows)')
d6 = Hd6 - Hr6
n6 = np.linalg.norm(d6, axis=1)
for ci, w in enumerate(CLS):
    msk = ks_arr == ci
    print(f'  ks={w}: n={msk.sum()} nv={valid[msk].sum()} '
          f'|delta| med={np.median(n6[msk]):.2f}')

print('\n[5] self arm on S6: flip among valid, and per-ks breakdown')
selfpred = np.argmax(self6, axis=1)
flip = (selfpred == kd_arr)[valid]
print(f'  flip_self={flip.mean():.4f}')
print('  self argmax distribution (all rows):',
      collections.Counter(selfpred.tolist()))
# among invalid rows, does self arm move them to kd?
print('  invalid rows self->kd rate:',
      f'{(selfpred[~valid] == kd_arr[~valid]).mean():.4f}')

print('\n[6] are invalid rows ent-structured? (first 12 invalid rows)')
idx = np.where(~valid)[0][:12]
for i in idx:
    print(f'    {rows6[i]}  pred={CLS[np.argmax(mg[i])]}')
