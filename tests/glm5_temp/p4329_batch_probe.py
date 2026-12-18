# gemma batch-composition probe: base final states at sweep group configs
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..', 'glm5'), HERE]
import numpy as np
import p4319_m2_xmaterial as P19
import p4329_layerloc as P29
import importlib

mod = importlib.import_module(P29.ENGINE_BY_MODEL['gemma'])
mod.RESIDENT = int(9.5 * 2**30)
m = mod.Engine()
nl = P29.LAYERS_BY_MODEL['gemma']
p19 = P19.build_pairs_new()
g0 = [p for p in p19 if p['fi'] == 0]
sents = [p['rece'] for p in g0][:48]
H_std = P19.capture_last(m, sents, nl)
hid = H_std.shape[1]
dz = np.zeros((nl, 48, hid), dtype=np.float32)
nrm = float(np.linalg.norm(H_std, axis=1).mean())
for group in (35, 12, 6, 3, 1):
    out_s = P29.arm_sweep(m, sents, nl, dz, group=group)
    base = out_s[-1]
    rel = float(np.abs(base - H_std).max() / nrm)
    # also: copies (a<34) zero-delta == base?
    dc = float(np.abs(out_s[:-1] - out_s[-1][None]).max())
    print(f'group={group}: base rel dev vs std={rel:.4f} '
          f'copy-vs-base dev={dc:.4f}', flush=True)
m.close()
print('PROBE_EXIT=0', flush=True)
