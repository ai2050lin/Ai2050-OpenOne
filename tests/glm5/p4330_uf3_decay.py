# P4330 — U_F3 供体衰减量化（PREREG v1, 2026-12-16 16:45 冻结）
# H2 类词中置最弱：剂量不足 / 轴替换 / 对齐几何 / 未解释？
# A 逐行分解（零 GPU） B 剂量匹配臂+逐轴臂（GPU 小）。
import argparse
import hashlib
import importlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'gpt5')]

import numpy as np  # noqa: E402

import p4319_m2_xmaterial as P19  # noqa: E402
import p4322_f3_subspace as P22   # noqa: E402

RES = os.path.join(HERE, 'result', 'p4330_uf3_decay')
P27_RES = os.path.join(HERE, 'result', 'p4327_blind5')
LAYERS_BY_MODEL = P19.LAYERS_BY_MODEL
ENGINE_BY_MODEL = P19.ENGINE_BY_MODEL
CLS_WORDS = P19.CLS_WORDS
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4330_PREREG_v1.md'), 'rb').read()).hexdigest()
os.makedirs(RES, exist_ok=True)
SEED = 4330
G_DOSE = 0.50
AXIS_RATIO = 0.8
FRAMES = ['H1', 'H2', 'H3', 'H4', 'H5']
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def load_frozen(model):
    z = np.load(os.path.join(P27_RES, f'states_{model}.npz'))
    Hr = {nm: z[f'Hr_{nm}'].astype(np.float64) for nm in FRAMES}
    Hd = {nm: z[f'Hd_{nm}'].astype(np.float64) for nm in FRAMES}
    r = np.load(os.path.join(P27_RES, f'raw_{model}.npz'))
    mg = {k[3:]: r[k] for k in r.files if k.startswith('mg_')}
    U_f3 = np.load(os.path.join(P22.RES, f'raw_{model}.npz'))['U_F3']\
        .astype(np.float64)
    return Hr, Hd, mg, U_f3


def ks_kd_arrays():
    ents = P19.new_entities()
    out = []
    for ks in CLS_WORDS:
        for kd in CLS_WORDS:
            if kd == ks:
                continue
            for _d, _c, e in ents:
                out.append((ks, kd, e))
    assert len(out) == 156
    ks_idx = {w: i for i, w in enumerate(CLS_WORDS)}
    ks_arr = np.array([ks_idx[a] for a, _b, _e in out])
    kd_arr = np.array([ks_idx[b] for _a, b, _e in out])
    # flat over 5 frames: all frames share the same row pattern
    ks_flat = np.tile(ks_arr, len(FRAMES))
    kd_flat = np.tile(kd_arr, len(FRAMES))
    return ks_arr, kd_arr, ks_flat, kd_flat, ks_idx


def stage_a(model):
    """Zero-GPU per-row decomposition from frozen states + raw margins."""
    log(f'--- stage A {model} (zero GPU)')
    Hr, Hd, mg, U_f3 = load_frozen(model)
    ks_arr, kd_arr, ks_flat, kd_flat, _ = ks_kd_arrays()
    base = mg['base']
    f3 = mg['f3']
    valid = np.argmax(base, axis=1) == ks_flat
    out = dict(model=model, prereg_sha=PREREG_SHA, frames={})
    flat_D = np.concatenate([Hd[nm] - Hr[nm] for nm in FRAMES])
    proj = flat_D @ U_f3.T                       # (780, 3)
    dose = np.linalg.norm(proj, axis=1)
    inside = dose / (np.linalg.norm(flat_D, axis=1) + 1e-12)
    flips = (np.argmax(f3, axis=1) == kd_flat)
    margins = base[np.arange(len(base)), kd_flat] - \
        base[np.arange(len(base)), ks_flat]
    corr_table = {}
    for fi, nm in enumerate(FRAMES):
        sl = slice(fi * 156, (fi + 1) * 156)
        m = valid[sl]
        fr = float(flips[sl][m].mean())
        # point-biserial correlations among valid rows
        def pbc(x):
            y = flips[sl][m].astype(np.float64)
            if y.std() == 0 or x.std() == 0:
                return 0.0
            return float(np.corrcoef(x, y)[0, 1])
        row = dict(
            flip_f3=round(fr, 4), n_valid=int(m.sum()),
            dose_mean=round(float(dose[sl][m].mean()), 3),
            inside_frac_mean=round(float(inside[sl][m].mean()), 4),
            margin_mean=round(float(margins[sl][m].mean()), 3),
            corr_dose=round(pbc(dose[sl][m]), 3),
            corr_inside=round(pbc(inside[sl][m]), 3),
            corr_margin=round(pbc(margins[sl][m]), 3))
        out['frames'][nm] = row
        log(f'  {nm}: flip={fr:.3f} dose={row["dose_mean"]:.2f} '
            f'inside={row["inside_frac_mean"]:.3f} '
            f'corr(dose)={row["corr_dose"]}')
    json.dump(out, open(os.path.join(RES, f'stageA_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    log('stage A saved')
    return out


def stage_b(model):
    """GPU arms: dose-matched + per-axis injections."""
    log(f'--- stage B {model}')
    import p4314_m2_subspace_race as P14
    Hr, Hd, mg, U_f3 = load_frozen(model)
    ks_arr, kd_arr, ks_flat, kd_flat, ks_idx = ks_kd_arrays()

    nl = LAYERS_BY_MODEL[model]
    last = nl - 1
    valid = np.argmax(mg['base'], axis=1) == ks_flat
    # dose target = H1 median dose
    D_all = np.concatenate([Hd[nm] - Hr[nm] for nm in FRAMES])
    proj_all = D_all @ U_f3.T
    dose_all = np.linalg.norm(proj_all, axis=1)
    dose_h1 = float(np.median(dose_all[:156][valid[:156]]))
    log(f'dose target (H1 median among valid) = {dose_h1:.3f}')

    arms = {}
    subsets = {'u1': [0], 'u2': [1], 'u3': [2],
               'u1u2': [0, 1], 'u1u3': [0, 2], 'u2u3': [1, 2]}
    mod = importlib.import_module(ENGINE_BY_MODEL[model])
    m = mod.Engine()
    tok_ids = [P14.CLS_TOKEN1[model][w] for w in CLS_WORDS]
    flat_r = np.concatenate([Hr[nm] for nm in FRAMES])
    flat_d = np.concatenate([Hd[nm] for nm in FRAMES])
    P_f3 = U_f3.T @ U_f3

    def run_arm(Ht):
        return P19.cls_logits_batch(m, Ht.astype(np.float32), tok_ids)

    # f3 (reproduce) and dose-matched
    proj = (flat_d - flat_r) @ P_f3.T
    Ht = flat_r + proj
    arms['f3'] = run_arm(Ht)
    scale = np.where(dose_all > 1e-12,
                     dose_h1 / np.maximum(dose_all, 1e-12), 0.0)[:, None]
    arms['f3_dm'] = run_arm(flat_r + proj * scale)
    for name, cols in subsets.items():
        U = P19.orthonormal_rows(U_f3[cols])
        P = U.T @ U
        arms[name] = run_arm(flat_r + (flat_d - flat_r) @ P.T)
        log(f'arm {name} done')
    m.close()

    np.savez_compressed(os.path.join(RES, f'rawB_{model}.npz'),
                        **{f'mgB_{k}': v.astype(np.float32)
                           for k, v in arms.items()},
                        prereg_sha=PREREG_SHA)
    # verdict
    per_frame = {}
    for nm_i, nm in enumerate(FRAMES):
        sl = slice(nm_i * 156, (nm_i + 1) * 156)
        msk = valid[sl]
        row = {}
        for an in ('f3', 'f3_dm') + tuple(subsets):
            row[an] = round(float(
                (np.argmax(arms[an][sl], axis=1) == kd_flat[sl])[msk].mean()), 4)
        per_frame[nm] = row
        log(f'  {nm}: ' + ' '.join(f'{k}={v}' for k, v in row.items()))
    h2 = per_frame['H2']
    full_h2 = h2['f3']
    best_single = max(h2['u1'], h2['u2'], h2['u3'])
    best_pair = max(h2['u1u2'], h2['u1u3'], h2['u2u3'])
    if h2['f3_dm'] >= G_DOSE:
        verdict = 'DECAY_DOSE'
    elif max(best_single, best_pair) >= AXIS_RATIO * max(full_h2, 1e-9):
        verdict = 'DECAY_AXIS'
    else:
        verdict = 'DECAY_GEOM'
    out = dict(model=model, verdict=verdict, prereg_sha=PREREG_SHA,
               dose_target=round(dose_h1, 3), gate=dict(
                   G_DOSE=G_DOSE, AXIS_RATIO=AXIS_RATIO),
               h2_full=full_h2, h2_best_single=best_single,
               h2_best_pair=best_pair, per_frame=per_frame)
    json.dump(out, open(os.path.join(RES, f'report_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'VERDICT {model} = {verdict}')
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'a', 'b'])
    ap.add_argument('--model', default='qwen', choices=['qwen', 'gemma'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        ks_arr, kd_arr, ks_flat, kd_flat, _ = ks_kd_arrays()
        assert len(ks_arr) == 156
        assert (ks_arr != kd_arr).all()
        assert G_DOSE == 0.50 and AXIS_RATIO == 0.8
        assert FRAMES == ['H1', 'H2', 'H3', 'H4', 'H5']
        for mdl in ('qwen', 'gemma'):
            Hr, Hd, mg, U_f3 = load_frozen(mdl)
            assert U_f3.shape == (3, Hr['H1'].shape[1])
            assert {f'self_{nm}' for nm in FRAMES} <= set(mg.keys())
            # frozen reproduction: f3 arm flips == P4327 report
            valid = np.argmax(mg['base'], axis=1) == ks_flat
            fr = float((np.argmax(mg['f3'], axis=1) == kd_flat)[valid].mean())
            rep = json.load(open(os.path.join(
                P27_RES, f'report_{mdl}.json'), encoding='utf-8'))
            ref = None
            for k, v in rep['table'].items():
                pass
            # report stores per-frame; pooled value reconstruct from table
            pooled = []
            n = []
            for nm in FRAMES:
                row = rep['table'][nm]
                pooled.append(row['flip_f3'] * row['n_valid'])
                n.append(row['n_valid'])
            ref = sum(pooled) / sum(n)
            assert abs(fr - ref) < 5e-4, (mdl, fr, ref)
        log('selftest PASS (frozen reproduction ok)')
    elif a.stage == 'a':
        stage_a(a.model)
    else:
        stage_b(a.model)
    print('SCRIPT_EXIT=0', flush=True)
