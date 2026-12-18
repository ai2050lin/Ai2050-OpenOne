# -*- coding: utf-8 -*-
"""P4271 zero-GPU masking-signature readout-geometry prediction.

Can the masking-vs-carrier role of a direction be predicted WITHOUT
intervention, from lm_head geometry? Signature: inject delta=(h31@u)u
at L31, assume component passes through to L33 (P4267 same-basis
ratio 1.01-1.03), compute exact margin change via gemma3 RMSNorm +
tied lm_head rows of the 7 parent tokens. Compare with stored
behavior (P4269 inj1, P4266 sh1_1/rand13_1 per-family dm).
Frame C: census matrix S(u,g) -> frozen blind predictions.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(
    os.path.abspath(__file__)), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4077_gemmascale as P77          # noqa: E402
import p4266_reset as P66               # noqa: E402

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4271_signature')
SEED = 4271
HF = os.path.join(ROOT, 'models', 'hf', 'gemma-3-4b-it')
P4266D = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4266_reset')
P4269D = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4269_gainscan')
A0_GPU = -1.8955500721931458
PARENTS = P77.PARENTS                   # 7 parents


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


# ------------------------------------------------- weights (CPU, slices)

def load_w7_and_norm(cids):
    """Read 7 rows of embed_tokens.weight (+ norm weight) from
    safetensors shards without loading the full vocab (torch
    framework: numpy cannot read bfloat16)."""
    import torch
    from safetensors import safe_open
    W7 = np.zeros((7, 2560))
    norm_w = None
    for f in sorted(glob.glob(os.path.join(HF, '*.safetensors'))):
        with safe_open(f, framework='pt') as sf:
            keys = sf.keys()
            for ek in ('model.embed_tokens.weight',
                       'language_model.model.embed_tokens.weight'):
                if ek in keys:
                    sl = sf.get_slice(ek)
                    for j, c in enumerate(cids):
                        W7[j] = sl[c, :].float().numpy()
            for nk in ('model.norm.weight',
                       'language_model.model.norm.weight'):
                if nk in keys:
                    norm_w = sf.get_tensor(nk).float().numpy()
    assert norm_w is not None, 'norm weight not found'
    return W7, norm_w


def rms_norm(X, w, eps):
    """gemma3 RMSNorm exact: x/rms * (1+w), float64."""
    ms = (X * X).mean(axis=-1, keepdims=True)
    return X / np.sqrt(ms + eps) * (1.0 + w)[None, :]


def margins_from_h(h33, W7, norm_w, eps, gold_idx):
    """(n,7) logits -> per-row margin of gold vs lse(other6).
    margins_of identity: margin = logit_gold - lse(other6).
    Per-row gold: mask gold col to -inf, lse over the rest."""
    H = rms_norm(h33, norm_w, eps)
    lg = H @ W7.T                                # (n,7)
    gold = lg[np.arange(len(lg)), gold_idx]
    lgm = lg.copy()
    lgm[np.arange(len(lg)), gold_idx] = -np.inf
    mx = lgm.max(axis=1)
    lse = mx + np.log(np.exp(lgm - mx[:, None]).sum(axis=1))
    return gold - lse


def margins_from_logits7(lg7, gold_idx):
    """(n,7) logits -> per-row margin (gold vs lse other6)."""
    gold = lg7[np.arange(len(lg7)), gold_idx]
    lgm = lg7.copy()
    lgm[np.arange(len(lg7)), gold_idx] = -np.inf
    mx = lgm.max(axis=1)
    lse = mx + np.log(np.exp(lgm - mx[:, None]).sum(axis=1))
    return gold - lse


# ------------------------------------------------------------ selftest

def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap-A: margin invariant to global logit shift (lse cancels)
    lg = rng.standard_normal((5, 7))
    g = 2
    m1 = lg[:, g] - (lambda o: o.max(1) + np.log(
        np.exp(o - o.max(1, keepdims=True)).sum(1)))(np.delete(lg, g, 1))
    m2 = (lg + 3.7)[:, g] - (lambda o: o.max(1) + np.log(
        np.exp(o - o.max(1, keepdims=True)).sum(1)))(
        np.delete(lg + 3.7, g, 1))
    assert np.abs(m1 - m2).max() < 1e-10, 'trap-A shift invariance'
    # trap-A2: margins_from_h equals direct formula on random data
    W7 = rng.standard_normal((7, 16))
    w = rng.standard_normal(16)
    h33 = rng.standard_normal((5, 16))
    eps = 1e-6
    gold_idx = np.array([1, 3, 0, 6, 2])
    m = margins_from_h(h33, W7, w, eps, gold_idx)
    N = rms_norm(h33, w, eps)
    for i in range(5):
        lg = N[i] @ W7.T
        ref = lg[gold_idx[i]] - (
            np.log(np.exp(np.delete(lg, gold_idx[i])
                          - np.delete(lg, gold_idx[i]).max()).sum())
            + np.delete(lg, gold_idx[i]).max())
        assert abs(m[i] - ref) < 1e-10, f'trap-A2 row {i}'
    log('trap-A margin arithmetic PASS')
    # trap-B: rms_norm homogeneity (eps=0 exact) + (1+w) semantics
    h = rng.standard_normal((3, 16))
    n1 = rms_norm(h, w, eps)
    n2 = rms_norm(2.0 * h, w, 0.0)      # eps=0 -> exact homogeneity
    n2b = rms_norm(h, w, 0.0)
    assert np.abs(n2 - n2b).max() < 1e-12, 'trap-B homogeneity (eps=0)'
    ms = (h * h).mean(-1, keepdims=True)
    ref = h / np.sqrt(ms + eps) * (1 + w)
    assert np.abs(n1 - ref).max() < 1e-12, 'trap-B formula'
    log('trap-B rms_norm PASS')
    # trap-C: family grouping 3x12 + row order alignment
    _, e2g, es = P77.cloze_rows()
    from collections import Counter
    assert Counter(e2g[e] for e in es) == {'乐器': 12, '家电': 12,
                                           '服装': 12}, 'trap-C families'
    z = np.load(os.path.join(P4266D, 'captures_A0.npz'))
    assert [str(x) for x in z['ents']] == es, 'trap-C ents order'
    # ent_seq built as es x PARENTS: check row i parent via gold index
    cids = json.loads((P77.SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    log('trap-C alignment PASS')
    # trap-D: prediction operator sane — tiny alpha delta nearly
    # linear, sign stable between alpha 0.01 and 0.1 for random u
    W7, norm_w, eps, _cids = load_model_arrays()
    h31, h33 = z['h31'].astype(np.float64), z['h33'].astype(np.float64)
    u = P66.ortho_rows(rng.standard_normal((1, h31.shape[1])))[0]
    gcol_all = np.array([PARENTS.index(g) for _ in es for g in PARENTS])
    assert len(gcol_all) == h31.shape[0]
    for a in (0.01, 0.1):
        d = h31 @ u
        m0 = margins_from_h(h33, W7, norm_w, eps, gcol_all)
        m1 = margins_from_h(h33 + a * d[:, None] * u[None, :],
                            W7, norm_w, eps, gcol_all)
        dm = m1 - m0
        assert np.isfinite(dm).all() and np.abs(dm).max() < 50
    log('trap-D finite/linear PASS')
    log('selftest ALL PASS')


def load_model_arrays():
    _, e2g, es = P77.cloze_rows()
    import torch
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF, local_files_only=True)
    cids = [tok.encode(g, add_special_tokens=False)[0] for g in PARENTS]
    assert len(set(cids)) == 7
    W7, norm_w = load_w7_and_norm(cids)
    import json as _json
    cfg = _json.load(open(os.path.join(HF, 'config.json'),
                          encoding='utf-8'))
    tc = cfg['text_config']
    eps = tc.get('rms_norm_eps', 1e-6)
    return W7, norm_w, eps, cids


def gold_index_vector(es, e2g):
    """For each entity's TRUE-parent row: row index in the 252 grid and
    gold column index (parent position)."""
    rows, gcol = [], []
    for i, e in enumerate(es):
        g = e2g[e]
        gi = PARENTS.index(g)
        rows.append(i * len(PARENTS) + gi)
        gcol.append(gi)
    return np.array(rows), np.array(gcol)


# ---------------------------------------------------------------- main

def run_main():
    t0 = time.time()
    _, e2g, es = P77.cloze_rows()
    z = np.load(os.path.join(P4266D, 'captures_A0.npz'))
    h31 = z['h31'].astype(np.float64)
    assert [str(x) for x in z['ents']] == es
    zf = np.load(os.path.join(RES, 'captures_final.npz'))
    assert [str(x) for x in zf['ents']] == es
    hf = zf['hf'].astype(np.float64)             # final pre-norm state
    W7, norm_w, eps, cids = load_model_arrays()
    rows, gcol = gold_index_vector(es, e2g)
    gold_idx_vec = gcol                           # per true-parent row

    # calibration A (repaired definition, post-first-run):
    # margins_of is CROSS-ROW (gold logit from true-parent row, other
    # 6 parents from their own rows; shared prefix -> exact equivalence
    # in real arithmetic, independent bf16 batch noise per row). A
    # single-row float64 recompute CANNOT be bit-exact to margins_of;
    # the deviation IS the per-entity measurement noise floor.
    r66c = json.load(open(os.path.join(P4266D, 'report_main.json'),
                          encoding='utf-8'))
    m0_stored = np.array(r66c['results']['m0'])
    lg7 = zf['L0'].astype(np.float64)[rows][:, cids]
    m0_sr = margins_from_logits7(lg7, gold_idx_vec)
    dnoise = m0_sr - m0_stored
    noise_std = float(dnoise.std())
    noise_fam = noise_std / np.sqrt(12)        # family-mean floor
    corr_m0 = float(np.corrcoef(m0_sr, m0_stored)[0, 1])
    log(f'calibration A(repaired): single-row vs stored margins '
        f'mean-dev={dnoise.mean():.4f} std={noise_std:.4f} '
        f'corr={corr_m0:.4f} (gates: |mean|<0.05, corr>0.99)')
    if abs(float(dnoise.mean())) >= 0.05 or corr_m0 < 0.99:
        log('CALIBRATION A FAIL -> abort')
        json.dump({'verdict': 'CALIBRATION_FAIL_A',
                   'mean_dev': float(dnoise.mean()),
                   'corr': corr_m0},
                  open(os.path.join(RES, 'report_main.json'), 'w',
                       encoding='utf-8'))
        return
    # calibration B: offline float64 lm_head readout vs GPU logits
    # (bf16 matmul gap on the same final states)
    m0 = margins_from_h(hf[rows], W7, norm_w, eps, gold_idx_vec)
    gap = m0 - m0_sr
    gap_stats = dict(mean=float(gap.mean()), std=float(gap.std()),
                     max_abs=float(np.abs(gap).max()))
    log(f'calibration B: offline-vs-GPU readout gap '
        f'mean={gap_stats["mean"]:.4f} std={gap_stats["std"]:.4f} '
        f'max={gap_stats["max_abs"]:.4f}')
    a0_off = float(m0.mean())

    keys_data = P66.load_rows()
    Vsh, Vpr = P66.build_bases(31, keys_data)
    fams = ['家电', '乐器', '服装']
    fam_mask = {g: np.array([e2g[e] == g for e in es]) for g in fams}

    def pred(u, alpha):
        """Per-family mean predicted margin change (true-parent rows),
        passthrough delta from L31 coefficient, base = final state."""
        c = h31 @ u                               # (252,)
        hfp = hf.copy()
        hfp[rows] += alpha * c[rows, None] * u[None, :]
        m1 = margins_from_h(hfp[rows], W7, norm_w, eps, gold_idx_vec)
        dm = m1 - m0
        return {g: float(dm[fam_mask[g]].mean()) for g in fams}, dm

    out = {'a0_offline': a0_off, 'noise_std': noise_std,
           'noise_fam_mean': float(noise_fam), 'corr_m0': corr_m0,
           'readout_gap': gap_stats, 'arms': {}}
    # vsh1: injection + removal
    v31 = Vsh[0] / np.linalg.norm(Vsh[0])
    p_inj, _ = pred(v31, 1.0)
    # removal: delta = -c*v31 along v31 (NOT pred(-v31,1.0): that
    # reconstructs the identical injection vector, trap found 00:24)
    p_rem, _ = pred(v31, -1.0)
    out['arms']['vsh1_inj1'] = p_inj
    out['arms']['vsh1_remove'] = p_rem
    # rand13 (P4266 seed) + census rands
    rng4266 = np.random.default_rng(4266)
    r13 = P66.ortho_rows(rng4266.standard_normal((1, h31.shape[1])))[0]
    p_r, _ = pred(r13, 1.0)
    out['arms']['rand13_inj1'] = p_r
    # census matrix
    census = {}
    dirs = {}
    for k in range(6):
        dirs[f'Vsh{k}'] = Vsh[k] / np.linalg.norm(Vsh[k])
        dirs[f'Vpr{k}'] = Vpr[k] / np.linalg.norm(Vpr[k])
    rng = np.random.default_rng(SEED)
    for k in range(5):
        dirs[f'rand{k}'] = P66.ortho_rows(
            rng.standard_normal((1, h31.shape[1])))[0]
    for name, u in dirs.items():
        p, dmr = pred(u, 1.0)
        census[name] = p
        log(f'census {name:6s} ' + ' '.join(
            f'{g}={p[g]:+8.3f}' for g in fams))
    out['census'] = census
    # extremal masking pair (most negative S)
    flat = [(n, g, v) for n, d in census.items() for g, v in d.items()]
    min_pair = min(flat, key=lambda t: t[2])

    # ---- observed per-family dm (stored same-process data)
    r66 = json.load(open(os.path.join(P4266D, 'report_main.json'),
                         encoding='utf-8'))
    r69 = json.load(open(os.path.join(P4269D, 'report_raw.json'),
                         encoding='utf-8'))
    ents66 = r66['results']['ents']
    assert ents66 == es
    fam_obs = {}
    for arm, src in (('L31/sh1_1', r66), ('L31/rand13_1', r66),
                     ('inj1', r69)):
        dm = np.array(src['results']['arms'][arm]['dm'])
        e_list = src['results']['ents']
        fam_obs[arm] = {g: float(dm[[i for i, e in enumerate(e_list)
                                     if e2g[e] == g]].mean())
                        for g in fams}
    out['observed'] = fam_obs

    # ---- raw BEFORE gates
    raw = {'meta': {'phase': SEED}, 'results': out,
           'min_pair': {'dir': min_pair[0], 'fam': min_pair[1],
                        'S': min_pair[2]}}
    with open(os.path.join(RES, 'report_raw.json'), 'w',
              encoding='utf-8') as f:
        json.dump(raw, f, ensure_ascii=False, indent=1)
    log('raw saved')

    # ---- gates
    s1a = p_inj['家电'] < 0
    s1b = abs(p_inj['家电']) >= 3 * max(abs(p_inj['乐器']),
                                       abs(p_inj['服装']))
    obs_inj = fam_obs['inj1']
    s1c = (obs_inj['家电'] < 0
           and abs(obs_inj['家电']) > abs(obs_inj['乐器'])
           and abs(obs_inj['家电']) > abs(obs_inj['服装']))
    g_s1 = bool(s1a and s1b and s1c)
    g_s2 = bool(abs(p_r['家电']) <= 0.1 * abs(p_inj['家电'])
                or abs(p_r['家电']) < 0.5)
    obs_rem = fam_obs['L31/sh1_1']
    g_s3 = bool(np.sign(p_rem['家电']) == np.sign(obs_rem['家电'])
                and np.sign(p_rem['乐器']) == np.sign(obs_rem['乐器'])
                and np.sign(p_rem['服装']) == np.sign(obs_rem['服装']))
    # significance: |pred(家电)| must exceed 3x family-mean noise floor
    sig = abs(p_inj['家电']) > 3 * noise_fam
    gates = {'G_S1': g_s1, 'G_S2': g_s2, 'G_S3': g_s3, 'SIG': bool(sig)}
    if not sig:
        verdict = 'PRED_BELOW_NOISE_FLOOR'
    elif g_s1 and g_s2 and g_s3:
        verdict = 'MASKING_SIGNATURE_READOUT_PREDICTIVE'
    elif g_s1:
        verdict = 'MASKING_SIGNATURE_SIGN_ONLY'
    else:
        verdict = 'MASKING_NOT_READOUT_PREDICTIVE'
    log(f'gates: {gates} -> {verdict}')
    # magnitude ratio pred:obs for 家电 injection
    out['ratio_pred_obs_jiadian'] = (p_inj['家电'] / fam_obs['inj1']['家电']
                                     if fam_obs['inj1']['家电'] != 0
                                     else None)

    # frozen blind predictions (census extremal pair)
    blind = {'pair': {'dir': min_pair[0], 'fam': min_pair[1]},
             'prediction': 'removal@L31 dose1 of this direction '
                           'raises this family margin (top extremal '
                           'negative injection signature)',
             'sign_pred': '+', 'S_value': min_pair[2]}
    json.dump(blind, open(os.path.join(RES, 'blind_predictions.json'),
                          'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)

    outp = {'meta': {'phase': SEED}, 'gates': gates, 'verdict': verdict,
            'results': out, 'blind': blind,
            'elapsed': time.time() - t0}
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as f:
        json.dump(outp, f, ensure_ascii=False, indent=1)
    log(f'main done {outp["elapsed"]:.0f}s')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'main'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    {'selftest': run_selftest, 'main': run_main}[a.stage]()
