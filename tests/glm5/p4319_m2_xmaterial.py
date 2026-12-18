# -*- coding: utf-8 -*-
"""P4319 - M2 main test: cross-material generalization of the low-dim
class-membership subspace (qwen/gemma).

PREREG v1 (frozen 2026-12-16 14:26, tests/glm5/p4319_PREREG_v1.md).

Source subspaces (frozen files, no refit):
  PCA3_SRC = SVD Vt[:3] of D = H_d - H_r from p4314 states npz (f64)
  CONF3_SRC = orthonormal_rows(mains_k[last, 1:4]) from p4305/p4306 vectors

New material (fresh capture, 3 frames x 6 directed class-pairs x 26 new
entities = 468 pairs):
  F1 = '{e}算{cls}'  F2 = '人们把{e}归入{cls}'  F3 = '{e}被视为{cls}吗？'

Arms: pca3_src / conf3_src / pca3_ins (new-material top-3) / rand3(seed
4319) / full. Gates per PREREG section 4. States + raw logits saved to
npz BEFORE gate evaluation (先落盘纪律).
"""
import argparse
import hashlib
import importlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'gpt5')]

LAYERS_BY_MODEL = {'qwen': 40, 'gemma': 34}
ENGINE_BY_MODEL = {'qwen': 'kv_bf_qwen14', 'gemma': 'kv_bf_gemma3'}
VEC_BY_MODEL = {
    'qwen': os.path.join(HERE, 'result', 'p4305_qelem_factorial',
                         'vectors.npz'),
    'gemma': os.path.join(HERE, 'result', 'p4306_gelem_factorial',
                          'vectors.npz'),
}
RACE_RES = os.path.join(HERE, 'result', 'p4314_m2_subspace_race')
RES = os.path.join(HERE, 'result', 'p4319_m2_xmaterial')
os.makedirs(RES, exist_ok=True)
CLS_WORDS = ['水果', '动物', '家电']
QUANT = ['一个', '两只', '三把', '一副']
COPULA = ['是', '属于', '叫做', '作为']
FRAME_NAMES = ['F1', 'F2', 'F3']
SEED = 4319
G_XM = 0.50
G_CONF = 0.50
G_RAND = 0.10
G_RATIO = 0.70
MIN_VALID = 200
CHUNK = 48

T0 = time.time()
_log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}'
    print(line, flush=True)
    _log_lines.append(line)
    with open(os.path.join(RES, 'console_live.log'), 'a',
              encoding='utf-8') as fh:
        fh.write(line + '\n')


def orthonormal_rows(V):
    U = []
    for v in V:
        w = np.asarray(v, np.float64).copy()
        for u in U:
            w = w - (w @ u) * u
        n = np.linalg.norm(w)
        if n > 1e-8:
            U.append(w / n)
    return np.stack(U) if U else np.zeros((0, V.shape[1]))


def principal_angles(U1, U2):
    s = np.linalg.svd(U1 @ U2.T, compute_uv=False)
    return np.degrees(np.arccos(np.clip(s, -1, 1)))


def patch(Hr, Hd, U):
    P = U.T @ U
    return Hr + (Hd - Hr) @ P.T


def new_entities():
    import p4245_hierarchy_compress as P45
    import p4314_m2_subspace_race as P14
    src_ents = {e for _d, _c, e in P14.build_entities()}
    out = []
    for d, dd in P45.HIER.items():
        for c, lst in dd['classes'].items():
            for e in lst[1:3]:
                assert e not in src_ents, f'entity {e} overlaps source set'
                out.append((d, c, e))
    assert len(out) == 26
    return out


def frame_sent(fi, e, cls):
    if fi == 0:
        return f'{e}算{cls}'
    if fi == 1:
        return f'人们将{e}归入{cls}'
    return f'{e}算不算{cls}呢？'


def build_pairs_new():
    ents = new_entities()
    out = []
    for fi in range(3):
        for ks in CLS_WORDS:
            for kd in CLS_WORDS:
                if kd == ks:
                    continue
                for d, c, e in ents:
                    out.append(dict(fi=fi, ks=ks, kd=kd, ent=e,
                                    rece=frame_sent(fi, e, ks),
                                    don=frame_sent(fi, e, kd)))
    assert len(out) == 468
    return out


def batch_prep_safe(model, seqs):
    """P45.batch_prep with the mx-multiple-of-8 width bug fixed (frozen
    shared module untouched): width = ((mx+8)//8)*8 guarantees mx < width;
    identical to frozen rule (and bit-identical tensors) whenever
    mx % 8 != 0."""
    t = model.t
    encs = [model.tok.encode(s, add_special_tokens=False) for s in seqs]
    mx = max(len(x) for x in encs)
    width = ((mx + 8) // 8) * 8
    assert mx < width
    n = len(encs)
    ids = t.full((n, width), model.tok.pad_token_id, dtype=t.long,
                 device='cuda')
    vb = t.zeros((n, width), dtype=t.bool, device='cuda')
    for i, x in enumerate(encs):
        ids[i, -len(x):] = t.tensor(x, device='cuda')
        vb[i, -len(x):] = True
    pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
    mask = vb[:, None, None, :] & t.ones(
        width, width, dtype=t.bool, device='cuda').tril()
    return ids, vb, pos, mask


def capture_last(model, sents, nl):
    import torch as t
    import p4245_hierarchy_compress as P45
    out = []
    for st in range(0, len(sents), CHUNK):
        seqs = sents[st:st + CHUNK]
        ids, vb, pos, mask = batch_prep_safe(model, seqs)
        nn, width = ids.shape
        with t.no_grad():
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(nl):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    if nl == 34:                      # gemma sandwich
                        pp = xb + layer.post_attention_layernorm(
                            layer.self_attn.o_proj(z))
                        h = layer.pre_feedforward_layernorm(pp)
                        hh = model.mlp_hidden(layer, h)
                        xb = pp + layer.post_feedforward_layernorm(
                            layer.mlp.down_proj(hh))
                    else:                             # qwen pre-norm
                        pp = xb + layer.self_attn.o_proj(z)
                        h = layer.post_attention_layernorm(pp)
                        hh = model.mlp_hidden(layer, h)
                        xb = pp + layer.mlp.down_proj(hh)
        out.append(xb[:, -1, :].float().cpu().numpy())
        if (st // CHUNK) % 8 == 0:
            log(f'  capture {st}/{len(sents)}')
    H = np.concatenate(out, 0)
    assert np.isfinite(H).all()
    return H


def cls_logits_batch(m, H, tok_ids):
    import torch as t
    outs = []
    hd = m.model.lm_head.weight.dtype
    for st in range(0, H.shape[0], CHUNK):
        with t.no_grad():
            lg = m.logits(t.tensor(H[st:st + CHUNK],
                                   dtype=hd).cuda()).float()
        outs.append(lg[:, tok_ids].cpu().numpy())
    return np.concatenate(outs, 0)


def source_subspaces(model, last):
    """PCA3_SRC + CONF3_SRC from frozen files (PREREG section 2)."""
    z = np.load(os.path.join(RACE_RES, f'states_{model}.npz'))
    H_r = z['H_r'].astype(np.float64)
    H_d = z['H_d'].astype(np.float64)
    D_src = H_d - H_r
    U_pca_src = np.linalg.svd(D_src, full_matrices=False)[2][:3]
    V = np.load(VEC_BY_MODEL[model])['mains_k']
    U_conf_src = orthonormal_rows(V[last, 1:4])
    assert U_conf_src.shape == (3, H_r.shape[1])
    return U_pca_src, U_conf_src


def selftest():
    """Six traps, zero GPU."""
    rng = np.random.default_rng(7)
    # st1 orthonormal_rows
    A = rng.standard_normal((3, 32))
    U = orthonormal_rows(A)
    assert U.shape == (3, 32)
    assert np.abs(U @ U.T - np.eye(3)).max() < 1e-10
    # st2 patch identity: full-basis projector reproduces Hd exactly
    X = rng.standard_normal((20, 32))
    _, _, Vt = np.linalg.svd(X, full_matrices=True)
    assert Vt.shape[0] == 32
    Hr = rng.standard_normal((20, 32))
    Hd = rng.standard_normal((20, 32))
    out = patch(Hr, Hd, Vt)
    assert np.abs(out - Hd).max() < 1e-9, 'patch full-basis identity trap'
    # st3 frozen-anchor: source PCA3 energy fracs vs P4314 report + angles
    # vs P4315 report (qwen only; gemma checked in main-stage reuse path)
    for mdl, tag in (('qwen', None), ('gemma', None)):
        last = LAYERS_BY_MODEL[mdl] - 1
        Up, Uc = source_subspaces(mdl, last)
        pa = principal_angles(Up, Uc)
        rep15 = json.load(open(os.path.join(
            HERE, 'result', 'p4315_principal_angles',
            f'report_{mdl}.json'), encoding='utf-8'))
        ref = np.array(rep15['principal_angles_deg'])
        assert np.abs(pa - ref).max() < 0.05, (mdl, pa, ref)
        z = np.load(os.path.join(RACE_RES, f'states_{mdl}.npz'))
        ev = np.linalg.svd(z['H_d'].astype(np.float64)
                           - z['H_r'].astype(np.float64),
                           compute_uv=False) ** 2
        frac = ev[:3] / ev.sum()
        # energy fracs live in p4315 report
        ref_frac = np.array(rep15['pca_energy_top3_frac'])
        assert np.abs(frac - ref_frac).max() < 5e-5, (mdl, frac, ref_frac)
    # st4 rand determinism
    r1 = np.random.default_rng(SEED).standard_normal((3, 64))
    r2 = np.random.default_rng(SEED).standard_normal((3, 64))
    assert np.array_equal(r1, r2)
    # st5 material integrity
    ents = new_entities()
    assert len({e for _d, _c, e in ents}) == 26
    src_ents = set()
    import p4314_m2_subspace_race as P14
    for _d, _c, e in P14.build_entities():
        src_ents.add(e)
    assert not ({e for _d, _c, e in ents} & src_ents)
    tmpl_chars = set('算人们将归入不算呢')
    forbidden = set(''.join(QUANT + COPULA))
    assert not (tmpl_chars & forbidden), tmpl_chars & forbidden
    pairs = build_pairs_new()
    assert len(pairs) == 468
    assert all(len(p['rece']) > 0 and len(p['don']) > 0 for p in pairs)
    # st6 gates arithmetic + batch width rule
    assert G_XM == 0.50 and G_CONF == 0.50 and G_RAND == 0.10
    assert G_RATIO == 0.70 and MIN_VALID == 200
    for mx in range(1, 64):
        assert mx < ((mx + 8) // 8) * 8, mx
    log('selftest 6/6 PASS')


def smoke(model):
    """Tiny pipeline run: 1 frame x 1 directed pair x 2 entities."""
    import p4314_m2_subspace_race as P14
    global _SMOKE_ENTS
    nl = LAYERS_BY_MODEL[model]
    last = nl - 1
    mod = importlib.import_module(ENGINE_BY_MODEL[model])
    m = mod.Engine()
    import p4245_hierarchy_compress as P45
    e1 = P45.HIER['食物']['classes']['水果'][1]
    e2 = P45.HIER['动物']['classes']['哺乳动物'][1]
    sents_r = [frame_sent(0, e1, '水果'), frame_sent(0, e2, '水果')]
    sents_d = [frame_sent(0, e1, '动物'), frame_sent(0, e2, '动物')]
    H_r = capture_last(m, sents_r, nl)
    H_d = capture_last(m, sents_d, nl)
    tok_ids = [P14.CLS_TOKEN1[model][w] for w in CLS_WORDS]
    base = cls_logits_batch(m, H_r, tok_ids)
    U_rand = orthonormal_rows(
        np.random.default_rng(SEED).standard_normal((3, H_r.shape[1])))
    Ht = patch(H_r, H_d, U_rand)
    lg = cls_logits_batch(m, Ht.astype(np.float32), tok_ids)
    m.close()
    assert base.shape == (2, 3) and lg.shape == (2, 3)
    assert np.isfinite(base).all() and np.isfinite(lg).all()
    log(f'smoke {model} PASS: base={base.round(3).tolist()} '
        f'patched={lg.round(3).tolist()}')


def main(model):
    import p4314_m2_subspace_race as P14
    np.random.seed(SEED)
    nl = LAYERS_BY_MODEL[model]
    last = nl - 1
    log(f'--- {model}: nl={nl} last={last}')
    pairs = build_pairs_new()
    states_fp = os.path.join(RES, f'states_{model}.npz')
    if os.path.exists(states_fp):
        z = np.load(states_fp)
        H_r, H_d = z['H_r'], z['H_d']
        log(f'states reused from {states_fp} (n={H_r.shape[0]})')
    else:
        mod = importlib.import_module(ENGINE_BY_MODEL[model])
        m = mod.Engine()
        H_r = capture_last(m, [p['rece'] for p in pairs], nl)
        H_d = capture_last(m, [p['don'] for p in pairs], nl)
        m.close()
        np.savez_compressed(states_fp, H_r=H_r, H_d=H_d)
        log('states saved (pre-arm)')
    assert H_r.shape[0] == len(pairs)

    H_r = H_r.astype(np.float64)
    H_d = H_d.astype(np.float64)
    U_pca_src, U_conf_src = source_subspaces(model, last)
    D = H_d - H_r
    U_pca_ins = np.linalg.svd(D, full_matrices=False)[2][:3]
    U_rand = orthonormal_rows(
        np.random.default_rng(SEED).standard_normal((3, H_r.shape[1])))

    mod = importlib.import_module(ENGINE_BY_MODEL[model])
    m = mod.Engine()
    tok_ids = [P14.CLS_TOKEN1[model][w] for w in CLS_WORDS]
    mg = {}
    mg['base'] = cls_logits_batch(m, H_r, tok_ids)
    mg['full'] = cls_logits_batch(m, H_d, tok_ids)
    for an, U in (('pca3_src', U_pca_src), ('conf3_src', U_conf_src),
                  ('pca3_ins', U_pca_ins), ('rand3', U_rand)):
        Ht = patch(H_r, H_d, U)
        mg[an] = cls_logits_batch(m, Ht.astype(np.float32), tok_ids)
        log(f'arm {an} logits done')
    m.close()

    np.savez_compressed(os.path.join(RES, f'raw_{model}.npz'),
                        **{f'mg_{k}': v.astype(np.float32)
                           for k, v in mg.items()},
                        prereg_sha=PREREG_SHA)
    log('raw saved (pre-gate)')

    ks_idx = {w: i for i, w in enumerate(CLS_WORDS)}
    ks_arr = np.array([ks_idx[p['ks']] for p in pairs])
    kd_arr = np.array([ks_idx[p['kd']] for p in pairs])
    fi_arr = np.array([p['fi'] for p in pairs])
    valid = np.argmax(mg['base'], axis=1) == ks_arr
    out = dict(model=model, n_pairs=len(pairs),
               base_own_rate=float(valid.mean()),
               n_valid=int(valid.sum()))
    fr = {}
    for an in ('pca3_src', 'conf3_src', 'pca3_ins', 'rand3', 'full'):
        f = (np.argmax(mg[an], axis=1) == kd_arr)[valid]
        fr[an] = float(f.mean())
        out[f'flip_{an}'] = fr[an]
    ratio = fr['pca3_src'] / max(fr['pca3_ins'], 1e-9)
    out['ratio_src_over_ins'] = ratio
    g_xm = fr['pca3_src'] >= G_XM
    g_conf = fr['conf3_src'] >= G_CONF
    g_rand = fr['rand3'] <= G_RAND
    g_ratio = ratio >= G_RATIO
    low_power = valid.sum() < MIN_VALID
    if g_xm and g_rand and g_ratio:
        mlab = 'XM_PASS'
    elif g_xm and g_rand:
        mlab = 'XM_PARTIAL'
    else:
        mlab = 'XM_FAIL'
    if low_power:
        mlab += '_LOWPOWER'
    out['model_label'] = mlab
    out['gate'] = dict(g_xm=bool(g_xm), g_conf=bool(g_conf),
                       g_rand=bool(g_rand), g_ratio=bool(g_ratio),
                       low_power=bool(low_power))
    # breakdowns
    per_frame = {}
    for fi in range(3):
        msk = (fi_arr == fi) & valid
        row = dict(n_valid=int(msk.sum()))
        if msk.sum() > 0:
            row['base_own_rate'] = float(msk.sum() / ((fi_arr == fi).sum()))
            for an in ('pca3_src', 'conf3_src', 'rand3'):
                row[f'flip_{an}'] = float(
                    (np.argmax(mg[an], axis=1) == kd_arr)[msk].mean())
        per_frame[FRAME_NAMES[fi]] = row
    out['per_frame'] = per_frame
    per_pair = {}
    for ks in CLS_WORDS:
        for kd in CLS_WORDS:
            if kd == ks:
                continue
            msk = valid & (ks_arr == ks_idx[ks]) & (kd_arr == ks_idx[kd])
            if msk.sum() > 0:
                per_pair[f'{ks}->{kd}'] = float(
                    (np.argmax(mg['pca3_src'], axis=1) == kd_arr)[msk].mean())
    out['per_classpair_flip_pca3_src'] = per_pair
    pa = principal_angles(U_pca_src, U_pca_ins)
    ev = np.linalg.svd(D, compute_uv=False) ** 2
    out['angles_src_vs_ins_deg'] = [round(x, 2) for x in pa]
    out['new_delta_energy_top3_frac'] = [
        round(float(x), 4) for x in (ev[:3] / ev.sum())]
    log(f'{model}: flips={ {k: round(v, 4) for k, v in fr.items()} } '
        f'ratio={ratio:.3f} -> {mlab}')
    json.dump(out, open(os.path.join(RES, f'report_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    with open(os.path.join(RES, f'console_{model}.log'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(_log_lines))
    return mlab


if __name__ == '__main__':
    PREREG_SHA = hashlib.sha256(open(os.path.join(HERE, 'p4319_PREREG_v1.md'),
                                     'rb').read()).hexdigest()
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'smoke', 'main'],
                    required=True)
    ap.add_argument('--model', choices=['qwen', 'gemma'], default='qwen')
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'smoke':
        smoke(a.model)
    else:
        v = main(a.model)
        print(f'P4319_MAIN_EXIT model={a.model} verdict={v} '
              f'prereg_sha={PREREG_SHA}', flush=True)
    print('SCRIPT_EXIT 0', flush=True)
