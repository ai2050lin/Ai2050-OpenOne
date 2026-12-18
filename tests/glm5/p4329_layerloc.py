# P4329 — 句尾位置机制层级归因（PREREG v1, 2026-12-16 16:40 冻结）
# 律 2 v3.1 机制面：模型在哪一层感知「类词是否句尾」。
# A 几何曲线（每层 top3 子空间主角度） B LOO 类读出曲线 C 层内 patch+续算因果臂。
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
import p4314_m2_subspace_race as P14  # noqa: E402

LAYERS_BY_MODEL = P19.LAYERS_BY_MODEL
ENGINE_BY_MODEL = P19.ENGINE_BY_MODEL
CLS_WORDS = P19.CLS_WORDS
CHUNK = P19.CHUNK
RES = os.path.join(HERE, 'result', 'p4329_layerloc')
P24_RES = os.path.join(HERE, 'result', 'p4324_frame_map')
P15_RES = os.path.join(HERE, 'result', 'p4315_principal_angles')
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4329_PREREG_v1.md'), 'rb').read()).hexdigest()

G_FLIP_DEAD = 0.30      # L*_caus: flip < 0.30 sustained
G_ANG_SWITCH = 30.0     # L*_geom: top1 angle > 30 deg sustained
SUSTAIN = 3
TOL_CONCORD = 3         # |L*_geom - L*_caus| <= 3 layers
SEED = 4329


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def orthonormal_rows(V):
    U, S, Vt = np.linalg.svd(np.asarray(V, dtype=np.float64),
                             full_matrices=False)
    return U


def principal_angles(U1, U2):
    # cross-Gram (3x3): singular values = principal cosines (P19-correct).
    # NOTE: U1.T @ U2 (hid x hid) is WRONG here - its singular values are
    # [1,1,1,0...] for any orthonormal pair, masking all separation.
    s = np.linalg.svd(U1 @ U2.T, compute_uv=False)
    return np.degrees(np.arccos(np.clip(s, -1.0, 1.0)))


def first_sustained(mask):
    """First index where mask holds for SUSTAIN consecutive slots; -1 if none."""
    run = 0
    for i, v in enumerate(mask):
        run = run + 1 if v else 0
        if run >= SUSTAIN:
            return i - SUSTAIN + 1
    return -1


# ---------------- capture ----------------

def _block_step(model, nl, b, xb, ang, mask):
    """One transformer block, matching P19.capture_last code path exactly."""
    with model.block(b) as layer:
        q, k, v = model.qkv(layer, xb, ang)
        z = model.attention(layer, q, k, v, mask)
        z = z.reshape(xb.shape[0], xb.shape[1], -1)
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
    return xb


def capture_all(model, sents, nl):
    """All-layer last-column states f32, shape (nl, n, hid).

    Code path identical to P19.capture_last (batch_prep_safe, CHUNK, block
    loop) so the last-layer slice is bit-identical to frozen captures.
    """
    import torch as t
    import p4245_hierarchy_compress as P45
    hid = model.decoder.embed_tokens.weight.shape[1]
    per_layer = [np.zeros((len(sents), hid), dtype=np.float32)
                 for _ in range(nl)]
    done = 0
    t0 = time.time()
    for st in range(0, len(sents), CHUNK):
        seqs = sents[st:st + CHUNK]
        ids, vb, pos, mask = P19.batch_prep_safe(model, seqs)
        nn, width = ids.shape
        with t.no_grad():
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(nl):
                xb = _block_step(model, nl, b, xb, ang, mask)
                per_layer[b][st:st + nn] = xb[:, -1, :].float().cpu().numpy()
        done += nn
        if (st // CHUNK) % 4 == 0:
            el = time.time() - t0
            log(f'  capture_all {done}/{len(sents)} '
                f'({el:.0f}s elapsed)')
    for H in per_layer:
        assert np.isfinite(H).all()
    return np.stack(per_layer, 0)          # (nl, n, hid)


def patch_continue(model, sents, nl, L, delta_rows):
    """Forward to layer L, add delta_rows (f64, per-row, last column only,
    delta_rows=None => zero-delta sanity), continue L..nl, return final
    last-column states f32 (n, hid)."""
    import torch as t
    import p4245_hierarchy_compress as P45
    hid = model.decoder.embed_tokens.weight.shape[1]
    out = np.zeros((len(sents), hid), dtype=np.float32)
    for st in range(0, len(sents), CHUNK):
        seqs = sents[st:st + CHUNK]
        ids, vb, pos, mask = P19.batch_prep_safe(model, seqs)
        nn, width = ids.shape
        with t.no_grad():
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(L):
                xb = _block_step(model, nl, b, xb, ang, mask)
            if delta_rows is not None:
                d = t.tensor(delta_rows[st:st + nn].astype(np.float32),
                             dtype=xb.dtype).cuda()
                xb = xb.clone()
                xb[:, -1, :] = xb[:, -1, :].float() + d
                xb = xb.to(xb.dtype) if False else xb  # dtype kept
            for b in range(L, nl):
                xb = _block_step(model, nl, b, xb, ang, mask)
            out[st:st + nn] = xb[:, -1, :].float().cpu().numpy()
    assert np.isfinite(out).all()
    return out


def arm_sweep(m, sents, nl, deltas, group=None):
    """Batched all-layer arm sweep (PREREG v1.1).

    A = nl+1 copies per row; copy a<nl is patched at block a start
    (deltas[a] rows), copy nl stays unpatched (=base). Copies processed in
    groups of `group` per forward (batch = group*chunk rows; default = all
    copies at once). Returns final last-col states (nl+1, n, hid) f32.
    """
    import torch as t
    hid = m.decoder.embed_tokens.weight.shape[1]
    A = nl + 1
    group = group or A
    n = len(sents)
    out = np.zeros((A, n, hid), dtype=np.float32)
    for st in range(0, n, CHUNK):
        seqs = sents[st:st + CHUNK]
        ids, vb, pos, mask = P19.batch_prep_safe(m, seqs)
        nn = ids.shape[0]
        for gs in range(0, A, group):
            ge = min(gs + group, A)
            g = ge - gs
            ids_big = ids.repeat(g, 1)
            pos_big = pos.repeat(g, 1)
            mask_big = mask.repeat(g, 1, 1, 1)
            with t.no_grad():
                xb = m.decoder.embed_tokens(ids_big).cuda()
                ang = m.rope(xb, pos_big)
                for b in range(nl):
                    if gs <= b < ge:
                        sl = slice((b - gs) * nn, (b - gs + 1) * nn)
                        d = t.tensor(deltas[b, st:st + nn].astype(np.float32),
                                     dtype=xb.dtype).cuda()
                        xb[sl, -1, :] = xb[sl, -1, :].float() + d
                    xb = _block_step(m, nl, b, xb, ang, mask_big)
                lc = xb[:, -1, :].float().cpu().numpy().reshape(g, nn, -1)
            out[gs:ge, st:st + nn] = lc
        log(f'  sweep chunk {st}/{n} done')
    assert np.isfinite(out).all()
    return out


def cls_logits_batch(m, H, tok_ids):
    return P19.cls_logits_batch(m, H, tok_ids)


# ---------------- materials ----------------

def engine_with_resident(model):
    mod = importlib.import_module(ENGINE_BY_MODEL[model])
    gb = 10.0 if model == 'qwen' else 9.5
    mod.RESIDENT = int(gb * 2**30)
    log(f'engine RESIDENT -> {gb} GB')
    return mod.Engine()


def build_all():
    src = P14.build_pairs(P14.build_entities())
    assert len(src) == 1248
    p19 = P19.build_pairs_new()
    assert len(p19) == 468
    g0 = [p for p in p19 if p['fi'] == 0]
    g5 = [p for p in p19 if p['fi'] == 2]
    assert len(g0) == 156 and len(g5) == 156
    # frame/template char disjointness vs source quantifier+copula surface
    src_chars = set(''.join(P14.QUANT) + ''.join(P14.COPULA))
    tmpl_chars = set('算不算呢？')
    assert not (tmpl_chars & src_chars), tmpl_chars & src_chars
    return src, g0, g5


# ---------------- stages ----------------

def selftest():
    log('--- selftest (zero GPU)')
    src, g0, g5 = build_all()
    log(f'st1 materials OK src={len(src)} g0={len(g0)} g5={len(g5)}')
    # st2 geometry traps
    U = orthonormal_rows(np.eye(5)[:, :3])
    assert np.abs(U.T @ U - np.eye(3)).max() < 1e-12
    assert principal_angles(U, U)[0] < 1e-10
    rng = np.random.default_rng(SEED)
    X = rng.standard_normal((40, 16))
    Ua = np.linalg.svd(X, full_matrices=False)[2][:3]
    assert np.abs(principal_angles(Ua, Ua)[:2] - 0).max() < 1e-8
    # mixed-angle trap (catches U1.T@U2 formula bug: returns [0,0] always)
    e = np.zeros((2, 16))
    e[0, 0] = 1
    e[1, 1] = 1
    f = np.zeros((2, 16))
    f[0, 0] = np.cos(np.pi / 4)
    f[0, 2] = np.sin(np.pi / 4)      # f1 = (e1+e3)/sqrt2 -> 45 deg to e1
    f[1, 1] = 1                      # f2 = e2 -> 0 deg
    pa_t = principal_angles(e, f)
    assert np.abs(pa_t[0] - 0) < 1e-8 and np.abs(pa_t[1] - 45) < 1e-8, pa_t
    log('st2 geometry traps OK')
    # st3 first_sustained semantics
    assert first_sustained([False, True, True, True, False]) == 1
    assert first_sustained([True, False, True, True, True]) == 2
    assert first_sustained([True, True, False]) == -1
    log('st3 sustained-window OK')
    # st4 gates arithmetic
    assert G_FLIP_DEAD == 0.30 and G_ANG_SWITCH == 30.0
    assert SUSTAIN == 3 and TOL_CONCORD == 3
    log('st4 gates OK')
    # st5 frozen anchor inputs exist
    for mdl in ('qwen', 'gemma'):
        assert os.path.exists(os.path.join(
            P24_RES, f'states_{mdl}.npz')), 'P4324 states missing'
        assert os.path.exists(os.path.join(
            P15_RES, f'report_{mdl}.json')), 'P4315 report missing'
    log('st5 frozen anchor files OK')
    log('selftest ALL PASS')


def smoke(model):
    log(f'--- smoke {model}')
    nl = LAYERS_BY_MODEL[model]
    m = engine_with_resident(model)
    ents = P19.new_entities()
    e1, e2 = ents[0][2], ents[1][2]
    sents = [f'{e1}算水果', f'{e2}算动物', f'{e1}算不算水果呢？']
    Hall = capture_all(m, sents, nl)
    assert Hall.shape == (nl, 3, m.decoder.embed_tokens.weight.shape[1])
    Lmid = nl // 2
    cont0 = patch_continue(m, sents, nl, Lmid, None)
    dev = np.abs(cont0 - Hall[-1]).max()
    assert dev == 0.0, f'zero-delta continuation mismatch {dev}'
    d = np.zeros((3, Hall.shape[2]), dtype=np.float64)
    contp = patch_continue(m, sents, nl, Lmid, d)
    assert np.abs(contp - Hall[-1]).max() == 0.0
    # sweep self-check: zero deltas -> every copy == base copy (bit)
    dz = np.zeros((nl, 3, Hall.shape[2]), dtype=np.float32)
    m.close()
    m2 = engine_with_resident(model)
    out_s = arm_sweep(m2, sents, nl, dz)
    devs = np.abs(out_s[:-1] - out_s[-1][None]).max()
    assert devs == 0.0, f'sweep zero-delta self-check failed: {devs}'
    log(f'smoke OK: continuation bit-equal at L={Lmid}; sweep zero-delta '
        f'self-check bit-equal across {nl} copies')
    m2.close()


def main(model):
    import p4245_hierarchy_compress as P45  # noqa: F401 (batch_prep_safe dep)
    np.random.seed(SEED)
    nl = LAYERS_BY_MODEL[model]
    last = nl - 1
    log(f'--- main {model}: nl={nl}')
    src, g0, g5 = build_all()
    frames = {'g0': g0, 'g5': g5}

    os.makedirs(RES, exist_ok=True)
    fp = {k: os.path.join(RES, f'{k}_{model}.npy')
          for k in ('src_r', 'src_d', 'p19_r', 'p19_d')}
    p19_rows = P19.build_pairs_new()
    sets = {'src_r': [p['rece'] for p in src],
            'src_d': [p['don'] for p in src],
            'p19_r': [p['rece'] for p in p19_rows],
            'p19_d': [p['don'] for p in p19_rows]}
    z = {}
    for k in fp:
        if os.path.exists(fp[k]):
            z[k] = np.load(fp[k])
            log(f'{k} reused from disk n={z[k].shape[1]}')
    missing = [k for k in sets if k not in z]
    if missing:
        m = engine_with_resident(model)
        for k in missing:
            log(f'capture {k} n={len(sets[k])}')
            z[k] = capture_all(m, sets[k], nl)
            np.save(fp[k], z[k])           # uncompressed: speed over size
            log(f'  saved {fp[k]} ({z[k].nbytes/1e6:.0f} MB)')
        m.close()
    # derive per-frame slices from the 468-row capture (fi-major order)
    z['g0_r'] = z['p19_r'][:, 0:156].copy()
    z['g0_d'] = z['p19_d'][:, 0:156].copy()
    z['g5_r'] = z['p19_r'][:, 312:468].copy()
    z['g5_d'] = z['p19_d'][:, 312:468].copy()
    log('--- anchors')
    # A1: p19 468-row capture == P4319 frozen states (bit, same chunking)
    z19 = np.load(os.path.join(P19.RES, f'states_{model}.npz'))
    for k, key in (('p19_r', 'H_r'), ('p19_d', 'H_d')):
        dev = np.abs(z[k][last] - z19[key]).max()
        assert dev == 0.0, f'A1 anchor failed {k} vs {key}: {dev}'
    z24 = np.load(os.path.join(P24_RES, f'states_{model}.npz'))
    for k, key in (('g0_r', 'Hr_G0'), ('g0_d', 'Hd_G0'),
                   ('g5_r', 'Hr_G5'), ('g5_d', 'Hd_G5')):
        dev = np.abs(z[k][last] - z24[key]).max()
        assert dev == 0.0, f'A1b anchor failed {k} vs {key}: {dev}'
    log('A1 bit anchor OK (p19 capture == P4319 states == P4324 slices)')
    # A2: src last-layer top3 energy fracs == P4315 report (5e-5)
    D_src_last = z['src_d'][last].astype(np.float64) - \
        z['src_r'][last].astype(np.float64)
    ev = np.linalg.svd(D_src_last, compute_uv=False) ** 2
    frac = ev[:3] / ev.sum()
    rep15 = json.load(open(os.path.join(P15_RES, f'report_{model}.json'),
                           encoding='utf-8'))
    ref = np.array(rep15['pca_energy_top3_frac'])
    dev = np.abs(frac - ref).max()
    assert dev < 5e-5, f'A2 anchor failed: {dev} vs {ref}'
    log(f'A2 anchor OK (energy fracs dev {dev:.2e})')

    # ---------------- causal arms (GPU, batched sweep, PREREG v1.1) ------
    log('--- causal arms: batched layer sweep')
    m = engine_with_resident(model)
    tok_ids = [P14.CLS_TOKEN1[model][w] for w in CLS_WORDS]
    ks_idx = {w: i for i, w in enumerate(CLS_WORDS)}

    # per-layer SRC subspace (f64 SVD on 1248xhid)
    U_src = np.zeros((nl, 3, z['src_r'].shape[2]))
    for L in range(nl):
        D = z['src_d'][L].astype(np.float64) - z['src_r'][L].astype(np.float64)
        U_src[L] = np.linalg.svd(D, full_matrices=False)[2][:3]
        if L % 5 == 0:
            log(f'  U_src SVD {L}/{nl}')
    np.save(os.path.join(RES, f'U_src_{model}.npy'), U_src)

    arms = {}
    sweep_base_dev = {}
    for fname, fr in frames.items():
        Hr, Hd = z[f'{fname}_r'], z[f'{fname}_d']
        ks_arr = np.array([ks_idx[p['ks']] for p in fr])
        kd_arr = np.array([ks_idx[p['kd']] for p in fr])
        deltas = np.zeros((nl, len(fr), Hr.shape[2]), dtype=np.float32)
        for L in range(nl):
            D = Hd[L].astype(np.float64) - Hr[L].astype(np.float64)
            deltas[L] = (D @ (U_src[L].T @ U_src[L]).T).astype(np.float32)
        # group: qwen full-copy batch (validated rel<2%); gemma single-copy
        # (batch-composition sensitive, group=1 dev=0.0 in probe p4329_batch_probe)
        grp = None if model == 'qwen' else 1
        out_s = arm_sweep(m, [p['rece'] for p in fr], nl, deltas, group=grp)
        # sanity 1 (PREREG v1.1): L=0 zero-delta continuation bit-equal to a
        # same-chunking capture (both 156-row CHUNK=48 paths)
        sents_r = [p['rece'] for p in fr]
        Hc = patch_continue(m, sents_r, nl, 0, None)
        Hcap = P19.capture_last(m, sents_r, nl)
        dev0 = np.abs(Hc - Hcap).max()
        assert dev0 == 0.0, f'zero-delta sanity failed {fname}@L0: {dev0}'
        # sanity 2: sweep base vs same-chunking capture (bf16 batch effect)
        devb = float(np.abs(out_s[nl] - Hcap).max())
        relb = devb / float(np.linalg.norm(Hcap, axis=1).mean())
        assert relb < 0.02, f'sweep base rel dev too big {fname}: {relb}'
        sweep_base_dev[fname] = dict(abs=devb, rel=round(relb, 5))
        log(f'{fname}: sanity OK (L0 bit=0.0, sweep-base rel={relb:.4f})')
        base = cls_logits_batch(m, out_s[nl], tok_ids)
        valid = np.argmax(base, axis=1) == ks_arr
        log(f'{fname}: base valid {valid.sum()}/{len(fr)}')
        flips = np.zeros(nl)
        for L in range(nl):
            lg = cls_logits_batch(m, out_s[L], tok_ids)
            flips[L] = float((np.argmax(lg, axis=1) == kd_arr)[valid].mean())
        log(f'{fname} flips: ' + ' '.join(
            f'{v:.2f}' for v in flips))
        arms[fname] = dict(valid=int(valid.sum()), flips=[
            round(float(x), 4) for x in flips])
    m.close()
    np.savez_compressed(os.path.join(RES, f'raw_{model}.npz'),
                        flips_G0=arms['g0']['flips'],
                        flips_G5=arms['g5']['flips'],
                        sweep_base_dev=json.dumps(sweep_base_dev),
                        prereg_sha=PREREG_SHA)
    log('raw saved (pre-verdict)')

    return geo_and_verdict(model, z, arms, frames, U_src, ks_idx, nl,
                           sweep_base_dev)


def geo_and_verdict(model, z, arms, frames, U_src, ks_idx, nl,
                    sweep_base_dev):
    """Geometry + LOO + verdict (zero GPU; PREREG v1.1/v1.2 instrument)."""
    last = nl - 1
    log('--- geometry + LOO curves')
    geom = {}
    loo = {}
    for fname, fr in frames.items():
        Hr, Hd = z[f'{fname}_r'], z[f'{fname}_d']
        kd_arr = np.array([ks_idx[p['kd']] for p in fr])
        ang_src = []
        acc = []
        for L in range(nl):
            Df = Hd[L].astype(np.float64) - Hr[L].astype(np.float64)
            Uf = np.linalg.svd(Df, full_matrices=False)[2][:3]
            a = principal_angles(U_src[L], Uf)
            ang_src.append([round(float(x), 2) for x in a[:3]])
            # LOO nearest-centroid class readout on donor states
            HdL = Hd[L].astype(np.float64)
            cn = np.zeros((3, HdL.shape[1]))
            for c in range(3):
                cn[c] = HdL[kd_arr == c].mean(0)
            ok = 0
            for i in range(len(HdL)):
                c_own = kd_arr[i]
                msk = kd_arr == c_own
                cen = cn.copy()
                cen[c_own] = (HdL[msk].sum(0) - HdL[i]) / (msk.sum() - 1)
                sims = HdL[i] @ cen.T / (
                    np.linalg.norm(cen, axis=1) * np.linalg.norm(HdL[i]) + 1e-12)
                ok += int(np.argmax(sims) == c_own)
            acc.append(round(ok / len(HdL), 4))
            if L % 10 == 0:
                log(f'  geo/LOO {fname} L={L}/{nl}')
        geom[f'{fname}_angles_vs_src'] = ang_src
        loo[f'{fname}_loo_acc'] = acc
    a05 = []
    for L in range(nl):
        D0 = z['g0_d'][L].astype(np.float64) - z['g0_r'][L].astype(np.float64)
        D5 = z['g5_d'][L].astype(np.float64) - z['g5_r'][L].astype(np.float64)
        U0 = np.linalg.svd(D0, full_matrices=False)[2][:3]
        U5 = np.linalg.svd(D5, full_matrices=False)[2][:3]
        a05.append([round(float(x), 2) for x in principal_angles(U0, U5)[:3]])
    geom['G0_vs_G5'] = a05

    ang_top1_g5 = [a[0] for a in geom['g5_angles_vs_src']]
    ang_top1_g0 = [a[0] for a in geom['g0_angles_vs_src']]
    l_geom = first_sustained([x > G_ANG_SWITCH for x in ang_top1_g5])
    l_caus = first_sustained([x < G_FLIP_DEAD
                              for x in arms['g5']['flips']])
    concordant = (l_geom >= 0 and l_caus >= 0 and
                  abs(l_geom - l_caus) <= TOL_CONCORD)
    g0_min = float(min(arms['g0']['flips']))
    g0_earlydrop = g0_min < G_FLIP_DEAD
    verdict = 'LAYERLOC_CONCORDANT' if concordant else 'LAYERLOC_DIVERGENT'
    out = dict(model=model, verdict=verdict, prereg_sha=PREREG_SHA,
               L_geom=l_geom, L_caus=l_caus,
               concordant=bool(concordant),
               ang_top1_G5_vs_src=ang_top1_g5,
               ang_top1_G0_vs_src=ang_top1_g0,
               flips_G0=arms['g0']['flips'], flips_G5=arms['g5']['flips'],
               valid_G0=arms['g0']['valid'], valid_G5=arms['g5']['valid'],
               g0_flip_min=g0_min, g0_earlydrop=bool(g0_earlydrop),
               sweep_base_dev=sweep_base_dev,
               geom=geom, loo=loo)
    json.dump(out, open(os.path.join(RES, f'report_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'VERDICT {model} = {verdict}  L_geom={l_geom} L_caus={l_caus} '
        f'g0_flip_min={g0_min:.3f}')
    return out


def geo(model):
    """Zero-GPU replay: geometry + LOO + verdict from saved npy/raw."""
    import re as _re
    _src, g0, g5 = build_all()
    frames = {'g0': g0, 'g5': g5}
    nl = LAYERS_BY_MODEL[model]
    z = {k: np.load(os.path.join(RES, f'{k}_{model}.npy'))
         for k in ('src_r', 'src_d', 'p19_r', 'p19_d')}
    z['g0_r'] = z['p19_r'][:, 0:156].copy()
    z['g0_d'] = z['p19_d'][:, 0:156].copy()
    z['g5_r'] = z['p19_r'][:, 312:468].copy()
    z['g5_d'] = z['p19_d'][:, 312:468].copy()
    U_src = np.load(os.path.join(RES, f'U_src_{model}.npy'))
    r = np.load(os.path.join(RES, f'raw_{model}.npz'), allow_pickle=True)
    arms = {'g0': dict(flips=list(r['flips_G0']), valid=-1),
            'g5': dict(flips=list(r['flips_G5']), valid=-1)}
    rep_fp = os.path.join(RES, f'report_{model}.json')
    if os.path.exists(rep_fp):
        old = json.load(open(rep_fp, encoding='utf-8'))
        arms['g0']['valid'] = old.get('valid_G0', -1)
        arms['g5']['valid'] = old.get('valid_G5', -1)
    log_fp = os.path.join(RES, '..', f'p4329_layerloc_main_{model}_out.log')
    if arms['g0']['valid'] == -1 and os.path.exists(log_fp):
        txt = open(log_fp, encoding='utf-8').read()
        m0 = _re.findall(r'g0: base valid (\d+)/', txt)
        m5 = _re.findall(r'g5: base valid (\d+)/', txt)
        if m0:
            arms['g0']['valid'] = int(m0[-1])
        if m5:
            arms['g5']['valid'] = int(m5[-1])
    sweep_base_dev = json.loads(str(r['sweep_base_dev']))
    return geo_and_verdict(model, z, arms, frames, U_src,
                           {w: i for i, w in enumerate(CLS_WORDS)}, nl,
                           sweep_base_dev)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main', 'geo'])
    ap.add_argument('--model', default='qwen', choices=['qwen', 'gemma'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'smoke':
        smoke(a.model)
    elif a.stage == 'geo':
        geo(a.model)
    else:
        main(a.model)
    print('SCRIPT_EXIT=0', flush=True)
