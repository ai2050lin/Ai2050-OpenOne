#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4229 GLM_DOSE_GRID — glm other-row coordinate alpha dose-response grid
with renorm A/B dissociation.

Arms @2.0 (gold coordinate + complement untouched otherwise):
  s-1/s-0.5/s0/s0.5 : other coords <- alpha*c_other(op), RENORM to ||v_op||
  n-1/n-0.5/n0      : same direction op, NO renorm (complement bit-exact)
  same/rand         : anchors
alpha=+1 renorm == same identically (s=1), so `same` closes the grid.
Renorm vs noren at matched alpha isolates the renorm/norm channel
(P4225: |s-1| unexpectedly carried behavior).
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
OUT = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4229_glm_dose_grid')
os.makedirs(OUT, exist_ok=True)
sys.path[:0] = [os.path.join(ROOT, 'tests', 'gpt5'),
                os.path.join(ROOT, 'tests', 'glm5')]

spec = importlib.util.spec_from_file_location(
    'p4222mod', os.path.join(HERE, 'p4222_complement_intervention.py'))
p2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p2)

SMOKE = '--smoke' in sys.argv
CAPTURE = '--capture' in sys.argv
SELFTEST = '--selftest' in sys.argv
MKEY = 'glm'
LOGF = os.path.join(OUT, 'smoke_log.txt' if SMOKE else 'run_log.txt')
SEED = 4229
ALPHAS = (-1.0, -0.5, 0.0, 0.5)
N_LAYERS = p2.N_LAYERS
INJECT_L = p2.INJECT_L
LAYERS = p2.LAYERS

# frozen (P4216/P4218 same/rand raw med; P4222 glm_profiles paired meds)
FROZEN_SAME_L39 = 0.858754050452982
FROZEN_RAND_L39 = -0.3128908077452086
FROZEN_FLIP_L39 = -1.0187          # paired med(mod_flip - rand) L39
FROZEN_SEP_L39 = 1.3558            # |same-rand| paired (gate base)
TOL_RAW = 0.02
TOL_PAIRED = 0.02
GATE_RN = 0.25 * FROZEN_SEP_L39    # 0.339 renorm-channel contribution


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def rmsn(h, eps):
    return h / np.sqrt((h ** 2).mean(-1, keepdims=True) + eps)


# ---------------------------------------------------------------------------
# alpha-arm construction
# ---------------------------------------------------------------------------
def build_alpha_arms(ops, gold_j, U, coords, sub, alphas=ALPHAS):
    """Returns dict: renorm arms s{alpha}, noren arms n{alpha}, plus
    diagnostics with exact construction identities."""
    n = ops.shape[0]
    arms, s_arrs = {}, {}
    diag = {'renorm': {f's{a}': {'roundtrip': 0.0, 'gold': 0.0,
                                 'other': 0.0, 'comp': 0.0} for a in alphas},
            'noren': {f'n{a}': {'roundtrip': 0.0, 'gold': 0.0,
                                'other': 0.0, 'comp': 0.0} for a in alphas},
            's_abs1_max': 0.0, 'other_frac_med': None}
    fracs = []
    for i in range(n):
        v = ops[i].astype(np.float64)
        c = coords(v)
        gi = gold_j[i]
        om = np.ones(7, bool)
        om[gi] = False
        co = c[om].copy()
        co_full = np.zeros(7)
        co_full[om] = co
        fracs.append(float(np.linalg.norm(sub(co_full)) /
                           max(np.linalg.norm(v), 1e-12)))
        comp = v - sub(c)
        for a in alphas:
            # renorm arm: replace other coords by alpha*co, renorm
            ct = c.copy()
            ct[om] = a * co
            raw = sub(ct) + comp
            s = float(np.linalg.norm(v) / max(np.linalg.norm(raw), 1e-12))
            vm = s * raw
            cvm = coords(vm)
            d = diag['renorm'][f's{a}']
            d['roundtrip'] = max(d['roundtrip'], float(np.abs(
                (vm - sub(cvm)) - s * comp).max()))
            d['gold'] = max(d['gold'], float(abs(cvm[gi] - s * c[gi])))
            d['other'] = max(d['other'], float(np.abs(
                cvm[om] - s * a * co).max()))
            arms[f's{a}'] = arms.get(f's{a}', []) + [vm]
            s_arrs.setdefault(f's{a}', []).append(s)
            # noren arm: v - (1-alpha)*other_part  (complement bit-exact)
            vn = v - (1.0 - a) * sub(co_full)
            cvn = coords(vn)
            dn = diag['noren'][f'n{a}']
            dn['roundtrip'] = max(dn['roundtrip'], float(np.abs(
                (vn - sub(cvn)) - comp).max()))
            dn['gold'] = max(dn['gold'], float(abs(cvn[gi] - c[gi])))
            dn['other'] = max(dn['other'], float(np.abs(
                cvn[om] - a * co).max()))
            dn['comp'] = max(dn['comp'], float(np.abs(
                (vn - sub(cvn)) - comp).max()))
            arms[f'n{a}'] = arms.get(f'n{a}', []) + [vn]
            s_arrs.setdefault(f'n{a}', []).append(1.0)
    diag['other_frac_med'] = float(np.median(fracs))
    arms = {k: np.array(v) for k, v in arms.items()}
    s_arrs = {k: np.array(v) for k, v in s_arrs.items()}
    return arms, s_arrs, diag


# ---------------------------------------------------------------------------
# selftest
# ---------------------------------------------------------------------------
def run_selftest():
    res = {}
    rng = np.random.default_rng(SEED)
    U = rng.standard_normal((7, 64))
    coords, sub = p2.build_decomp(U)
    ops = (rng.standard_normal((5, 64)) * 5)
    gold_j = np.array([3, 1, 6, 2, 0])
    # s1: decomp residual orthogonal
    dev1 = float(np.abs((ops[0] - sub(coords(ops[0]))) @ U.T).max())
    res['s1_resid_orth'] = dev1
    assert dev1 < 1e-10, f's1 {dev1}'
    arms, s_arrs, diag = build_alpha_arms(ops, gold_j, U, coords, sub)
    for grp in ('renorm', 'noren'):
        for name, d in diag[grp].items():
            for kk, vv in d.items():
                assert vv < 1e-9, f's2 {grp} {name} {kk} {vv}'
    # s3: alpha=+0.5 other coords half, gold unchanged (noren exact)
    i = 0
    c = coords(ops[i])
    cvn = coords(arms['n0.5'][i])
    om = np.ones(7, bool)
    om[gold_j[i]] = False
    dev3 = float(np.abs(cvn[om] - 0.5 * c[om]).max())
    assert dev3 < 1e-10, f's3 noren 0.5 {dev3}'
    dev3b = float(abs(cvn[gold_j[i]] - c[gold_j[i]]))
    assert dev3b < 1e-10, f's3 noren gold {dev3b}'
    res['s3_noren_half'] = dev3
    # s4: renorm arm norms equal op norms; alpha=0 other coords vanish
    dev4 = float(np.abs(np.linalg.norm(arms['s0.5'], axis=1) -
                        np.linalg.norm(ops, axis=1)).max())
    assert dev4 < 1e-9, f's4 renorm norm {dev4}'
    cv0 = coords(arms['s0.0'][i])
    dev4b = float(np.abs(cv0[om]).max())
    assert dev4b < 1e-9, f's4 s0 other {dev4b}'
    # s5: alpha=-1 renorm arm == P4222-style flip? complement scaled by s;
    # check antisymmetry of other coords up to s
    cvf = coords(arms['s-1.0'][i])
    s = s_arrs['s-1.0'][i]
    dev5 = float(np.abs(cvf[om] + s * c[om]).max())
    assert dev5 < 1e-9, f's5 flip antisym {dev5}'
    # s6: paired_sep zero branch
    z = np.zeros(5)
    m6, p6 = p2.paired_sep(z, z)
    assert p6 == 1.0 and m6 == 0.0
    log('selftest PASS ' + json.dumps(
        {k: float(f'{v:.2e}') for k, v in res.items()}))
    return res


# ---------------------------------------------------------------------------
# capture (GPU)
# ---------------------------------------------------------------------------
def capture():
    cfg = p2.MODELS[MKEY]
    eng_mod = __import__(cfg['engine'])
    Engine = eng_mod.Engine
    from p3962_d2_qwen14_cross import build_batch   # noqa: E402

    def forward_capture(model, ids, pos, mask, width, add_vecs=None,
                        dose=1.0):
        t = model.t
        nn = ids.shape[0]
        r = width - 2
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        for b in range(INJECT_L):
            with model.block(b) as layer:
                q, k, v = model.qkv(layer, xb, ang)
                z = model.attention(layer, q, k, v, mask)
                z = z.reshape(nn, width, -1)
                pp = xb + layer.self_attn.o_proj(z)
                h = layer.post_attention_layernorm(pp)
                hh = model.mlp_hidden(layer, h)
                xb = pp + layer.mlp.down_proj(hh)
        if add_vecs is not None:
            vt = t.from_numpy(np.ascontiguousarray(
                np.asarray(add_vecs, dtype=np.float32))).to(xb.device)
            xb[range(nn), r] += (dose * vt).to(xb.dtype)
        caps = {}
        for b in range(INJECT_L, N_LAYERS):
            with model.block(b) as layer:
                q, k, v = model.qkv(layer, xb, ang)
                z = model.attention(layer, q, k, v, mask)
                z = z.reshape(nn, width, -1)
                pp = xb + layer.self_attn.o_proj(z)
                h = layer.post_attention_layernorm(pp)
                hh = model.mlp_hidden(layer, h)
                xb = pp + layer.mlp.down_proj(hh)
                caps[f'h{b}'] = xb[range(nn), r].float().detach().cpu(
                    ).numpy()
        lg = model.logits(xb[:, r]).float().detach().cpu().numpy()
        assert np.isfinite(lg).all(), 'logits not finite'
        return caps, lg

    def run_pass(model, sentences, add_vecs=None, dose=1.0):
        t = model.t
        pad = model.tok.pad_token_id
        caps = {f'h{l}': [] for l in LAYERS}
        lgs = []
        with t.no_grad():
            for st in range(0, len(sentences), cfg['batch']):
                chunk = sentences[st:st + cfg['batch']]
                ids_list = [model.tok.encode(s, add_special_tokens=False)
                            for s in chunk]
                ids, vb, pos, mask, width = build_batch(ids_list, pad,
                                                        'cuda')
                r = width - 2
                assert bool(vb[:, r].all())
                c, lg = forward_capture(model, ids, pos, mask, width,
                                        None if add_vecs is None
                                        else add_vecs[st:st + len(chunk)],
                                        dose=dose)
                for k in caps:
                    caps[k].append(c[k])
                lgs.append(lg)
        return ({k: np.concatenate(v) for k, v in caps.items()},
                np.concatenate(lgs))

    e2g, e2c, es = p2.entity_map()
    model = Engine()
    tok = model.tok
    cand_ids = [tok.encode(g, add_special_tokens=False)[0]
                for g in p2.PARENTS]
    assert len(set(cand_ids)) == 7
    log(f'[{MKEY}] entities={len(es)} width={model.width}')
    run_selftest()

    sents, keys = [], []
    for e in es:
        sents.append(f'{e}是一种{e2g[e]}。')
        keys.append(('ISA', e))
        sents.append(f'{e}是一种{e2c[e]}。')
        keys.append(('BASE', e))
    Dstate = {}
    pad = tok.pad_token_id
    with model.t.no_grad():
        for st in range(0, len(sents), cfg['batch']):
            chunk = sents[st:st + cfg['batch']]
            ids_list = [tok.encode(s, add_special_tokens=False)
                        for s in chunk]
            ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
            r = width - 2
            nn = ids.shape[0]
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(N_LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    xb = pp + layer.mlp.down_proj(hh)
            out = xb[range(nn), r].float().detach().cpu().numpy()
            for j in range(len(chunk)):
                Dstate[keys[st + j]] = out[j]
    ops_d = {}
    for e in es:
        mates = [x for x in es if e2c[x] == e2c[e] and x != e]
        assert len(mates) >= 2, f'{e} mates<2'
        ops_d[e] = (Dstate[('ISA', mates[0])] - Dstate[('BASE', mates[0])]
                    + Dstate[('ISA', mates[1])] - Dstate[('BASE', mates[1])]
                    ) / 2
    rng_np = np.random.default_rng(p2.OPSEED)
    med_norm = float(np.median([np.linalg.norm(ops_d[x]) for x in es]))
    rand_d = {e: (lambda v: v / np.linalg.norm(v) * med_norm)(
        rng_np.standard_normal(ops_d[e].shape[0])) for e in es}
    log(f'[{MKEY}] ops reconstructed')

    W, g = p2.load_two(cfg['dir'])
    U = g[None, :] * W[cand_ids]
    gold_j = np.array([p2.PARENTS.index(e2g[e]) for e in es])
    ops = np.array([ops_d[e] for e in es], dtype=np.float64)
    rand_v = np.array([rand_d[e] for e in es], dtype=np.float64)
    coords, sub = p2.build_decomp(U)
    arms, s_arrs, diag = build_alpha_arms(ops, gold_j, U, coords, sub)
    log(f'[{MKEY}] construction: other_frac_med='
        f'{diag["other_frac_med"]:.4f} maxdevs=' + json.dumps(
            {grp: {k: max(v.values()) for k, v in d.items()}
             for grp, d in diag.items() if isinstance(d, dict)}))

    plan = ['same', 'rand', 's-1.0', 's-0.5', 's0.0', 's0.5',
            'n-1.0', 'n-0.5', 'n0.0']
    arm_vec = {'same': ops, 'rand': rand_v}
    arm_vec.update(arms)

    cloze = [f'{e}是一种{g_}' for e in es for g_ in p2.PARENTS]
    gold_rows = np.array([i * 7 + p2.PARENTS.index(e2g[e])
                          for i, e in enumerate(es)])

    def cloth(vec_mat):
        return np.concatenate([np.tile(vec_mat[i], (7, 1))
                               for i in range(len(es))], axis=0)

    store = {'gold_rows': gold_rows, 'es': np.array(es, dtype=object),
             'layers': np.array(LAYERS)}
    vec_store = {'ops': ops, 'rand_v': rand_v, 'gold_j': gold_j}
    for a, arr in arm_vec.items():
        vec_store[f'v_{a}'] = arr
    for a, arr in s_arrs.items():
        vec_store[f's_{a}'] = arr

    lg_store = {}
    h_base, lg_base = run_pass(model, cloze)
    for l in LAYERS:
        store[f'h{l}_base'] = h_base[f'h{l}'].astype(np.float32)
    lg_store['base'] = lg_base[gold_rows][:, cand_ids].astype(np.float64)
    _, lg_zero = run_pass(model, cloze)
    g_r0 = float(np.abs(lg_zero[gold_rows][:, cand_ids] -
                        lg_store['base']).max())
    log(f'[{MKEY}] G-R0: max|lg0-lgbase|={g_r0:.2e} pass={g_r0 <= 1e-4}')
    for k, arm in enumerate(plan):
        caps, lg = run_pass(model, cloze, add_vecs=cloth(arm_vec[arm]),
                            dose=2.0)
        for l in LAYERS:
            store[f'h{l}_{arm}_2.0'] = caps[f'h{l}'].astype(np.float32)
        lg_store[f'{arm}_2.0'] = lg[gold_rows][:, cand_ids].astype(
            np.float64)
        log(f'[{MKEY}] arm {k + 1}/{len(plan)}: {arm}_2.0 done '
            f'({time.strftime("%H:%M:%S")})')
    for k, v in lg_store.items():
        store[f'lg_{k}'] = v
    np.savez_compressed(os.path.join(OUT, 'glm_states.npz'), **store)
    np.savez_compressed(os.path.join(OUT, 'glm_vectors.npz'), **vec_store)
    log(f'[{MKEY}] capture saved')


# ---------------------------------------------------------------------------
# analyze (zero GPU)
# ---------------------------------------------------------------------------
def analyze():
    report = {'phase': 4229, 'smoke': SMOKE, 'anchors': {}, 'gates': {},
              'descriptive': {}, 'secondary': {}, 'verdict': {}}
    from transformers import AutoTokenizer
    cfg = p2.MODELS[MKEY]
    W, g = p2.load_two(cfg['dir'])
    tq = AutoTokenizer.from_pretrained(cfg['dir'], local_files_only=True,
                                       trust_remote_code=True)
    cq = np.array([tq.encode(g_, add_special_tokens=False)[0]
                   for g_ in p2.PARENTS])
    U = g[None, :] * W[cq]
    z = np.load(os.path.join(OUT, 'glm_states.npz'), allow_pickle=True)
    vz = np.load(os.path.join(OUT, 'glm_vectors.npz'))
    gold_j = vz['gold_j'].astype(int)
    grows = z['gold_rows'].astype(int)
    arms = sorted(set(k[3:] for k in z.files
                      if k.startswith('lg_') and k != 'lg_base'))
    hb = {l: z[f'h{l}_base'].astype(np.float64) for l in LAYERS}

    def prof(key, l):
        ha = z[f'h{l}_{key}'].astype(np.float64)
        dr = rmsn(ha, cfg['eps']) - rmsn(hb[l], cfg['eps'])
        proj = dr @ U.T
        return p2.max6_of(proj[grows], gold_j)

    profs = {key: {l: prof(key, l) for l in LAYERS} for key in arms}
    desc = {}
    for key in arms:
        for l in (34, 39):
            desc[f'{key}_L{l}_med'] = float(np.median(profs[key][l][0]))
            desc[f'{key}_L{l}_gold_med'] = float(
                np.median(profs[key][l][1]))
    report['descriptive'] = desc

    # anchors
    anc = report['anchors']
    if SMOKE:
        anc['g_a1'] = 'skipped_smoke'
        anc['g_a2'] = 'skipped_smoke'
    else:
        d1 = abs(desc['same_2.0_L39_med'] - FROZEN_SAME_L39)
        d2 = abs(desc['rand_2.0_L39_med'] - FROZEN_RAND_L39)
        anc['g_a1'] = bool(d1 <= TOL_RAW and d2 <= TOL_RAW)
        anc['g_a1_dev'] = [d1, d2]
        m_f, _ = p2.paired_sep(profs['s-1.0_2.0'][39][0],
                               profs['rand_2.0'][39][0])
        anc['g_a2'] = bool(abs(m_f - FROZEN_FLIP_L39) <= TOL_PAIRED)
        anc['g_a2_dev'] = abs(m_f - FROZEN_FLIP_L39)
        log(f'anchors: g_a1 dev={d1:.3e},{d2:.3e} g_a2 dev='
            f'{anc["g_a2_dev"]:.3e}')

    # grid: med_sep(alpha) vs rand at L34/L39
    grid = {}
    alpha_map = {'s-1.0': -1.0, 's-0.5': -0.5, 's0.0': 0.0, 's0.5': 0.5,
                 'same': 1.0, 'n-1.0': -1.0, 'n-0.5': -0.5, 'n0.0': 0.0}
    for arm in ('s-1.0_2.0', 's-0.5_2.0', 's0.0_2.0', 's0.5_2.0',
                'same_2.0', 'n-1.0_2.0', 'n-0.5_2.0', 'n0.0_2.0'):
        for l in (34, 39):
            m, p = p2.paired_sep(profs[arm][l][0], profs['rand_2.0'][l][0])
            grid[f'{arm}_L{l}'] = {'alpha': alpha_map[arm.replace('_2.0',
                                   '')], 'med': m, 'p': p}
    report['gates']['grid'] = grid

    # renorm channel A/B
    rn = {}
    for a, name in ((-1.0, 'n-1.0_2.0'), (-0.5, 'n-0.5_2.0'),
                    (0.0, 'n0.0_2.0')):
        sname = name.replace('n', 's', 1)
        for l in (34, 39):
            m, p = p2.paired_sep(profs[name][l][0], profs[sname][l][0])
            rn[f'{name}_vs_{sname}_L{l}'] = {'med': m, 'p': p}
    report['gates']['renorm_ab'] = rn
    g_rn = bool(abs(rn['n-1.0_2.0_vs_s-1.0_2.0_L39']['med']) > GATE_RN)
    report['gates']['g_rn'] = g_rn

    # dose-response shape on renorm grid (L34 & L39)
    sec = report['secondary']
    for l in (34, 39):
        xs, ys = [], []
        for a in (-1.0, -0.5, 0.0, 0.5, 1.0):
            arm = f's{a}_2.0' if a != 1.0 else 'same_2.0'
            xs.append(alpha_map[arm.replace('_2.0', '')])
            ys.append(grid[f'{arm}_L{l}']['med'])
        rho = stats.spearmanr(xs, ys).statistic if \
            len(set(ys)) > 1 else 0.0
        sec[f'grid_L{l}'] = {'alpha': xs, 'med': ys, 'spearman': rho}
        # zero crossing via linear interpolation
        cross = None
        for i in range(len(xs) - 1):
            if ys[i] * ys[i + 1] < 0:
                cross = xs[i] + (xs[i + 1] - xs[i]) * abs(ys[i]) / \
                    (abs(ys[i]) + abs(ys[i + 1]))
                break
        sec[f'zero_cross_L{l}'] = cross
    # saturation check: |med(-0.5)| >= 0.7*|med(-1)| at L34
    m_m1 = grid['s-1.0_2.0_L34']['med']
    m_m05 = grid['s-0.5_2.0_L34']['med']
    sec['saturation_L34'] = bool(abs(m_m05) >= 0.7 * abs(m_m1))
    # monotonic |med| decrease from -1 to +1
    meds39 = [grid[f'{a}_L39']['med'] for a in
              ('s-1.0_2.0', 's-0.5_2.0', 's0.0_2.0', 's0.5_2.0',
               'same_2.0')]
    sec['monotone_L39'] = bool(all(
        abs(meds39[i]) > abs(meds39[i + 1]) - 1e-12
        for i in range(4)))
    # per-entity |s-1| vs response (P4225 recheck)
    s_flip = vz.get('s_s-1.0')
    if s_flip is not None:
        y_flip = profs['s-1.0_2.0'][39][0] - profs['rand_2.0'][39][0]
        rho_s = stats.spearmanr(np.abs(s_flip - 1.0), y_flip)
        sec['abs_s_vs_response_L39'] = {'rho': float(rho_s.statistic),
                                        'p': float(rho_s.pvalue)}

    # verdict
    g_a1 = anc.get('g_a1', True)
    g_a2 = anc.get('g_a2', True)
    if SMOKE:
        verdict = 'SMOKE_INVALID_BY_DESIGN'
    elif not (g_a1 and g_a2):
        verdict = 'INVALID_ANCHORS'
    else:
        mono = sec['monotone_L39']
        cross = sec['zero_cross_L39']
        sat = sec['saturation_L34']
        if mono and cross is not None:
            verdict = 'MONOTONE_CROSSING'
        elif mono:
            verdict = 'MONOTONE_NO_CROSS'
        elif sat:
            verdict = 'SATURATED'
        else:
            verdict = 'NON_MONOTONE'
    report['verdict'] = {'name': verdict,
                         'g_a1': g_a1 if isinstance(g_a1, bool) else None,
                         'g_a2': g_a2 if isinstance(g_a2, bool) else None,
                         'g_rn': g_rn if not SMOKE else None}
    log(f'VERDICT: {verdict}')

    rname = 'report_smoke.json' if SMOKE else 'report_main.json'
    json.dump(report, open(os.path.join(OUT, rname), 'w',
                           encoding='utf-8'), indent=1, default=float)
    np.savez(os.path.join(OUT, 'profiles.npz'),
             **{f'{key}_L{l}_max6': profs[key][l][0]
                for key in arms for l in LAYERS},
             **{f'{key}_L{l}_gold': profs[key][l][1]
                for key in arms for l in LAYERS})
    log('report saved')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--capture', action='store_true')
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
    elif args.capture:
        capture()
    else:
        analyze()


if __name__ == '__main__':
    main()
