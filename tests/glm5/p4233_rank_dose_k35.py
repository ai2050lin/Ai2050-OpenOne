#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4233 QWEN_RANK_DOSE_K35 — fill the qwen rank curve at k=3/5 (dose 2.0/1.0)
with same-run same-dose comp_rand@1.0 contrast; glm rank scan as secondary
panel. Machinery verbatim from P4222/P4228 (build_vectors, SVD arms, capture).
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
OUT = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4233_rank_dose_k35')
os.makedirs(OUT, exist_ok=True)
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

spec = importlib.util.spec_from_file_location(
    'p2', os.path.join(HERE, 'p4222_complement_intervention.py'))
p2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p2)
spec8 = importlib.util.spec_from_file_location(
    'p8', os.path.join(HERE, 'p4228_comp_rank_dose.py'))
p8 = importlib.util.module_from_spec(spec8)
spec8.loader.exec_module(p8)

SMOKE = '--smoke' in sys.argv
MKEY = 'glm' if '--model glm' in sys.argv else 'qwen'
LOGF = os.path.join(OUT, f'smoke_log_{MKEY}.txt' if SMOKE
                    else f'run_log_{MKEY}.txt')
N_LAYERS = p2.N_LAYERS
INJECT_L = p2.INJECT_L
LAYERS = p2.LAYERS
GATE_KILL = 0.78015
TOL_ANCHOR = 0.02

FROZEN_SAME_L39 = p2.FROZEN[MKEY]['same_l39']
FROZEN_RAND_L39 = p2.FROZEN[MKEY]['rand_l39']


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def rmsn(h, eps):
    return h / np.sqrt((h ** 2).mean(-1, keepdims=True) + eps)


# ---------------------------------------------------------------------------
# selftest (synthetic identities of the SVD-arm builder at k=3/5)
# ---------------------------------------------------------------------------
def run_selftest():
    res = {}
    rng = np.random.default_rng(4233)
    U = rng.standard_normal((7, 64))
    coords, sub = p2.build_decomp(U)
    ops = rng.standard_normal((6, 64)) * 5
    gold_j = np.full(6, 3)
    self_ks = (3, 5)
    use_ks = tuple(sorted(set(self_ks) | {2}))
    arms, s_arrs, diag = p8.build_svd_arms_with_gold(
        ops, U, coords, sub, gold_j, ks=use_ks)
    # s1: roundtrip / coords identities
    assert diag['roundtrip_max'] < 1e-10, 's1 roundtrip'
    assert diag['gold_max'] < 1e-10 and diag['other_max'] < 1e-10, 's1 coords'
    # s2: complement of svd-k arm = s * top-k recon; rank leak guard
    comp = np.stack([ops[i] - sub(coords(ops[i])) for i in range(6)])
    Uc, sv, Vt = np.linalg.svd(comp, full_matrices=False)
    for k in (3, 5):
        rec = (Uc[:, :k] * sv[:k]) @ Vt[:k]
        cm = np.stack([arms[f'svd{k}'][i] - sub(coords(arms[f'svd{k}'][i]))
                       for i in range(6)])
        dev = float(np.abs(cm - s_arrs[f'svd{k}'][:, None] * rec).max())
        assert dev < 1e-9, f's2 svd{k} {dev}'
        if Vt.shape[0] > k:
            dev2 = float(np.abs(cm @ Vt[k:].T).max())
            assert dev2 < 1e-8, f's2 svd{k} rank leak {dev2}'
    # s3: renorm restores op norm
    for name in ('svd3', 'svd5'):
        dev3 = float(np.abs(np.linalg.norm(arms[name], axis=1) -
                            np.linalg.norm(ops, axis=1)).max())
        assert dev3 < 1e-9, f's3 {name}'
    # s4: paired_sep zero branch
    z = np.zeros(6)
    m4, p4 = p2.paired_sep(z, z)
    assert p4 == 1.0 and m4 == 0.0, 's4'
    # s5: wide-projection dimension sanity
    proj = ops @ U.T
    assert proj.shape == (6, 7), 's5'
    res['ok'] = True
    log('selftest PASS')
    return res


# ---------------------------------------------------------------------------
# capture (GPU) — P4228 skeleton, parameterized model + plan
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

    # ops (LOEO mate L39 state diff) — P4218/P4222 verbatim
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
    ks = (3, 5) if MKEY == 'qwen' else (1, 3, 6)
    use_ks = tuple(sorted(set(ks) | {2}))
    svd_arms, s_svd, diag = p8.build_svd_arms_with_gold(
        ops, U, coords, sub, gold_j, ks=use_ks)
    for k in set(use_ks) - set(ks):
        svd_arms.pop(f'svd{k}', None)
        s_svd.pop(f'svd{k}', None)
    log(f'[{MKEY}] svd arms: ' + json.dumps(
        {k: (round(v, 4) if isinstance(v, float) else v)
         for k, v in diag.items() if k != 'sv'}))
    arm_vec = {'same': ops, 'rand': rand_v}
    s_store = {}
    if MKEY == 'qwen':
        mods, cstats, s_arrs_p2 = p2.build_vectors(ops, rand_v, gold_j, U,
                                                   ['comp_rand'])
        arm_vec['comp_rand'] = mods['comp_rand']
        s_store['comp_rand'] = s_arrs_p2['comp_rand']
        plan = [('same', 2.0), ('rand', 2.0), ('comp_rand', 1.0),
                ('svd3', 2.0), ('svd5', 2.0), ('svd3', 1.0), ('svd5', 1.0)]
    else:
        plan = [('same', 2.0), ('rand', 2.0), ('svd1', 2.0),
                ('svd3', 2.0), ('svd6', 2.0)]
    arm_vec.update(svd_arms)
    s_store.update({k: s_svd[k] for k in svd_arms})

    cloze = [f'{e}是一种{g_}' for e in es for g_ in p2.PARENTS]
    gold_rows = np.array([i * 7 + p2.PARENTS.index(e2g[e])
                          for i, e in enumerate(es)])

    def cloth(vec_mat):
        return np.concatenate([np.tile(vec_mat[i], (7, 1))
                               for i in range(len(es))], axis=0)

    store = {'gold_rows': gold_rows, 'es': np.array(es, dtype=object),
             'layers': np.array(LAYERS)}
    vec_store = {'ops': ops, 'rand_v': rand_v, 'gold_j': gold_j,
                 'sv_diag': np.array(diag['sv']), 'U_rows': U}
    for a, arr in arm_vec.items():
        vec_store[f'v_{a}'] = arr
    for a, arr in s_store.items():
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
    for k, (arm, d) in enumerate(plan):
        caps, lg = run_pass(model, cloze, add_vecs=cloth(arm_vec[arm]),
                            dose=d)
        for l in LAYERS:
            store[f'h{l}_{arm}_{d}'] = caps[f'h{l}'].astype(np.float32)
        lg_store[f'{arm}_{d}'] = lg[gold_rows][:, cand_ids].astype(
            np.float64)
        log(f'[{MKEY}] arm {k + 1}/{len(plan)}: {arm}_{d} done '
            f'({time.strftime("%H:%M:%S")})')
    for k, v in lg_store.items():
        store[f'lg_{k}'] = v
    np.savez_compressed(os.path.join(OUT, f'{MKEY}_states.npz'), **store)
    np.savez_compressed(os.path.join(OUT, f'{MKEY}_vectors.npz'), **vec_store)
    log(f'[{MKEY}] capture saved; g_r0={g_r0:.2e}')
    return {'g_r0': g_r0, 'r0_pass': bool(g_r0 <= 1e-4)}


# ---------------------------------------------------------------------------
# analyze (zero GPU)
# ---------------------------------------------------------------------------
def analyze():
    report = {'phase': 4233, 'model': MKEY, 'smoke': SMOKE, 'anchors': {},
              'gates': {}, 'secondary': {}, 'verdict': {}}
    cfg = p2.MODELS[MKEY]
    z = np.load(os.path.join(OUT, f'{MKEY}_states.npz'), allow_pickle=True)
    vz = np.load(os.path.join(OUT, f'{MKEY}_vectors.npz'))
    gold_j = vz['gold_j'].astype(int)
    grows = z['gold_rows'].astype(int)
    hb = {l: z[f'h{l}_base'].astype(np.float64) for l in LAYERS}

    def prof(key, l):
        ha = z[f'h{l}_{key}'].astype(np.float64)
        dr = rmsn(ha, cfg['eps']) - rmsn(hb[l], cfg['eps'])
        proj = dr @ vz['U_rows'].astype(np.float64).T
        return p2.max6_of(proj[grows], gold_j)

    arms = sorted(set(k[3:] for k in z.files
                      if k.startswith('lg_') and k != 'lg_base'))
    profs = {key: {l: prof(key, l) for l in LAYERS} for key in arms}
    desc = {}
    for key in arms:
        for l in (34, 39):
            desc[f'{key}_L{l}_med'] = float(np.median(profs[key][l][0]))
            desc[f'{key}_L{l}_gold_med'] = float(
                np.median(profs[key][l][1]))
    report['descriptive'] = desc

    # anchors (qwen: raw med vs frozen; glm: corrected in branch below —
    # PREREG v1.1, paired-sep quantities; stale qwen-branch log suppressed)
    anc = report['anchors']
    if MKEY == 'qwen':
        d1 = abs(desc['same_2.0_L39_med'] - FROZEN_SAME_L39)
        d2 = abs(desc['rand_2.0_L39_med'] - FROZEN_RAND_L39)
        anc['g_a1'] = bool(d1 <= TOL_ANCHOR and d2 <= TOL_ANCHOR)
        anc['g_a1_dev'] = [d1, d2]
        log(f'anchors: g_a1 dev={d1:.3e},{d2:.3e}')

    if MKEY == 'qwen':
        prim = {}
        for arm in ('svd3_2.0', 'svd5_2.0'):
            m, p = p2.paired_sep(profs[arm][39][0], profs['rand_2.0'][39][0])
            prim[arm] = {'med': m, 'p': p,
                         'alive': bool(abs(m) > GATE_KILL)}
        # full-layer curves for the new arms
        curves = {}
        for arm in ('svd3_2.0', 'svd5_2.0', 'svd3_1.0', 'svd5_1.0',
                    'comp_rand_1.0'):
            curves[arm] = {str(l): p2.paired_sep(profs[arm][l][0],
                                                 profs['rand_2.0'][l][0])[0]
                           for l in LAYERS}
        report['gates']['primary'] = prim
        report['secondary']['sep_curves_vs_rand2.0'] = curves
        # G-M2 dose: same-dose contrast vs comp_rand_1.0
        dose = {}
        for arm in ('svd3_1.0', 'svd5_1.0'):
            m, p = p2.paired_sep(profs[arm][39][0],
                                 profs['comp_rand_1.0'][39][0])
            dose[arm] = {'med': m, 'p': p,
                         'consistent': bool(abs(m) <= GATE_KILL)}
        report['gates']['dose_same_contrast'] = dose
        # verdict
        if SMOKE:
            verdict = 'SMOKE_INVALID_BY_DESIGN'
        elif not anc['g_a1']:
            verdict = 'INVALID_ANCHORS'
        else:
            a3, a5 = prim['svd3_2.0']['alive'], prim['svd5_2.0']['alive']
            if a3 and a5:
                verdict = 'PLATEAU_K2_K6_CONFIRMED'
            elif a3 or a5:
                verdict = 'PLATEAU_NOTCHED'
            else:
                verdict = 'PLATEAU_COLLAPSE'
            d_ok = all(v['consistent'] for v in dose.values())
            verdict += '_DOSE_CONSISTENT' if d_ok else \
                '_STRUCT_DOSE_DIVERGENT'
        report['verdict'] = {'name': verdict, 'g_a1': anc['g_a1']}
    else:
        # glm secondary panel: curves only, no gate.
        # PREREG v1.1: anchor = paired sep vs rand (current-protocol frozen
        # quantities 1.4168/1.3558), NOT the stale P4216-era raw meds.
        anc['g_a1'] = True
        sep_chk = {}
        for l, frozen_v in ((34, 1.4168), (39, 1.3558)):
            m, _ = p2.paired_sep(profs['same_2.0'][l][0],
                                 profs['rand_2.0'][l][0])
            sep_chk[f'L{l}'] = abs(m - frozen_v)
        anc['g_a1'] = bool(all(v <= TOL_ANCHOR for v in sep_chk.values()))
        anc['g_a1_dev'] = sep_chk
        curves = {}
        for arm in ('svd1_2.0', 'svd3_2.0', 'svd6_2.0'):
            curves[arm] = {str(l): p2.paired_sep(profs[arm][l][0],
                                                 profs['rand_2.0'][l][0])[0]
                           for l in LAYERS}
        report['secondary']['sep_curves_vs_rand2.0'] = curves
        verdict = ('SMOKE_INVALID_BY_DESIGN' if SMOKE else
                   'INVALID_ANCHORS' if not anc['g_a1'] else
                   'SECONDARY_PANEL_REGISTERED')
        report['verdict'] = {'name': verdict, 'g_a1': anc['g_a1']}
    log(f'VERDICT: {verdict}')

    rname = 'report_smoke.json' if SMOKE else 'report_main.json'
    fname = rname.replace('.json', f'_{MKEY}.json')
    with open(os.path.join(OUT, fname), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=1, default=float)
    np.savez(os.path.join(OUT, f'profiles_{MKEY}.npz'),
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
    ap.add_argument('--analyze', action='store_true')
    ap.add_argument('--model', default='qwen', choices=['qwen', 'glm'])
    args = ap.parse_args()
    global MKEY, LOGF
    MKEY = args.model
    LOGF = os.path.join(OUT, f'smoke_log_{MKEY}.txt' if SMOKE
                        else f'run_log_{MKEY}.txt')
    if args.selftest:
        run_selftest()
    elif args.capture:
        capture()
    elif args.analyze:
        analyze()
    else:
        print('nothing to do')


if __name__ == '__main__':
    main()
