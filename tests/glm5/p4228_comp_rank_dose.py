#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4228 COMP_RANK_DOSE — intervention test of what inside the op
complement carries qwen L39 regeneration. Replace the complement with its
population top-k SVD reconstruction (keeps low-rank statistical structure,
drops row-specific directions) vs its tail (comp - top2 recon). Compare
against comp_rand (P4222 replication anchor) and same/rand baselines.

Arms @dose (renormalized to ||v_op||, s recorded):
  same/rand           : anchors (G-A1 vs P4216/P4218 frozen)
  comp_rand @2.0/@1.0 : P4222 anchor (G-A2 vs frozen g_d1.med) + dose ref
  svd1/svd2/svd4/svd6 : complement <- top-k SVD recon row
  tail2               : complement <- comp - top2 recon
Capture: base + G-R0 + 10 passes, states h34..h39 float32, lg float64.
Analyze (zero GPU): profiles, paired seps vs rand, gates, verdict.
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
OUT = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4228_comp_rank_dose')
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
MKEY = 'qwen'
LOGF = os.path.join(OUT, f'smoke_log.txt' if SMOKE else 'run_log.txt')
SEED = 4228
KS = (1, 2, 4, 6)
TAIL_K = 2
N_LAYERS = p2.N_LAYERS
INJECT_L = p2.INJECT_L
LAYERS = p2.LAYERS

# frozen (first-step discipline check done at prereg):
#   P4216/P4218: same_l39/rand_l39 max6_med, sep_l39=-1.5603
#   P4222 report g_d1.med (comp_rand paired sep L39) = -0.39876286325242016
FROZEN_SAME_L39 = -0.9986772926559431
FROZEN_RAND_L39 = 0.29719927918273503
FROZEN_COMP_RAND_MED = -0.39876286325242016
TOL_ANCHOR = 0.02
GATE_KILL = 0.78015          # 0.5 * |sep_l39 frozen|


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def rmsn(h, eps):
    return h / np.sqrt((h ** 2).mean(-1, keepdims=True) + eps)


# ---------------------------------------------------------------------------
# SVD arm construction
# ---------------------------------------------------------------------------
def build_svd_arms_with_gold(ops, U, coords, sub, gold_j, ks=KS,
                             tail_k=TAIL_K):
    """Population SVD of the complement matrix; per-entity top-k recon /
    tail replacement arms. Returns arms dict + s arrays + diagnostics."""
    n = ops.shape[0]
    comp = np.stack([ops[i] - sub(coords(ops[i])) for i in range(n)])
    Uc, sv, Vt = np.linalg.svd(comp, full_matrices=False)
    r = sv.shape[0]
    arms, s_arrs = {}, {}
    diag = {'comp_rank': int(r), 'sv': sv[:7].tolist(),
            'roundtrip_max': 0.0, 'gold_max': 0.0, 'other_max': 0.0,
            'tail_orth_max': 0.0}
    recon_cache = {}
    for k in ks:
        recon_cache[k] = (Uc[:, :k] * sv[:k]) @ Vt[:k]
    recon2 = recon_cache[tail_k]
    diag['tail_orth_max'] = float(np.abs(
        (comp - recon2) @ Vt[:tail_k].T).max())
    for k in list(ks) + [f'tail{tail_k}']:
        vecs, ss = [], []
        for i in range(n):
            v = ops[i]
            base = sub(coords(v))
            repl = (comp[i] - recon2[i]) if k == f'tail{tail_k}' \
                else recon_cache[k][i]
            raw = base + repl
            s = float(np.linalg.norm(v) / max(np.linalg.norm(raw), 1e-12))
            vm = s * raw
            cv, cvm = coords(v), coords(vm)
            gi = gold_j[i]
            om = np.ones(7, bool)
            om[gi] = False
            diag['gold_max'] = max(diag['gold_max'], float(abs(
                cvm[gi] - s * cv[gi])))
            diag['other_max'] = max(diag['other_max'], float(np.abs(
                cvm[om] - s * cv[om]).max()))
            diag['roundtrip_max'] = max(diag['roundtrip_max'], float(
                np.abs((vm - sub(cvm)) - s * repl).max()))
            vecs.append(vm)
            ss.append(s)
        name = f'svd{k}' if not isinstance(k, str) else k
        arms[name] = np.array(vecs)
        s_arrs[name] = np.array(ss)
    return arms, s_arrs, diag


# ---------------------------------------------------------------------------
# selftest (synthetic, exact math)
# ---------------------------------------------------------------------------
def run_selftest():
    res = {}
    rng = np.random.default_rng(SEED)
    U = rng.standard_normal((7, 64))
    coords, sub = p2.build_decomp(U)
    ops = (rng.standard_normal((6, 64)) * 5)
    gold_j = np.full(6, 3)
    # s1: decomp identity residual orthogonal
    v = ops[0]
    c = coords(v)
    resid = v - sub(c)
    dev1 = float(np.abs(resid @ U.T).max())
    res['s1_resid_orth'] = dev1
    assert dev1 < 1e-10, f's1 {dev1}'
    # s2: svd arm identities
    arms, s_arrs, diag = build_svd_arms_with_gold(ops, U, coords, sub,
                                                  gold_j)
    assert diag['roundtrip_max'] < 1e-10, f"s2 roundtrip {diag}"
    assert diag['gold_max'] < 1e-10 and diag['other_max'] < 1e-10, \
        f's2 coords {diag}'
    # complement of svd-k arm equals s * top-k recon of comp rows, and
    # rows of that recon live in top-k rowspace of comp
    comp = np.stack([ops[i] - sub(coords(ops[i])) for i in range(6)])
    Uc, sv, Vt = np.linalg.svd(comp, full_matrices=False)
    for k in (1, 2, 4, 6):
        rec = (Uc[:, :k] * sv[:k]) @ Vt[:k]
        vm = arms[f'svd{k}']
        cm = np.stack([vm[i] - sub(coords(vm[i])) for i in range(6)])
        dev = float(np.abs(cm - (s_arrs[f'svd{k}'][:, None] * rec)).max())
        assert dev < 1e-9, f's2 svd{k} complement {dev}'
        # recon rows orthogonal to complement of recon (rank split);
        # guard: Vt[k:] may be empty when k == rank
        if Vt.shape[0] > k:
            dev2 = float(np.abs(cm @ Vt[k:].T).max())
            assert dev2 < 1e-8, f's2 svd{k} rank leak {dev2}'
    # s3: tail2 complement orthogonal to top-2 rowspace
    vm = arms['tail2']
    cm = np.stack([vm[i] - sub(coords(vm[i])) for i in range(6)])
    dev3 = float(np.abs(cm @ Vt[:2].T).max())
    assert dev3 < 1e-8, f's3 tail orth {dev3}'
    res['s3_tail_orth'] = dev3
    # s4: renorm restores op norm
    for name, arr in arms.items():
        dev4 = float(np.abs(np.linalg.norm(arr, axis=1) -
                            np.linalg.norm(ops, axis=1)).max())
        assert dev4 < 1e-9, f's4 {name} {dev4}'
    # s5: paired_sep zero branch
    z = np.zeros(6)
    m5, p5 = p2.paired_sep(z, z)
    assert p5 == 1.0 and m5 == 0.0
    log('selftest PASS ' + json.dumps({k: (v if isinstance(v, int) else
        float(f'{v:.2e}')) for k, v in res.items()}))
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
    # comp_rand via P4222's own builder (bit-identical construction)
    mods, cstats, s_arrs_p2 = p2.build_vectors(ops, rand_v, gold_j, U,
                                               ['comp_rand'])
    log(f'[{MKEY}] comp_rand construction: ' + json.dumps(
        {k: (round(v, 6) if not isinstance(v, dict) else
             {kk: round(vv, 6) for kk, vv in v.items()})
         for k, v in cstats.items()}))
    svd_arms, s_svd, diag = build_svd_arms_with_gold(ops, U, coords, sub,
                                                     gold_j)
    log(f'[{MKEY}] svd arms diag: ' + json.dumps(
        {k: (round(v, 4) if isinstance(v, float) else v)
         for k, v in diag.items() if k != 'sv'}))

    arm_vec = {'same': ops, 'rand': rand_v, 'comp_rand': mods['comp_rand']}
    arm_vec.update(svd_arms)
    s_store = {'comp_rand': s_arrs_p2['comp_rand']}
    s_store.update({k: s_svd[k] for k in svd_arms})

    plan = [('same', 2.0), ('rand', 2.0), ('comp_rand', 2.0),
            ('comp_rand', 1.0), ('svd1', 2.0), ('svd2', 2.0),
            ('svd4', 2.0), ('svd6', 2.0), ('tail2', 2.0), ('svd6', 1.0)]

    cloze = [f'{e}是一种{g_}' for e in es for g_ in p2.PARENTS]
    gold_rows = np.array([i * 7 + p2.PARENTS.index(e2g[e])
                          for i, e in enumerate(es)])

    def cloth(vec_mat):
        return np.concatenate([np.tile(vec_mat[i], (7, 1))
                               for i in range(len(es))], axis=0)

    store = {'gold_rows': gold_rows, 'es': np.array(es, dtype=object),
             'layers': np.array(LAYERS)}
    vec_store = {'ops': ops, 'rand_v': rand_v, 'gold_j': gold_j,
                 'sv_diag': np.array(diag['sv']),
                 'U_rows': U}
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
    np.savez_compressed(os.path.join(OUT, 'qwen_states.npz'), **store)
    np.savez_compressed(os.path.join(OUT, 'qwen_vectors.npz'), **vec_store)
    log(f'[{MKEY}] capture saved')
    return {'g_r0': g_r0, 'r0_pass': bool(g_r0 <= 1e-4)}


# ---------------------------------------------------------------------------
# analyze (zero GPU)
# ---------------------------------------------------------------------------
def analyze():
    report = {'phase': 4228, 'smoke': SMOKE, 'anchors': {}, 'gates': {},
              'descriptive': {}, 'secondary': {}, 'verdict': {}}
    from transformers import AutoTokenizer
    cfg = p2.MODELS[MKEY]
    W, g = p2.load_two(cfg['dir'])
    tq = AutoTokenizer.from_pretrained(cfg['dir'], local_files_only=True,
                                       trust_remote_code=True)
    cq = np.array([tq.encode(g_, add_special_tokens=False)[0]
                   for g_ in p2.PARENTS])
    U = g[None, :] * W[cq]
    z = np.load(os.path.join(OUT, 'qwen_states.npz'), allow_pickle=True)
    vz = np.load(os.path.join(OUT, 'qwen_vectors.npz'))
    gold_j = vz['gold_j'].astype(int)
    grows = z['gold_rows'].astype(int)
    es = [str(x) for x in z['es']]
    arms = sorted(set(k[3:] for k in z.files
                      if k.startswith('lg_') and k != 'lg_base'))
    hb = {l: z[f'h{l}_base'].astype(np.float64) for l in LAYERS}

    def prof(key, l):
        ha = z[f'h{l}_{key}'].astype(np.float64)
        dr = rmsn(ha, cfg['eps']) - rmsn(hb[l], cfg['eps'])
        proj = dr @ U.T
        m6e, golde = p2.max6_of(proj[grows], gold_j)
        return m6e, golde

    profs = {}
    for key in arms:
        profs[key] = {l: prof(key, l) for l in LAYERS}
    desc = {}
    for key in arms:
        for l in (34, 39):
            desc[f'{key}_L{l}_med'] = float(np.median(profs[key][l][0]))
            desc[f'{key}_L{l}_gold_med'] = float(
                np.median(profs[key][l][1]))
    report['descriptive'] = desc

    # ---- anchors ---------------------------------------------------------
    anc = report['anchors']
    if SMOKE:
        anc['g_a1'] = 'skipped_smoke'
        anc['g_a2'] = 'skipped_smoke'
    else:
        d1 = abs(desc['same_2.0_L39_med'] - FROZEN_SAME_L39)
        d2 = abs(desc['rand_2.0_L39_med'] - FROZEN_RAND_L39)
        anc['g_a1'] = bool(d1 <= TOL_ANCHOR and d2 <= TOL_ANCHOR)
        anc['g_a1_dev'] = [d1, d2]
        d3, p3 = p2.paired_sep(profs['comp_rand_2.0'][39][0],
                               profs['rand_2.0'][39][0])
        anc['g_a2'] = bool(abs(d3 - FROZEN_COMP_RAND_MED) <= TOL_ANCHOR)
        anc['g_a2_dev'] = abs(d3 - FROZEN_COMP_RAND_MED)
        log(f'anchors: g_a1 dev={d1:.3e},{d2:.3e} g_a2 dev='
            f'{anc["g_a2_dev"]:.3e}')

    # ---- primary: paired seps vs rand_2.0 --------------------------------
    prim = {}
    for arm in ('comp_rand_2.0', 'svd1_2.0', 'svd2_2.0', 'svd4_2.0',
                'svd6_2.0', 'tail2_2.0'):
        for l in (34, 39):
            m, p = p2.paired_sep(profs[arm][l][0], profs['rand_2.0'][l][0])
            prim[f'{arm}_L{l}'] = {'med': m, 'p': p,
                                   'killed': bool(abs(m) <= GATE_KILL)}
    report['gates']['primary'] = prim

    # dose consistency: svd6@1.0 vs comp_rand@1.0 (same-dose contrast)
    m_d, p_d = p2.paired_sep(profs['svd6_1.0'][39][0],
                             profs['comp_rand_1.0'][39][0])
    report['secondary']['svd6_1.0_vs_comp_rand_1.0_L39'] = {
        'med': m_d, 'p': p_d}

    # monotonicity in k (|med| at L39)
    mono = {k: abs(prim[f'svd{k}_2.0_L39']['med']) for k in KS}
    report['secondary']['absmed_by_k'] = mono
    report['secondary']['mono_increasing'] = bool(
        all(mono[KS[i]] < mono[KS[i + 1]] for i in range(len(KS) - 1)))

    # svd2 vs tail2 complement dissociation (per-entity cos of L39 delta
    # profiles is out of scope here; report sep contrast)
    report['secondary']['svd2_vs_tail2_L39_meddiff'] = float(
        np.median(profs['svd2_2.0'][39][0] - profs['tail2_2.0'][39][0]))

    # ---- verdict ---------------------------------------------------------
    g_a1 = anc.get('g_a1', True)
    g_a2 = anc.get('g_a2', True)
    if SMOKE:
        verdict = 'SMOKE_INVALID_BY_DESIGN'
    elif not (g_a1 and g_a2):
        verdict = 'INVALID_ANCHORS'
    else:
        svd6_live = not prim['svd6_2.0_L39']['killed']
        tail_live = not prim['tail2_2.0_L39']['killed']
        if not svd6_live and not tail_live:
            verdict = 'NO_LOW_RANK_STRUCTURE'
        elif not svd6_live and tail_live:
            verdict = 'STRUCTURE_IN_TAIL'
        elif svd6_live and not tail_live:
            verdict = 'TOPK_CARRIER'
        else:
            verdict = 'DIFFUSE_CARRY'
    report['verdict'] = {'name': verdict,
                         'g_a1': g_a1 if isinstance(g_a1, bool) else None,
                         'g_a2': g_a2 if isinstance(g_a2, bool) else None}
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
