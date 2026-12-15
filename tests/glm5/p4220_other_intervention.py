#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4220 OTHER_COMPONENT_INTERVENTION — intervention-side closure of the
five-link swap causal chain (P4216/P4218 upstream).

Modify the injection vector's other-row coordinates (w.r.t. effective
readout rows U = gamma * W_cand) while keeping the gold coordinate and the
orthogonal complement untouched:
  mod_rand : c_other <- c_other(v_rand[e])   ("rand level")
  mod_zero : c_other <- 0
  mod_flip : c_other <- -c_other(v)
All modified vectors renormalized to ||v_orig||. If the L39 behavioral
separation is causally carried by the injected other-coordinates,
mod_rand should kill the separation (G-B1), mod_zero should go below same
(G-B2), and mod_flip should mirror same around the zero arm (G-B3).

Capture: qwen live, P4218 protocol verbatim (INJECT_L=34, LOEO mate ops
[OPSEED=4036], 36 entities x 252 cloze rows), per-layer states h34..h39
float32 + lg_cand float64 + all injection vectors.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', '..'))
RES = os.path.join(ROOT, 'tests', 'glm5', 'result')
OUT = os.path.join(RES, 'p4220_other_intervention')
MAT20 = os.path.join(RES, 'p4020_cone_src', 'materials.json')
MODEL_DIR = os.path.join(ROOT, 'models', 'hf', 'Qwen3-14B')
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
EPS_Q = 1e-06
INJECT_L = 34
N_LAYERS = 40
LAYERS = list(range(34, 40))
BATCH = 48
SEED = 4220
OPSEED = 4036
SMOKE = '--smoke' in sys.argv
CAPTURE = '--capture' in sys.argv
SELFTEST = '--selftest' in sys.argv
LOGF = os.path.join(OUT, 'smoke_log.txt' if SMOKE else 'run_log.txt')

sys.path[:0] = ['tests/gpt5', 'tests/glm5']

# Frozen baselines (P4216 report_main.json / P4218 report_main.json
# separation_table — PAIRED sep caliber; v1.1 calibration correction:
# v1 mistakenly used difference-of-medians, the paired table is the
# same-caliber authoritative source; verdict direction unchanged)
FROZEN_SAME_20 = -0.9986772926559431     # qwen L39 max6_med same@2.0 (P4216)
FROZEN_RAND_20 = 0.29719927918273503     # qwen L39 max6_med rand@2.0 (P4216)
SEP_L39_20 = -1.5603                     # paired sep(same-rand) L39 @2.0 (P4218 table)
SEP_L34_20 = -2.1697                     # paired sep(same-rand) L34 @2.0 (P4218 table)
TOL_BF16_MED = 0.02
G_M1 = 0.5 * abs(SEP_L34_20)             # 0.934361
G_B1 = 0.5 * abs(SEP_L39_20)             # 0.647939


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def rmsn(h, eps):
    return h / np.sqrt((h ** 2).mean(-1, keepdims=True) + eps)


def load_two(md):
    from safetensors.torch import safe_open
    idx = json.load(open(md + '/model.safetensors.index.json',
                         encoding='utf-8'))['weight_map']
    with safe_open(os.path.join(md, idx['lm_head.weight']),
                   framework='pt') as f:
        W = f.get_tensor('lm_head.weight').float().numpy().astype(np.float64)
        g = f.get_tensor('model.norm.weight').float().numpy().astype(
            np.float64)
    return W, g


def entity_map():
    m20 = json.loads(open(MAT20, encoding='utf-8').read())
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    e2c = {p['e']: p['c'] for p in m20['pairs']}
    es_all = sorted(e2g)
    gold_j_all = np.array([PARENTS.index(e2g[e]) for e in es_all])
    if SMOKE:
        keep_c = {'上衣', '裤子', '弦乐器', '管乐器'}
        row_ix = np.array([i for i, e in enumerate(es_all)
                           if e2c[e] in keep_c])
        es = [es_all[i] for i in row_ix]
        gold_j = gold_j_all[row_ix]
    else:
        row_ix = np.arange(len(es_all))
        es = es_all
        gold_j = gold_j_all
    return e2g, es, gold_j, row_ix


def max6_of(proj, gold_j):
    n = proj.shape[0]
    gi = np.arange(n)
    om = np.ones((n, 7), bool)
    om[gi, gold_j] = False
    return proj[om].reshape(n, 6).max(1), proj[gi, gold_j]


def paired_sep(a, b):
    d = a - b
    if np.abs(d).max() == 0:
        return float(np.median(d)), 1.0
    w = stats.wilcoxon(d, alternative='two-sided')
    return float(np.median(d)), float(w.pvalue)


# ---------------------------------------------------------------------------
# vector construction (shared math, selftest-covered)
# ---------------------------------------------------------------------------
def build_decomp(U):
    """Return coordinate extractor c = (U U^T)^{-1} U @ v and subspace
    reconstructor sub(c) = U^T @ c, for U (7 x W) effective readout rows."""
    G = U @ U.T
    Ginv = np.linalg.inv(G)
    return (lambda v: Ginv @ (U @ v)), (lambda c: U.T @ c)


def build_mod_vectors(ops, rand_v, gold_j, U):
    """Construct mod_rand / mod_zero / mod_flip per entity.
    Returns dict of (n, W) arrays + construction stats."""
    n, W = ops.shape
    coords, sub = build_decomp(U)

    def embed(c6, om):
        full = np.zeros(7)
        full[om] = c6
        return full

    out = {}
    stats_ = {'renorm_maxdev': 0.0, 'gold_relchange_max': 0.0,
              'roundtrip_max': 0.0, 'cother_norm_frac_med': None}
    frac_list = []
    arms = {'mod_rand': [], 'mod_zero': [], 'mod_flip': []}
    for i in range(n):
        v = ops[i].astype(np.float64)
        c = coords(v)
        om = np.ones(7, bool)
        om[gold_j[i]] = False
        c_other = c[om].copy()
        frac_list.append(float(np.linalg.norm(
            sub(embed(c_other, om))) / max(np.linalg.norm(v), 1e-12)))
        mods = {}
        mods['mod_rand'] = coords(rand_v[i])[om].copy()
        mods['mod_zero'] = np.zeros(6)
        mods['mod_flip'] = -c_other
        for name, cm in mods.items():
            v_raw = v - sub(embed(c_other, om)) + sub(embed(cm, om))
            s = np.linalg.norm(v) / max(np.linalg.norm(v_raw), 1e-12)
            vm = v_raw * s
            # construction assertions (exact math, in-process)
            c_check = coords(vm)
            c_target = c * s
            c_target[om] = s * cm
            rt = float(np.abs(c_check - c_target).max())
            scale = max(np.abs(c_target).max(), 1e-9)
            assert rt / scale < 1e-8, f'{name} roundtrip {rt/scale}'
            stats_['roundtrip_max'] = max(stats_['roundtrip_max'],
                                          rt / scale)
            stats_['renorm_maxdev'] = max(stats_['renorm_maxdev'],
                                          abs(s - 1.0))
            stats_['gold_relchange_max'] = max(
                stats_['gold_relchange_max'],
                abs(c_check[gold_j[i]] - c[gold_j[i]]) /
                max(abs(c[gold_j[i]]), 1e-9))
            arms[name].append(vm)
    stats_['cother_norm_frac_med'] = float(np.median(frac_list))
    for name in arms:
        out[name] = np.array(arms[name], dtype=np.float64)
    return out, stats_


def run_selftest():
    rng = np.random.default_rng(SEED)
    res = {}
    # s1: pseudo-inverse decomposition roundtrip + residual orthogonality
    U = rng.standard_normal((7, 64))
    coords, sub = build_decomp(U)
    v = rng.standard_normal(64) * 3 + 1
    c = coords(v)
    resid = v - sub(c)
    dev1 = float(np.abs(U @ resid).max())
    res['s1_residual_orth'] = dev1
    assert dev1 < 1e-10, f's1 {dev1}'
    dev1b = float(np.abs(coords(sub(c)) - c).max())
    res['s1_roundtrip'] = dev1b
    assert dev1b < 1e-10, f's1b {dev1b}'
    # s2: flip/zero construction identity (exact target check per arm)
    gold_j = np.array([3, 1, 6, 2])
    ops = (rng.standard_normal((4, 64)) * 5).astype(np.float64)
    rv = rng.standard_normal((4, 64))
    mods, st2 = build_mod_vectors(ops, rv, gold_j, U)

    def embed7(c6, om):
        full = np.zeros(7)
        full[om] = c6
        return full

    for i in range(4):
        v = ops[i]
        c = coords(v)
        om = np.ones(7, bool)
        om[gold_j[i]] = False
        c_other = c[om]
        for name, cm in (('mod_rand', coords(rv[i])[om]),
                         ('mod_zero', np.zeros(6)), ('mod_flip', -c_other)):
            vm = mods[name][i]
            s = (np.linalg.norm(v) /
                 max(np.linalg.norm(v - sub(embed7(c_other, om)) +
                                    sub(embed7(cm, om))), 1e-12))
            c_target = c * s
            c_target[om] = s * cm
            dev2 = float(np.abs(coords(vm) - c_target).max())
            scale = max(np.abs(c_target).max(), 1e-9)
            assert dev2 / scale < 1e-10, f's2 {name} {dev2/scale}'
            assert abs(np.linalg.norm(vm) - np.linalg.norm(v)) < 1e-8, \
                f's2 norm not restored {name}'
    # zero arm other-coords vanish exactly; flip arm = -s * c_other
    c0 = coords(ops[0])
    om0 = np.ones(7, bool)
    om0[gold_j[0]] = False
    assert np.abs(coords(mods['mod_zero'][0])[om0]).max() < 1e-12
    cf = coords(mods['mod_flip'][0])[om0]
    s_f = (np.linalg.norm(ops[0]) /
           max(np.linalg.norm(ops[0] - sub(embed7(c0[om0], om0)) -
                              sub(embed7(c0[om0], om0))), 1e-12))
    assert np.abs(cf + s_f * c0[om0]).max() < \
        1e-10 * max(np.abs(c0).max(), 1e-9)
    res['s2_max'] = st2['roundtrip_max']
    # s3: Wilcoxon all-zero -> p=1.0
    _, p = paired_sep(np.zeros(6), np.zeros(6))
    res['s3_zero_p'] = p
    assert p == 1.0
    # s4: max6 indexing identity vs direct construction
    proj = rng.standard_normal((5, 7))
    gj = np.array([0, 2, 6, 1, 4])
    m6, gold = max6_of(proj, gj)
    m6_direct = np.array([max(proj[i, [j for j in range(7) if j != gj[i]]])
                          for i in range(5)])
    dev4 = float(np.abs(m6 - m6_direct).max())
    res['s4_max6'] = dev4
    assert dev4 < 1e-12, f's4 {dev4}'
    log('selftest PASS: ' + json.dumps(res))
    return res


# ---------------------------------------------------------------------------
# capture (qwen GPU) — P4218 protocol verbatim + mod arms
# ---------------------------------------------------------------------------
def capture_qwen():
    from p3962_d2_qwen14_cross import build_batch   # noqa: E402
    from kv_bf_qwen14 import Engine                 # noqa: E402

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
            for st in range(0, len(sentences), BATCH):
                chunk = sentences[st:st + BATCH]
                ids_list = [model.tok.encode(s, add_special_tokens=False)
                            for s in chunk]
                ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
                r = width - 2
                assert bool(vb[:, r].all())
                c, lg = forward_capture(model, ids, pos, mask, width,
                                        add_vecs=None if add_vecs is None
                                        else add_vecs[st:st + BATCH],
                                        dose=dose)
                for k in caps:
                    caps[k].append(c[k])
                lgs.append(lg)
        return ({k: np.concatenate(v) for k, v in caps.items()},
                np.concatenate(lgs))

    m20 = json.loads(open(MAT20, encoding='utf-8').read())
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    e2c = {p['e']: p['c'] for p in m20['pairs']}
    es = sorted(e2c)
    if SMOKE:
        keep_c = {'上衣', '裤子', '弦乐器', '管乐器'}
        es = [e for e in es if e2c[e] in keep_c]
    model = Engine()
    tok = model.tok
    cand_ids = [tok.encode(g, add_special_tokens=False)[0] for g in PARENTS]
    assert len(set(cand_ids)) == 7
    log(f'entities={len(es)} width={model.width} layers={N_LAYERS}')
    run_selftest()

    # ops (LOEO mate L39 state diff) — P4218 verbatim
    sents, keys = [], []
    for e in es:
        sents.append(f'{e}是一种{e2g[e]}。')
        keys.append(('ISA', e))
        sents.append(f'{e}是一种{e2c[e]}。')
        keys.append(('BASE', e))
    Dstate = {}
    pad = tok.pad_token_id
    with model.t.no_grad():
        for st in range(0, len(sents), BATCH):
            chunk = sents[st:st + BATCH]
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
        ops_d[e] = (Dstate[('ISA', mates[0])] - Dstate[('BASE', mates[0])]
                    + Dstate[('ISA', mates[1])] - Dstate[('BASE', mates[1])]
                    ) / 2
    rng_np = np.random.default_rng(OPSEED)
    med_norm = float(np.median([np.linalg.norm(ops_d[x]) for x in es]))
    rand_d = {e: (lambda v: v / np.linalg.norm(v) * med_norm)(
        rng_np.standard_normal(ops_d[e].shape[0])) for e in es}
    log('ops reconstructed')

    # effective readout rows + vector modification
    W, g = load_two(MODEL_DIR)
    U = g[None, :] * W[cand_ids]           # (7, W) float64
    gold_j = np.array([PARENTS.index(e2g[e]) for e in es])
    ops = np.array([ops_d[e] for e in es], dtype=np.float64)
    rand_v = np.array([rand_d[e] for e in es], dtype=np.float64)
    mods, cstats = build_mod_vectors(ops, rand_v, gold_j, U)
    log('construction stats: ' + json.dumps({k: (v if not isinstance(
        v, float) else round(v, 8)) for k, v in cstats.items()}))

    cloze = [f'{e}是一种{g}' for e in es for g in PARENTS]
    gold_rows = np.array([i * 7 + PARENTS.index(e2g[e])
                          for i, e in enumerate(es)])

    def cloth(vec_mat):
        return np.concatenate([np.tile(vec_mat[i], (7, 1))
                               for i in range(len(es))], axis=0)

    vec_store = {'ops': ops, 'rand_v': rand_v,
                 'mod_rand': mods['mod_rand'], 'mod_zero': mods['mod_zero'],
                 'mod_flip': mods['mod_flip'], 'gold_j': gold_j,
                 'cstats_renorm_maxdev': cstats['renorm_maxdev'],
                 'cstats_gold_relchange_max': cstats['gold_relchange_max'],
                 'cstats_cother_frac_med': cstats['cother_norm_frac_med']}

    plan = [('same', 2.0), ('same', 1.0), ('rand', 2.0), ('rand', 1.0),
            ('mod_rand', 2.0), ('mod_rand', 1.0), ('mod_zero', 2.0),
            ('mod_flip', 2.0), ('mod_flip', 1.0)]
    arm_vec = {'same': ops, 'rand': rand_v, 'mod_rand': mods['mod_rand'],
               'mod_zero': mods['mod_zero'], 'mod_flip': mods['mod_flip']}

    store = {'gold_rows': gold_rows, 'es': np.array(es, dtype=object),
             'layers': np.array(LAYERS)}
    lg_store = {}
    h_base, lg_base = run_pass(model, cloze)
    for l in LAYERS:
        store[f'h{l}_base'] = h_base[f'h{l}'].astype(np.float32)
    lg_store['base'] = lg_base[gold_rows][:, cand_ids].astype(np.float64)
    # G-R0 dose-0 rerun equivalence
    _, lg_zero = run_pass(model, cloze)
    g_r0 = float(np.abs(lg_zero[gold_rows][:, cand_ids] -
                        lg_store['base']).max())
    log(f'G-R0: max|lg0-lgbase|={g_r0:.2e} pass={g_r0 <= 1e-4}')
    for k, (arm, d) in enumerate(plan):
        caps, lg = run_pass(model, cloze, add_vecs=cloth(arm_vec[arm]),
                            dose=d)
        for l in LAYERS:
            store[f'h{l}_{arm}_{d}'] = caps[f'h{l}'].astype(np.float32)
        lg_store[f'{arm}_{d}'] = lg[gold_rows][:, cand_ids].astype(
            np.float64)
        log(f'arm {k + 1}/{len(plan)}: {arm}_{d} done '
            f'({time.strftime("%H:%M:%S")})')
    for k, v in lg_store.items():
        store[f'lg_{k}'] = v
    np.savez_compressed(os.path.join(OUT, 'qwen_intervention.npz'),
                        **store)
    np.savez_compressed(os.path.join(OUT, 'injection_vectors.npz'),
                        **vec_store)
    log('capture saved qwen_intervention.npz + injection_vectors.npz')
    return {'g_r0': g_r0, 'r0_pass': bool(g_r0 <= 1e-4),
            'cstats': {k: v for k, v in cstats.items()}}


# ---------------------------------------------------------------------------
# analyze (zero GPU)
# ---------------------------------------------------------------------------
def analyze():
    e2g, es, gold_j, row_ix = entity_map()
    n = len(es)
    report = {'phase': 4220, 'smoke': SMOKE, 'n_ent': n, 'anchors': {},
              'gates': {}}
    anchors, gates = report['anchors'], report['gates']

    Wq, gq = load_two(MODEL_DIR)
    from transformers import AutoTokenizer
    tq = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True,
                                       trust_remote_code=True)
    cq = np.array([tq.encode(g, add_special_tokens=False)[0]
                   for g in PARENTS])
    W_eff = gq[None, :] * Wq[cq]
    z = np.load(os.path.join(OUT, 'qwen_intervention.npz'))
    n_state_rows = z['h34_base'].shape[0]
    if n_state_rows == n:
        sel = lambda a: a
    elif n_state_rows == 36:
        sel = lambda a: a[row_ix]
    else:
        sel = lambda a: a[z['gold_rows'].astype(int)]
    grows_q = z['gold_rows'].astype(int)

    arms = ['same_2.0', 'same_1.0', 'rand_2.0', 'rand_1.0',
            'mod_rand_2.0', 'mod_rand_1.0', 'mod_zero_2.0',
            'mod_flip_2.0', 'mod_flip_1.0']
    prof = {}
    prof_store = {}
    hb39 = sel(z['h39_base'].astype(np.float64))
    hb34 = sel(z['h34_base'].astype(np.float64))
    for key in arms:
        prof[key] = {}
        for l in (34, 39):
            ha = sel(z[f'h{l}_{key}'].astype(np.float64))
            hbb = hb34 if l == 34 else hb39
            dr = rmsn(ha, EPS_Q) - rmsn(hbb, EPS_Q)
            proj = dr @ W_eff.T
            m6, gold = max6_of(proj, gold_j)
            prof[key][l] = {'max6': m6, 'gold': gold}
            prof_store[f'{key}_L{l}_max6'] = m6
            prof_store[f'{key}_L{l}_gold'] = gold

    # ---- anchors ----------------------------------------------------------
    if SMOKE:
        anchors['g_a1'] = 'skipped_smoke'
        anchors['g_m1'] = 'skipped_smoke'
        log('G-A1/G-M1 skipped in smoke')
    else:
        a1 = True
        for key, ref in (('same_2.0', FROZEN_SAME_20),
                         ('rand_2.0', FROZEN_RAND_20)):
            mine = float(np.median(prof[key][39]['max6']))
            diff = abs(mine - ref)
            a1 &= diff <= TOL_BF16_MED
            log(f'G-A1 {key} L39 max6_med={mine:+.5f} vs frozen '
                f'{ref:+.5f} diff={diff:.2e}')
        anchors['g_a1'] = bool(a1)
        m, p = paired_sep(prof['mod_rand_2.0'][34]['max6'],
                          prof['rand_2.0'][34]['max6'])
        anchors['g_m1'] = {'med': m, 'p': p,
                           'pass': bool(abs(m) <= G_M1)}
        log(f'G-M1 mod_rand@2.0 L34 sep med={m:+.5f} p={p:.2e} '
            f'(gate |med|<={G_M1:.4f}) pass={abs(m) <= G_M1}')
    g_r0 = json.load(open(os.path.join(OUT, 'report_capture.json'),
                          encoding='utf-8'))['g_r0']
    anchors['g_a2_gr0'] = {'val': g_r0, 'pass': bool(g_r0 <= 1e-4)}
    # G-A3: state-recompute vs GPU lg identity (bf16 tolerance, P4218 G-A3)
    g_a3 = True
    rms_b = np.sqrt((sel(z['h39_base'].astype(np.float64)) ** 2
                     ).mean(-1, keepdims=True) + EPS_Q)
    for key in ('same_2.0', 'mod_rand_2.0'):
        ha = sel(z[f'h39_{key}'].astype(np.float64))
        rms_a = np.sqrt((ha ** 2).mean(-1, keepdims=True) + EPS_Q)
        lg_re = (ha / rms_a - sel(z['h39_base'].astype(np.float64)) /
                 rms_b) @ W_eff.T
        lg_gpu = z[f'lg_{key}'] - z['lg_base']
        d = np.abs(lg_re - lg_gpu)
        g_a3 &= (float(np.median(d)) <= TOL_BF16_MED and
                 float(d.max()) <= 0.31)
        log(f'G-A3 {key} state-recompute vs GPU lg: med={np.median(d):.5f} '
            f'max={d.max():.4f}')
    anchors['g_a3'] = bool(g_a3)

    # ---- gates ------------------------------------------------------------
    def sep(ka, kr, l):
        return paired_sep(prof[ka][l]['max6'], prof[kr][l]['max6'])

    sep_tab = {}
    for l in (34, 39):
        for arm in ('same', 'mod_rand', 'mod_zero', 'mod_flip'):
            m, p = sep(f'{arm}_2.0', 'rand_2.0', l)
            sep_tab[f'{arm}@2.0_L{l}'] = {'med': m, 'p': p}
            log(f'sep {arm}@2.0 vs rand L{l}: med={m:+.5f} p={p:.2e}')
    for d in ('1.0',):
        for arm in ('same', 'mod_rand', 'mod_flip'):
            m, p = sep(f'{arm}_{d}', f'rand_{d}', 39)
            sep_tab[f'{arm}@{d}_L39'] = {'med': m, 'p': p}
            log(f'sep {arm}@{d} vs rand L39: med={m:+.5f} p={p:.2e}')
    report['separation_table'] = {
        k: {'med': round(v['med'], 4), 'p': float(f'{v["p"]:.2e}')}
        for k, v in sep_tab.items()}

    # G-B1 (primary): |sep_mod_rand L39| <= 0.647939
    b1_med = sep_tab['mod_rand@2.0_L39']['med']
    gates['g_b1'] = {'med': b1_med, 'gate': G_B1,
                     'pass': bool(abs(b1_med) <= G_B1)}
    # G-B2: mod_zero below same (paired mod_zero - same < 0)
    dz = prof['mod_zero_2.0'][39]['max6'] - prof['same_2.0'][39]['max6']
    if np.abs(dz).max() == 0:
        bz_med, bz_p = 0.0, 1.0
    else:
        bz_med = float(np.median(dz))
        bz_p = float(stats.wilcoxon(dz, alternative='less').pvalue)
    gates['g_b2'] = {'med': bz_med, 'p': bz_p,
                     'pass': bool(bz_med < 0 and bz_p < 0.05)}
    # G-B3: antisymmetry |(sf-sz)+(ss-sz)| <= 0.5|ss-sz|
    ss = sep_tab['same@2.0_L39']['med']
    sz = sep_tab['mod_zero@2.0_L39']['med']
    sf = sep_tab['mod_flip@2.0_L39']['med']
    denom = ss - sz
    b3 = (abs((sf - sz) + (ss - sz)) <= 0.5 * abs(denom)) if abs(denom) \
        > 1e-12 else False
    gates['g_b3'] = {'ss': ss, 'sz': sz, 'sf': sf, 'pass': bool(b3)}

    # behavior endpoint (lg) registry
    beh = {}
    for arm in ('same', 'mod_rand', 'mod_zero', 'mod_flip'):
        lgc = z[f'lg_{arm}_2.0'] - z['lg_base']
        lgr = z['lg_rand_2.0'] - z['lg_base']
        m6c, _ = max6_of(lgc, gold_j)
        m6r, _ = max6_of(lgr, gold_j)
        m, p = paired_sep(m6c, m6r)
        beh[arm] = {'med': m, 'p': p}
        log(f'behavior (lg) sep {arm}@2.0 vs rand: med={m:+.5f} p={p:.2e}')
    report['behavior_lg_sep'] = {k: {'med': round(v['med'], 4),
                                     'p': float(f'{v["p"]:.2e}')}
                                 for k, v in beh.items()}
    # gold preservation registry
    report['gold_med'] = {
        f'{key}_L{l}': round(float(np.median(prof[key][l]['gold'])), 4)
        for key in arms for l in (34, 39)}

    # ---- verdict ----------------------------------------------------------
    valid = (anchors.get('g_a1') is True and anchors['g_a2_gr0']['pass']
             and anchors['g_a3'] is True)
    m1 = anchors.get('g_m1')
    m1_pass = isinstance(m1, dict) and m1['pass']
    nb = sum([gates['g_b1']['pass'], gates['g_b2']['pass'],
              gates['g_b3']['pass']])
    if not valid or not m1_pass:
        verdict = 'INVALID_INTERVENTION'
    elif gates['g_b1']['pass'] and nb >= 2:
        verdict = 'CHAIN_CLOSED_INTERVENTION'
    elif nb >= 1:
        verdict = 'CHAIN_PARTIAL'
    else:
        verdict = 'CHAIN_FAIL'
    report['verdict'] = verdict
    report['frozen_refs'] = {'sep_l39_20': SEP_L39_20,
                             'sep_l34_20': SEP_L34_20,
                             'g_m1': G_M1, 'g_b1': G_B1}

    np.savez_compressed(os.path.join(OUT, 'intervention_profiles.npz'),
                        **prof_store)
    with open(os.path.join(OUT, 'report_main.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, indent=1, ensure_ascii=False, default=float)
    log(f'VERDICT: {verdict}')
    return report


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    if SELFTEST:
        run_selftest()
    elif CAPTURE:
        res = capture_qwen()
        with open(os.path.join(OUT, 'report_capture.json'), 'w',
                  encoding='utf-8') as f:
            json.dump(res, f, indent=1, default=float)
    else:
        analyze()
