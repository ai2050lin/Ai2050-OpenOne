#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4222 COMPLEMENT_INTERVENTION — second intervention lever: keep the op's
other-row coordinates fixed, replace gold coordinate / orthogonal
complement / both, to identify the carrier of the midband regeneration
found in P4220. glm side replicates P4220 (sign-reversed expectation).

Arms (per entity, decomposition w.r.t. U = gamma*W_cand readout rows):
  mod_flip  : other <- -c_other(op)          (P4220 replication, glm only)
  mod_rand  : other <- c_other(rand)         (P4220 replication, glm only)
  comp_rand : other=op's, gold+complement <- rand's
  comp_only : all 7 coords=op's, complement <- rand's
  gold_swap : only gold coord <- rand's, complement untouched
All renormalized to ||v_op||. Capture per model: base, G-R0 zero dose,
same@2.0, rand@2.0 + arm doses; per-layer states h34..h39 float32,
lg_cand float64, all vectors.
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
OUT = os.path.join(RES, 'p4222_complement_intervention')
MAT20 = os.path.join(RES, 'p4020_cone_src', 'materials.json')
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
N_LAYERS = 40
INJECT_L = 34
LAYERS = list(range(34, 40))
OPSEED = 4036
SEED = 4222

MODELS = {
    'qwen': {'dir': os.path.join(ROOT, 'models', 'hf', 'Qwen3-14B'),
             'engine': 'kv_bf_qwen14', 'eps': 1e-06, 'batch': 48},
    'glm': {'dir': os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf'),
            'engine': 'kv_bf_glm9', 'eps': 1.5625e-07, 'batch': 72},
}

SMOKE = '--smoke' in sys.argv
CAPTURE = '--capture' in sys.argv
SELFTEST = '--selftest' in sys.argv
MODEL = 'qwen' if '--model glm' not in ' '.join(sys.argv) else 'glm'
LOGF = os.path.join(OUT, f'smoke_log_{MODEL}.txt' if SMOKE else
                    f'run_log_{MODEL}.txt')

sys.path[:0] = ['tests/gpt5', 'tests/glm5']

# Frozen baselines (P4216 report / P4218 report separation_table [paired]
# / P4218 origin_profiles gold_med) — first-step discipline check done.
FROZEN = {
    'qwen': {'same_l39': -0.9986772926559431, 'rand_l39': 0.29719927918273503,
             'sep_l34': -2.1697, 'sep_l39': -1.5603,
             'gold_same_l34': -12.7093, 'gold_rand_l34': -6.0113},
    'glm': {'same_l39': 0.858754, 'rand_l39': -0.312891,
            'sep_l34': 1.4168, 'sep_l39': 1.3558,
            'gold_same_l34': -1.0120, 'gold_rand_l34': -1.8524},
}
TOL_BF16_MED = 0.02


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
    es = sorted(e2g)
    if SMOKE:
        keep_c = {'上衣', '裤子', '弦乐器', '管乐器'}
        es = [e for e in es if e2c[e] in keep_c]
    return e2g, e2c, es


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
    return float(np.median(d)), float(stats.wilcoxon(d).pvalue)


# ---------------------------------------------------------------------------
# vector construction
# ---------------------------------------------------------------------------
def build_decomp(U):
    G = U @ U.T
    Ginv = np.linalg.inv(G)
    return (lambda v: Ginv @ (U @ v)), (lambda c: U.T @ c)


def build_vectors(ops, rand_v, gold_j, U, arm_names):
    """Generalized arm construction. arm spec:
       other: op/rand/flip; gold: op/rand; comp: op/rand."""
    n = ops.shape[0]
    coords, sub = build_decomp(U)

    def emb(cpart, mask):
        full = np.zeros(7)
        full[mask] = cpart
        return full

    specs = {'mod_flip': dict(other='flip', gold='op', comp='op'),
             'mod_rand': dict(other='rand', gold='op', comp='op'),
             'comp_rand': dict(other='op', gold='rand', comp='rand'),
             'comp_only': dict(other='op', gold='op', comp='rand'),
             'gold_swap': dict(other='op', gold='rand', comp='op')}
    arms = {a: [] for a in arm_names}
    s_arrs = {a: [] for a in arm_names}
    stats_ = {a: {'s_max': 0.0, 'roundtrip_max': 0.0} for a in arm_names}
    comp_frac = []
    for i in range(n):
        v_op = ops[i].astype(np.float64)
        v_ra = rand_v[i].astype(np.float64)
        c_op = coords(v_op)
        c_ra = coords(v_ra)
        gi = gold_j[i]
        om = np.ones(7, bool)
        om[gi] = False
        comp_frac.append(float(np.linalg.norm(v_op - sub(c_op)) /
                               max(np.linalg.norm(v_op), 1e-12)))
        parts = {
            'other_op': sub(emb(c_op[om], om)),
            'other_rand': sub(emb(c_ra[om], om)),
            'other_flip': sub(emb(-c_op[om], om)),
            'gold_op': sub(emb(np.array([c_op[gi]]),
                               (np.arange(7) == gi))),
            'gold_rand': sub(emb(np.array([c_ra[gi]]),
                                 (np.arange(7) == gi))),
            'sub_all_op': sub(c_op),
            'comp_op': v_op - sub(c_op),
            'comp_rand': v_ra - sub(c_ra),
        }
        targets = {
            'mod_flip': c_op.copy(),
            'mod_rand': c_op.copy(),
            'comp_rand': np.zeros(7),
            'comp_only': c_op.copy(),
            'gold_swap': c_op.copy(),
        }
        targets['mod_flip'][om] = -c_op[om]
        targets['mod_rand'][om] = c_ra[om]
        targets['comp_rand'][gi] = c_ra[gi]
        targets['comp_rand'][om] = c_op[om]
        targets['gold_swap'][gi] = c_ra[gi]
        raws = {
            'mod_flip': v_op - parts['other_op'] + parts['other_flip'],
            'mod_rand': v_op - parts['other_op'] + parts['other_rand'],
            'comp_rand': (parts['other_op'] + parts['gold_rand'] +
                          parts['comp_rand']),
            'comp_only': parts['sub_all_op'] + parts['comp_rand'],
            'gold_swap': v_op - parts['gold_op'] + parts['gold_rand'],
        }
        for a in arm_names:
            sp = specs[a]
            v_raw = raws[a]
            s = np.linalg.norm(v_op) / max(np.linalg.norm(v_raw), 1e-12)
            vm = v_raw * s
            c_chk = coords(vm)
            c_tgt = s * targets[a]
            rt = float(np.abs(c_chk - c_tgt).max())
            scale = max(np.abs(c_tgt).max(), 1e-9)
            assert rt / scale < 1e-8, f'{a} roundtrip {rt/scale}'
            stats_[a]['roundtrip_max'] = max(stats_[a]['roundtrip_max'],
                                             rt / scale)
            stats_[a]['s_max'] = max(stats_[a]['s_max'], abs(s - 1.0))
            s_arrs[a].append(s)
            arms[a].append(vm)
    stats_['comp_frac_med'] = float(np.median(comp_frac))
    return {a: np.array(arms[a], dtype=np.float64) for a in arm_names}, \
        stats_, {a: np.array(s_arrs[a], dtype=np.float64)
                 for a in arm_names}


def run_selftest():
    rng = np.random.default_rng(SEED)
    res = {}
    U = rng.standard_normal((7, 64))
    coords, sub = build_decomp(U)
    v = rng.standard_normal(64) * 3 + 1
    c = coords(v)
    dev1 = float(np.abs(U @ (v - sub(c))).max())
    res['s1_residual_orth'] = dev1
    assert dev1 < 1e-10, f's1 {dev1}'
    assert float(np.abs(coords(sub(c)) - c).max()) < 1e-10
    # s2: five-arm construction identity
    gold_j = np.array([3, 1, 6, 2])
    ops = (rng.standard_normal((4, 64)) * 5).astype(np.float64)
    rv = rng.standard_normal((4, 64))
    arm_names = ['mod_flip', 'mod_rand', 'comp_rand', 'comp_only',
                 'gold_swap']
    mods, st2, s_arrs = build_vectors(ops, rv, gold_j, U, arm_names)
    for i in range(4):
        v_op = ops[i]
        v_ra = rv[i]
        c_op = coords(v_op)
        c_ra = coords(v_ra)
        gi = gold_j[i]
        om = np.ones(7, bool)
        om[gi] = False
        comp_op = v_op - sub(c_op)
        comp_ra = v_ra - sub(c_ra)
        for a in arm_names:
            vm = mods[a][i]
            s = s_arrs[a][i]
            # coordinate target per arm
            tgt = c_op.copy()
            if a == 'mod_flip':
                tgt[om] = -c_op[om]
            elif a == 'mod_rand':
                tgt[om] = c_ra[om]
            elif a == 'comp_rand':
                tgt = np.zeros(7)
                tgt[gi] = c_ra[gi]
                tgt[om] = c_op[om]
            elif a == 'gold_swap':
                tgt[gi] = c_ra[gi]
            dev2 = float(np.abs(coords(vm) - s * tgt).max())
            scale = max(np.abs(s * tgt).max(), 1e-9)
            assert dev2 / scale < 1e-10, f's2 {a} {dev2/scale}'
            assert abs(np.linalg.norm(vm) - np.linalg.norm(v_op)) < 1e-8
            # complement channel check: comp_rand/comp_only <- rand
            # complement; mod_flip/mod_rand/gold_swap <- op complement
            comp_vm = vm - sub(coords(vm))
            comp_ref = comp_ra if a in ('comp_rand', 'comp_only') \
                else comp_op
            dev2c = float(np.abs(comp_vm - s * comp_ref).max())
            assert dev2c < 1e-8, f's2 {a} complement {dev2c}'
    res['s2_max'] = max(v['roundtrip_max'] for k, v in st2.items()
                        if isinstance(v, dict))
    # s3: Wilcoxon all-zero -> p=1.0
    _, p = paired_sep(np.zeros(6), np.zeros(6))
    res['s3_zero_p'] = p
    assert p == 1.0
    # s4: max6 indexing identity
    proj = rng.standard_normal((5, 7))
    gj = np.array([0, 2, 6, 1, 4])
    m6, _ = max6_of(proj, gj)
    m6d = np.array([max(proj[i, [j for j in range(7) if j != gj[i]]])
                    for i in range(5)])
    dev4 = float(np.abs(m6 - m6d).max())
    res['s4_max6'] = dev4
    assert dev4 < 1e-12
    # s5: complement has zero coordinates (exact)
    dev5 = float(np.abs(coords(v - sub(c))).max())
    res['s5_comp_zero'] = dev5
    assert dev5 < 1e-10, f's5 {dev5}'
    log('selftest PASS: ' + json.dumps(res))
    return res


# ---------------------------------------------------------------------------
# capture (per model)
# ---------------------------------------------------------------------------
def capture_model(mkey):
    cfg = MODELS[mkey]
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

    e2g, e2c, es = entity_map()
    model = Engine()
    tok = model.tok
    cand_ids = [tok.encode(g, add_special_tokens=False)[0] for g in PARENTS]
    assert len(set(cand_ids)) == 7
    log(f'[{mkey}] entities={len(es)} width={model.width}')
    run_selftest()

    # ops (LOEO mate L39 state diff) — P4218/P4203 verbatim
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
    rng_np = np.random.default_rng(OPSEED)
    med_norm = float(np.median([np.linalg.norm(ops_d[x]) for x in es]))
    rand_d = {e: (lambda v: v / np.linalg.norm(v) * med_norm)(
        rng_np.standard_normal(ops_d[e].shape[0])) for e in es}
    log(f'[{mkey}] ops reconstructed')

    W, g = load_two(cfg['dir'])
    U = g[None, :] * W[cand_ids]
    gold_j = np.array([PARENTS.index(e2g[e]) for e in es])
    ops = np.array([ops_d[e] for e in es], dtype=np.float64)
    rand_v = np.array([rand_d[e] for e in es], dtype=np.float64)
    if mkey == 'qwen':
        arm_names = ['comp_rand', 'comp_only', 'gold_swap']
        plan = [('same', 2.0), ('rand', 2.0), ('comp_rand', 2.0),
                ('comp_rand', 1.0), ('comp_only', 2.0), ('gold_swap', 2.0)]
    else:
        arm_names = ['mod_flip', 'mod_rand', 'comp_rand', 'comp_only',
                     'gold_swap']
        plan = [('same', 2.0), ('rand', 2.0), ('mod_flip', 2.0),
                ('mod_rand', 2.0), ('comp_rand', 2.0), ('comp_only', 2.0),
                ('gold_swap', 2.0)]
    mods, cstats, s_arrs = build_vectors(ops, rand_v, gold_j, U, arm_names)
    log(f'[{mkey}] construction: ' + json.dumps(
        {k: (round(v['s_max'], 6) if isinstance(v, dict) else round(v, 6))
         for k, v in cstats.items()}))

    cloze = [f'{e}是一种{g_}' for e in es for g_ in PARENTS]
    gold_rows = np.array([i * 7 + PARENTS.index(e2g[e])
                          for i, e in enumerate(es)])

    def cloth(vec_mat):
        return np.concatenate([np.tile(vec_mat[i], (7, 1))
                               for i in range(len(es))], axis=0)

    arm_vec = {'same': ops, 'rand': rand_v}
    arm_vec.update(mods)
    store = {'gold_rows': gold_rows, 'es': np.array(es, dtype=object),
             'layers': np.array(LAYERS)}
    vec_store = {'ops': ops, 'rand_v': rand_v, 'gold_j': gold_j}
    vec_store.update(mods)
    for a in arm_names:
        vec_store[f's_{a}'] = s_arrs[a]
    lg_store = {}
    h_base, lg_base = run_pass(model, cloze)
    for l in LAYERS:
        store[f'h{l}_base'] = h_base[f'h{l}'].astype(np.float32)
    lg_store['base'] = lg_base[gold_rows][:, cand_ids].astype(np.float64)
    _, lg_zero = run_pass(model, cloze)
    g_r0 = float(np.abs(lg_zero[gold_rows][:, cand_ids] -
                        lg_store['base']).max())
    log(f'[{mkey}] G-R0: max|lg0-lgbase|={g_r0:.2e} pass={g_r0 <= 1e-4}')
    for k, (arm, d) in enumerate(plan):
        caps, lg = run_pass(model, cloze, add_vecs=cloth(arm_vec[arm]),
                            dose=d)
        for l in LAYERS:
            store[f'h{l}_{arm}_{d}'] = caps[f'h{l}'].astype(np.float32)
        lg_store[f'{arm}_{d}'] = lg[gold_rows][:, cand_ids].astype(
            np.float64)
        log(f'[{mkey}] arm {k + 1}/{len(plan)}: {arm}_{d} done '
            f'({time.strftime("%H:%M:%S")})')
    for k, v in lg_store.items():
        store[f'lg_{k}'] = v
    np.savez_compressed(os.path.join(OUT, f'{mkey}_states.npz'), **store)
    np.savez_compressed(os.path.join(OUT, f'{mkey}_vectors.npz'),
                        **vec_store)
    log(f'[{mkey}] capture saved')
    return {'g_r0': g_r0, 'r0_pass': bool(g_r0 <= 1e-4),
            'cstats': {k: v for k, v in cstats.items()}}


# ---------------------------------------------------------------------------
# analyze (zero GPU)
# ---------------------------------------------------------------------------
def analyze():
    report = {'phase': 4222, 'smoke': SMOKE, 'anchors': {}, 'gates': {},
              'verdicts': {}}
    from transformers import AutoTokenizer
    prof_all = {}
    for mkey in ('qwen', 'glm'):
        cfg = MODELS[mkey]
        fz = FROZEN[mkey]
        W, g = load_two(cfg['dir'])
        tq = AutoTokenizer.from_pretrained(cfg['dir'], local_files_only=True,
                                           trust_remote_code=True)
        cq = np.array([tq.encode(g_, add_special_tokens=False)[0]
                       for g_ in PARENTS])
        W_eff = g[None, :] * W[cq]
        z = np.load(os.path.join(OUT, f'{mkey}_states.npz'),
                    allow_pickle=True)
        vz = np.load(os.path.join(OUT, f'{mkey}_vectors.npz'))
        gold_j = vz['gold_j'].astype(int)
        grows = z['gold_rows'].astype(int)
        n = len(z['es'])
        arms = [k[3:] for k in z.files if k.startswith('lg_') and
                k != 'lg_base']
        hb = {l: z[f'h{l}_base'].astype(np.float64) for l in LAYERS}
        prof = {}
        prof_store = {}
        for key in arms:
            prof[key] = {}
            for l in LAYERS:
                ha = z[f'h{l}_{key}'].astype(np.float64)
                dr = rmsn(ha, cfg['eps']) - rmsn(hb[l], cfg['eps'])
                proj = dr @ W_eff.T
                proj_e = proj[grows]
                m6e, golde = max6_of(proj_e, gold_j)
                prof[key][l] = {'max6': m6e, 'gold': golde}
                prof_store[f'{key}_L{l}_max6'] = m6e
                prof_store[f'{key}_L{l}_gold'] = golde
        prof_all[mkey] = prof

        # ---- anchors ------------------------------------------------------
        anchors = report['anchors'].setdefault(mkey, {})
        if SMOKE:
            anchors['g_a1'] = 'skipped_smoke'
            anchors['g_m'] = 'skipped_smoke'
        else:
            a1 = True
            for key, ref in (('same_2.0', fz['same_l39']),
                             ('rand_2.0', fz['rand_l39'])):
                mine = float(np.median(prof[key][39]['max6']))
                diff = abs(mine - ref)
                a1 &= diff <= TOL_BF16_MED
                log(f'[{mkey}] G-A1 {key} L39 max6_med={mine:+.5f} vs '
                    f'{ref:+.5f} diff={diff:.2e}')
            anchors['g_a1'] = bool(a1)
            half_gold = 0.5 * abs(fz['gold_same_l34'] - fz['gold_rand_l34'])
            for arm, ref, name in (
                    ('comp_rand_2.0', fz['gold_rand_l34'], 'm1a_comp_rand'),
                    ('gold_swap_2.0', fz['gold_rand_l34'], 'm1a_gold_swap'),
                    ('comp_only_2.0', fz['gold_same_l34'], 'm1b_comp_only')):
                mine = float(np.median(prof[arm][34]['gold']))
                ok = bool(abs(mine - ref) <= half_gold)
                anchors[name] = {'med': round(mine, 4), 'ref': ref,
                                 'half': round(half_gold, 4), 'pass': ok}
                log(f'[{mkey}] {name}: gold_med L34={mine:+.4f} vs '
                    f'{ref:+.4f} (half={half_gold:.4f}) pass={ok}')
        cap_rep = json.load(open(os.path.join(
            OUT, f'report_capture_{mkey}.json'), encoding='utf-8'))
        anchors['g_a2_gr0'] = {'val': cap_rep['g_r0'],
                               'pass': bool(cap_rep['g_r0'] <= 1e-4)}
        g_a3 = True
        h39b = z['h39_base'].astype(np.float64)[grows]
        rms_b = np.sqrt((h39b ** 2).mean(-1, keepdims=True) + cfg['eps'])
        for key in ('same_2.0', 'comp_rand_2.0'):
            ha = z[f'h39_{key}'].astype(np.float64)[grows]
            rms_a = np.sqrt((ha ** 2).mean(-1, keepdims=True) + cfg['eps'])
            lg_re = (ha / rms_a - h39b / rms_b) @ W_eff.T
            d = np.abs(lg_re - (z[f'lg_{key}'] - z['lg_base']))
            g_a3 &= (float(np.median(d)) <= TOL_BF16_MED and
                     float(d.max()) <= 0.31)
        anchors['g_a3'] = bool(g_a3)

        # ---- separations --------------------------------------------------
        gates = report['gates'].setdefault(mkey, {})
        sep_tab = {}
        ref_arm = 'rand_2.0'
        for key in arms:
            for l in (34, 39):
                m, p = paired_sep(prof[key][l]['max6'],
                                  prof[ref_arm][l]['max6'])
                sep_tab[f'{key}_L{l}'] = {'med': m, 'p': p}
                log(f'[{mkey}] sep {key} vs rand L{l}: med={m:+.5f} '
                    f'p={p:.2e}')
        report.setdefault('separation_table', {})[mkey] = {
            k: {'med': round(v['med'], 4), 'p': float(f'{v["p"]:.2e}')}
            for k, v in sep_tab.items()}

        if mkey == 'qwen':
            if SMOKE:
                report['verdicts']['qwen'] = 'skipped_smoke'
                continue
            g_rest = 0.5 * abs(fz['sep_l39'])
            valid = (anchors['g_a1'] is True and
                     anchors['g_a2_gr0']['pass'] and anchors['g_a3'] is True
                     and anchors['m1a_comp_rand']['pass'] and
                     anchors['m1b_comp_only']['pass'] and
                     anchors['m1a_gold_swap']['pass'])
            d1 = abs(sep_tab['comp_rand_2.0_L39']['med']) <= g_rest
            d2a = abs(sep_tab['comp_only_2.0_L39']['med']) <= g_rest
            d2b = abs(sep_tab['gold_swap_2.0_L39']['med']) <= g_rest
            gates.update({'g_d1': {'med': sep_tab['comp_rand_2.0_L39']
                                   ['med'], 'gate': g_rest, 'pass': bool(d1)},
                          'g_d2a': {'med': sep_tab['comp_only_2.0_L39']
                                    ['med'], 'pass': bool(d2a)},
                          'g_d2b': {'med': sep_tab['gold_swap_2.0_L39']
                                    ['med'], 'pass': bool(d2b)}})
            if not valid:
                v_ = 'INVALID_INTERVENTION'
            elif d1 and d2a and d2b:
                v_ = 'REST_CARRIER_BOTH'
            elif d1 and d2a:
                v_ = 'REST_CARRIER_COMPLEMENT'
            elif d1 and d2b:
                v_ = 'REST_CARRIER_GOLD'
            elif d1:
                v_ = 'PARTIAL_D1_ONLY'
            else:
                ss = sep_tab['same_2.0_L39']['med']
                near = (abs(sep_tab['comp_only_2.0_L39']['med'] - ss) <=
                        g_rest and
                        abs(sep_tab['gold_swap_2.0_L39']['med'] - ss) <=
                        g_rest)
                v_ = 'REST_CARRIER_NONE' if near else 'MIXED'
            report['verdicts']['qwen'] = v_
            log(f'[{mkey}] VERDICT: {v_}')
        else:
            if SMOKE:
                report['verdicts']['glm'] = 'skipped_smoke'
                continue
            e2_gate = 0.5 * abs(fz['sep_l34'])
            e3_gate = 0.5 * abs(fz['sep_l39'])
            e1 = (anchors['g_a1'] is True and
                  sep_tab['same_2.0_L39']['med'] > 0)
            e2 = abs(sep_tab['mod_flip_2.0_L34']['med']) <= e2_gate
            e3 = sep_tab['mod_flip_2.0_L39']['med'] >= e3_gate
            e4 = abs(sep_tab['comp_rand_2.0_L39']['med']) <= e3_gate
            gates.update({'g_e1': bool(e1), 'g_e2': bool(e2),
                          'g_e3': bool(e3), 'g_e4': bool(e4)})
            if not (anchors['g_a1'] is True and anchors['g_a2_gr0']['pass']
                    and anchors['g_a3'] is True and
                    anchors['m1a_comp_rand']['pass'] and
                    anchors['m1b_comp_only']['pass'] and
                    anchors['m1a_gold_swap']['pass']):
                v_ = 'INVALID_INTERVENTION'
            elif e1 and e2 and e3:
                v_ = 'REPLICATED_REGENERATION'
            elif e1:
                v_ = 'PARTIAL'
            else:
                v_ = 'FAIL'
            report['verdicts']['glm'] = v_
            log(f'[{mkey}] VERDICT: {v_}')

        np.savez_compressed(os.path.join(
            OUT, f'{mkey}_profiles.npz'), **prof_store)

    with open(os.path.join(OUT, 'report_main.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, indent=1, ensure_ascii=False, default=float)
    log('report saved')
    return report


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    if SELFTEST:
        run_selftest()
    elif CAPTURE:
        res = capture_model(MODEL)
        with open(os.path.join(OUT, f'report_capture_{MODEL}.json'), 'w',
                  encoding='utf-8') as f:
            json.dump(res, f, indent=1, default=float)
    else:
        analyze()
