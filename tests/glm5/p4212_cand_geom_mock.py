#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4212 CAND_GEOM_MOCK — causal test of the cand-row crowding hypothesis
(P4210 E6: qwen cand offdiag cos 0.0989 vs glm 0.0533).

--capture : GPU, qwen3-14b, P4208 protocol verbatim; capture h39 states +
            true cand logits for base/same x6/rand x3  ->  h39_states.npz
--analyze : zero GPU; mock readout with orthonormalized (M1) / spread (M2)
            cand rows; glm control from P4182 frozen states.
Verdicts: PASS_CR / ANTI_CR / INSUFFICIENT_GEOM / INSTRUMENT_SUSPECT /
ANCHOR_FAIL.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', '..'))
RES = os.path.join(ROOT, 'tests', 'glm5', 'result')
OUT = os.path.join(RES, 'p4212_cand_geom_mock')
MAT20 = os.path.join(RES, 'p4020_cone_src', 'materials.json')
MODEL_QWEN = os.path.join(ROOT, 'models', 'hf', 'Qwen3-14B')
MODEL_GLM = os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf')
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
INJECT_L = 34
N_LAYERS = 40
DOSES = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
RAND_DOSES = (0.5, 1.0, 2.0)
BATCH = 48
SEED = 4199
OPSEED = 4036
EPS_Q = 1e-06          # qwen rms eps (P4208)
EPS_G = 1.5625e-07     # glm rms eps (P4205)
TOL_BF16_MED = 0.02    # P4182 cross-process calibration
TOL_BF16_MAX = 0.31
TOL_BIT = 1e-6
S_SWAP_TRUE = -1.297   # P4208 frozen: -1.0 - (+0.297)
S_GLM_TRUE = 1.187     # P4205 frozen: 0.867 - (-0.32)
GATE_D = 0.5 * abs(S_SWAP_TRUE)   # 0.6485
SMOKE = '--smoke' in sys.argv
MODE = 'capture' if '--capture' in sys.argv else 'analyze'

sys.path[:0] = ['tests/gpt5', 'tests/glm5']


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    tag = 'smoke_log.txt' if SMOKE else 'run_log.txt'
    with open(os.path.join(OUT, tag), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def sha256(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def load_entities():
    m20 = json.loads(open(MAT20, encoding='utf-8').read())
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    e2c = {p['e']: p['c'] for p in m20['pairs']}
    es = sorted(e2c)
    if SMOKE:
        keep_c = {'上衣', '裤子', '弦乐器', '管乐器'}
        es = [e for e in es if e2c[e] in keep_c]
    return e2g, e2c, es


def ortho_rows(W):
    """Gram-Schmidt on rows (PARENTS order), rescale to original norms."""
    norms0 = np.linalg.norm(W, axis=1)
    Q = []
    for i in range(W.shape[0]):
        v = W[i].astype(np.float64).copy()
        for q in Q:
            v = v - (v @ q) * q
        Q.append(v / (np.linalg.norm(v) + 1e-12))
    Q = np.stack(Q)
    return Q * norms0[:, None]


def spread_rows(W, iters=60, lam=0.5):
    """Iterative angular repulsion, halve mean pairwise cos; keep norms."""
    norms0 = np.linalg.norm(W, axis=1)
    U = W / (norms0[:, None] + 1e-12)
    iu = np.triu_indices(W.shape[0], 1)
    target = float(np.median((U @ U.T)[iu])) * 0.5
    for _ in range(iters):
        C = U @ U.T
        if float(np.median(C[iu])) <= target:
            break
        for i in range(U.shape[0]):
            others = np.delete(U, i, axis=0)
            c = others @ U[i]                       # (m,) cos with row i
            proj_vec = others.T @ c                 # (d,) vector sum
            U[i] = U[i] - lam * proj_vec
            U[i] /= (np.linalg.norm(U[i]) + 1e-12)
    return U * norms0[:, None], float(np.median((U @ U.T)[iu]))


def mock_margins(h_arm, h_base, Wg_mock, gamma, eps, gold_j):
    """(n,7) mock logits -> margins dict (P4208 formula)."""
    def rd(h):
        rms = np.sqrt((h ** 2).mean(-1, keepdims=True) + eps)
        return (h / rms) * gamma[None, :] @ Wg_mock.T

    lg_arm, lg_base = rd(h_arm), rd(h_base)
    dl = lg_arm - lg_base
    gi = np.arange(dl.shape[0])
    oth_mask = np.ones(dl.shape, bool)
    oth_mask[gi, gold_j] = False
    gold = dl[gi, gold_j]
    maxoth = dl[oth_mask].reshape(dl.shape[0], dl.shape[1] - 1).max(1)
    return {'gold_med': round(float(np.median(gold)), 3),
            'maxother_med': round(float(np.median(maxoth)), 3),
            'maxother_pos': bool(np.median(maxoth) > 0)}


# ============================== CAPTURE ==================================
def capture():
    from p3962_d2_qwen14_cross import build_batch      # noqa: E402
    from kv_bf_qwen14 import Engine                    # noqa: E402

    e2g, e2c, es = load_entities()
    model = Engine()
    tok = model.tok
    cand_ids = [tok.encode(g, add_special_tokens=False)[0] for g in PARENTS]
    assert len(set(cand_ids)) == 7
    log(f'capture start entities={len(es)} width={model.width}')

    cloze = [f'{e}是一种{g}' for e in es for g in PARENTS]
    gold_rows = np.array([i * 7 + PARENTS.index(e2g[e])
                          for i, e in enumerate(es)])

    # ops reconstruction (P4208 verbatim)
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
    ops = {}
    for e in es:
        mates = [x for x in es if e2c[x] == e2c[e] and x != e]
        ops[e] = (Dstate[('ISA', mates[0])] - Dstate[('BASE', mates[0])]
                  + Dstate[('ISA', mates[1])] - Dstate[('BASE', mates[1])]) / 2
    rng_np = np.random.default_rng(OPSEED)
    rand_v = {e: (lambda v: v / np.linalg.norm(v) * float(np.median(
        [np.linalg.norm(ops[x]) for x in es])))(
        rng_np.standard_normal(ops[e].shape[0])) for e in es}
    log('ops reconstructed')

    def run_pass(add_vecs=None, dose=1.0):
        h39s, lgs = [], []
        with model.t.no_grad():
            for st in range(0, len(cloze), BATCH):
                chunk = cloze[st:st + BATCH]
                ids_list = [tok.encode(s, add_special_tokens=False)
                            for s in chunk]
                ids, vb, pos, mask, width = build_batch(
                    ids_list, pad, 'cuda')
                r = width - 2
                nn = ids.shape[0]
                xb = model.decoder.embed_tokens(ids).cuda()
                ang = model.rope(xb, pos)
                if add_vecs is not None:
                    vt = model.t.from_numpy(np.ascontiguousarray(
                        np.asarray(add_vecs[st:st + BATCH],
                                   dtype=np.float32))).to(xb.device)
                for b in range(N_LAYERS):
                    with model.block(b) as layer:
                        q, k, v = model.qkv(layer, xb, ang)
                        z = model.attention(layer, q, k, v, mask)
                        z = z.reshape(nn, width, -1)
                        pp = xb + layer.self_attn.o_proj(z)
                        h = layer.post_attention_layernorm(pp)
                        hh = model.mlp_hidden(layer, h)
                        xb = pp + layer.mlp.down_proj(hh)
                        if b == INJECT_L - 1 and add_vecs is not None:
                            xb[range(nn), r] += (dose * vt).to(xb.dtype)
                    if b == N_LAYERS - 1:
                        h39s.append(
                            xb[range(nn), r].float().detach().cpu().numpy())
                lg = model.logits(xb[:, r]).float().detach().cpu().numpy()
                assert np.isfinite(lg).all()
                lgs.append(lg)
        return (np.concatenate(h39s), np.concatenate(lgs))

    veccloth = {
        'same': np.concatenate([np.tile(ops[e], (7, 1)) for e in es],
                               axis=0),
        'rand': np.concatenate([np.tile(rand_v[e], (7, 1)) for e in es],
                               axis=0),
    }
    store = {}
    plan = [('base', None)] + [(a, d) for a in ('same', 'rand')
                               for d in (DOSES if a == 'same'
                                         else RAND_DOSES)]
    for arm, d in plan:
        key = 'base' if arm == 'base' else f'{arm}_{d}'
        vecs = None if arm == 'base' else veccloth[arm]
        h39, lg = run_pass(vecs, d if d else 1.0)
        store[f'h39_{key}'] = h39[gold_rows].astype(np.float32)
        store[f'lg_true_{key}'] = lg[gold_rows][:, cand_ids].astype(
            np.float64)
        med = float(np.median(np.abs(store[f'lg_true_{key}'])))
        log(f'{key}: h39 {h39[gold_rows].shape} lg med|.|={med:.3f}')
    np.savez_compressed(os.path.join(OUT, 'h39_states.npz'), **store)
    log(f'capture done, saved h39_states.npz ({len(plan)} arms)')


# ============================== ANALYZE ==================================
def analyze():
    from safetensors.torch import safe_open

    def find_shard(model_dir, key):
        idx = os.path.join(model_dir, 'model.safetensors.index.json')
        m = json.load(open(idx, encoding='utf-8'))['weight_map']
        return os.path.join(model_dir, m[key])

    def load_two(model_dir):
        with safe_open(find_shard(model_dir, 'lm_head.weight'),
                       framework='pt') as f:
            Wg = f.get_tensor('lm_head.weight').float().numpy().astype(
                np.float64)
            gamma = f.get_tensor('model.norm.weight').float().numpy().astype(
                np.float64)
        return Wg, gamma

    e2g, _, es = load_entities()
    n = len(es)
    gold_j = np.array([PARENTS.index(e2g[e]) for e in es])
    # full-table row mapping (P4186 lesson): glm frozen arrays & qwen
    # lg_cand.npz are in sorted-36 entity order.
    m20_all = json.loads(open(MAT20, encoding='utf-8').read())
    es_all = sorted({p['e'] for p in m20_all['pairs']})
    row_ix = np.array([es_all.index(e) for e in es])
    rep = {'phase': 4212, 'smoke': SMOKE, 'n_ent': n}
    anchors = {}
    log(f'analyze start n={n} smoke={SMOKE}')

    # ---------- glm side (frozen states + frozen logits) ------------------
    z = np.load(os.path.join(RES, 'p4182_r5a_gain_dose', 'goldrow_data.npz'))
    Wg_g, gamma_g = load_two(MODEL_GLM)
    from transformers import AutoTokenizer
    tok_g = AutoTokenizer.from_pretrained(MODEL_GLM, local_files_only=True,
                                          trust_remote_code=True)
    cand_ids_g = np.array([tok_g.encode(g, add_special_tokens=False)[0]
                           for g in PARENTS])
    lgb_g = z['logits_base'][row_ix][:, cand_ids_g].astype(np.float64)
    lg_g = {a: z[f'lg_{a}'][row_ix][:, cand_ids_g].astype(np.float64)
            for a in ['same_0.125', 'same_0.25', 'same_0.5', 'same_1.0',
                      'same_2.0', 'same_4.0', 'rand_0.5', 'rand_1.0',
                      'rand_2.0']}

    # G-A2a: margins() implementation vs P4205 E4 (frozen lg arrays)
    def margins_arr(dl):
        gi = np.arange(dl.shape[0])
        oth_mask = np.ones(dl.shape, bool)
        oth_mask[gi, gold_j] = False
        gold = dl[gi, gold_j]
        maxoth = dl[oth_mask].reshape(dl.shape[0], dl.shape[1] - 1).max(1)
        return {'gold_med': float(np.median(gold)),
                'maxother_med': float(np.median(maxoth))}

    r4205 = json.load(open(os.path.join(RES, 'p4205_align_split',
                                        'report_main.json'),
                           encoding='utf-8'))
    g_a2a = None if SMOKE else True
    if not SMOKE:
        for arm, doses in (('same', ['1.0', '2.0']),
                           ('rand', ['0.5', '1.0', '2.0'])):
            for d in doses:
                m = margins_arr(lg_g[f'{arm}_{d}'] - lgb_g)
                ref = r4205['E4_selectivity']['curve'][arm][d]
                g_a2a &= (abs(m['gold_med'] - ref['gold_med']) <= 6e-4 and
                          abs(m['maxother_med']
                              - ref['maxother_med']) <= 6e-4)
        log(f'G-A2a glm margins implementation anchor pass={g_a2a}')
    else:
        log('G-A2a skipped in smoke (subset med vs frozen 36-ent med)')
    anchors['g_a2a'] = g_a2a

    # G-A2b: glm state recompute vs frozen lg cand columns (bf16 tol)
    def rd_glm(h):
        rms = np.sqrt((h ** 2).mean(-1, keepdims=True) + EPS_G)
        return (h / rms) * gamma_g[None, :] @ Wg_g[cand_ids_g].T

    h39b = z['h39_base'][row_ix].astype(np.float64)
    g_a2b, a2b_detail = True, {}
    for key, hkey in [('base', 'h39_base'), ('same_1.0', 'h39_same_1.0'),
                      ('same_2.0', 'h39_same_2.0'), ('rand_2.0',
                                                     'h39_rand_2.0')]:
        lkey = 'logits_base' if key == 'base' else f'lg_{key}'
        lg_frozen = z[lkey][row_ix][:, cand_ids_g].astype(np.float64)
        lg_state = rd_glm(z[hkey][row_ix].astype(np.float64))
        diff = np.abs(lg_state - lg_frozen)
        a2b_detail[key] = {'med': round(float(np.median(diff)), 5),
                           'max': round(float(diff.max()), 4)}
        g_a2b &= (float(np.median(diff)) <= TOL_BF16_MED and
                  float(diff.max()) <= TOL_BF16_MAX)
    anchors['g_a2b'] = {'pass': bool(g_a2b), 'detail': a2b_detail}
    log(f'G-A2b glm state-recompute anchor pass={g_a2b} {a2b_detail}')

    # glm mock M1 + control gate G-C1
    Wg_mock_g = ortho_rows(Wg_g[cand_ids_g])
    glm_S = {}
    for tag, Wm in (('true', Wg_g[cand_ids_g]), ('m1', Wg_mock_g)):
        s2 = mock_margins(z['h39_same_2.0'][row_ix].astype(np.float64),
                          h39b, Wm, gamma_g, EPS_G, gold_j)
        r2 = mock_margins(z['h39_rand_2.0'][row_ix].astype(np.float64),
                          h39b, Wm, gamma_g, EPS_G, gold_j)
        glm_S[tag] = {'S': round(s2['maxother_med'] - r2['maxother_med'], 4),
                      'same@2': s2, 'rand@2': r2}
    s_glm_true = glm_S['true']['S']   # recomputed baseline (v1.1 item 3)
    g_c1 = bool(glm_S['m1']['S'] >= 0.5 * s_glm_true)
    anchors['g_c1'] = {'pass': g_c1, 'detail': glm_S,
                       'gate': round(0.5 * s_glm_true, 4)}
    log(f'G-C1 glm control: true_S={s_glm_true} m1_S={glm_S["m1"]["S"]} '
        f'gate={0.5 * s_glm_true:.4f} pass={g_c1}')
    rep['glm_m1_curves'] = {}
    for arm, doses in (('same', DOSES), ('rand', RAND_DOSES)):
        for d in doses:
            hk = f'h39_{arm}_{d}'
            if hk not in z:
                continue
            rep['glm_m1_curves'][f'{arm}_{d}'] = mock_margins(
                z[hk][row_ix].astype(np.float64), h39b, Wg_mock_g,
                gamma_g, EPS_G, gold_j)

    # ---------- qwen side --------------------------------------------------
    hq = np.load(os.path.join(OUT, 'h39_states.npz'))
    Wg_q, gamma_q = load_two(MODEL_QWEN)
    cand_ids_q = hq['cand_ids'] if 'cand_ids' in hq.files else None
    if cand_ids_q is None:
        from transformers import AutoTokenizer
        tok_q = AutoTokenizer.from_pretrained(MODEL_QWEN,
                                              local_files_only=True,
                                              trust_remote_code=True)
        cand_ids_q = np.array([tok_q.encode(g, add_special_tokens=False)[0]
                               for g in PARENTS])
    lgb_ref = np.load(os.path.join(RES, 'p4208_qwen_selectivity',
                                   'lg_cand.npz'))

    # G-A1a: state-recompute self-consistency (vs same-process GPU logits)
    def rd_qwen(h, Wrows):
        rms = np.sqrt((h ** 2).mean(-1, keepdims=True) + EPS_Q)
        return (h / rms) * gamma_q[None, :] @ Wrows.T

    keys_all = ['base'] + [f'same_{d}' for d in DOSES] + \
        [f'rand_{d}' for d in RAND_DOSES]
    g_a1a, a1a_detail = True, {}
    for key in keys_all:
        lg_state = rd_qwen(hq[f'h39_{key}'].astype(np.float64),
                           Wg_q[cand_ids_q])
        diff = np.abs(lg_state - hq[f'lg_true_{key}'])
        a1a_detail[key] = {'med': round(float(np.median(diff)), 5),
                           'max': round(float(diff.max()), 4)}
        g_a1a &= (float(np.median(diff)) <= TOL_BF16_MED and
                  float(diff.max()) <= TOL_BF16_MAX)
    anchors['g_a1a'] = {'pass': bool(g_a1a), 'detail': a1a_detail}
    log(f'G-A1a qwen state-recompute self-consistency pass={g_a1a}')

    # G-A1b: cross-process reproduction vs P4208 lg_cand
    # rand arms skipped in smoke (rand_v scaling depends on entity set)
    g_a1b, a1b_detail = True, {}
    for key in keys_all:
        if SMOKE and key.startswith('rand'):
            a1b_detail[key] = 'skipped_smoke'
            continue
        lg_state = rd_qwen(hq[f'h39_{key}'].astype(np.float64),
                           Wg_q[cand_ids_q])
        lg_ref = lgb_ref[key][row_ix]
        diff = np.abs(lg_state - lg_ref)
        a1b_detail[key] = {'med': round(float(np.median(diff)), 5),
                           'max': round(float(diff.max()), 4)}
        # v1.2: cross-process injected-arm tolerance = med 0.1 (P4208
        # G-REPRO precedent); ops bf16 noise scales with dose.
        g_a1b &= float(np.median(diff)) <= 0.1
    anchors['g_a1b'] = {'pass': bool(g_a1b), 'detail': a1b_detail}
    log(f'G-A1b qwen cross-process anchor pass={g_a1b}')

    # G-B1: mock M1 on qwen
    Wg_mock_q = ortho_rows(Wg_q[cand_ids_q])
    h39b_q = hq['h39_base'].astype(np.float64)
    qs = {}
    for tag, Wm in (('true', Wg_q[cand_ids_q]), ('m1', Wg_mock_q)):
        s2 = mock_margins(hq['h39_same_2.0'].astype(np.float64), h39b_q, Wm,
                          gamma_q, EPS_Q, gold_j)
        r2 = mock_margins(hq['h39_rand_2.0'].astype(np.float64), h39b_q, Wm,
                          gamma_q, EPS_Q, gold_j)
        s1 = mock_margins(hq['h39_same_1.0'].astype(np.float64), h39b_q, Wm,
                          gamma_q, EPS_Q, gold_j)
        r1 = mock_margins(hq['h39_rand_1.0'].astype(np.float64), h39b_q, Wm,
                          gamma_q, EPS_Q, gold_j)
        qs[tag] = {'S_swap': round(s2['maxother_med'] - r2['maxother_med'],
                                   4),
                   'same@1': s1, 'rand@1': r1, 'same@2': s2, 'rand@2': r2}
    dS = round(qs['m1']['S_swap'] - qs['true']['S_swap'], 4)
    # gate precondition (PREREG): anchors then control, then B1 three-way
    if not (anchors['g_a1a']['pass'] and anchors['g_a1b']['pass'] and
            anchors['g_a2b']['pass']):
        verdict = 'ANCHOR_FAIL'
    elif not anchors['g_c1']['pass']:
        verdict = 'INSTRUMENT_SUSPECT'
    elif dS >= GATE_D:
        verdict = 'PASS_CR'
    elif dS <= -GATE_D:
        verdict = 'ANTI_CR'
    else:
        verdict = 'INSUFFICIENT_GEOM'
    log(f'G-B1 qwen: true S={qs["true"]["S_swap"]} m1 S={qs["m1"]["S_swap"]} '
        f'dS={dS} gate={GATE_D:.4f} -> {verdict}')
    rep['qwen_m1_curves'] = {}
    for arm, doses in (('same', DOSES), ('rand', RAND_DOSES)):
        for d in doses:
            rep['qwen_m1_curves'][f'{arm}_{d}'] = mock_margins(
                hq[f'h39_{arm}_{d}'].astype(np.float64), h39b_q, Wg_mock_q,
                gamma_q, EPS_Q, gold_j)

    # E3: M2 spread (registry)
    Wg_spread_q, med_cos_m2 = spread_rows(Wg_q[cand_ids_q])
    iu = np.triu_indices(7, 1)
    m2 = {}
    for arm, doses in (('same', DOSES), ('rand', RAND_DOSES)):
        for d in doses:
            m2[f'{arm}_{d}'] = mock_margins(
                hq[f'h39_{arm}_{d}'].astype(np.float64), h39b_q, Wg_spread_q,
                gamma_q, EPS_Q, gold_j)
    s2m = mock_margins(hq['h39_same_2.0'].astype(np.float64), h39b_q,
                       Wg_spread_q, gamma_q, EPS_Q, gold_j)
    r2m = mock_margins(hq['h39_rand_2.0'].astype(np.float64), h39b_q,
                       Wg_spread_q, gamma_q, EPS_Q, gold_j)
    rep['e3_m2'] = {'median_cos_after': round(med_cos_m2, 4),
                    'S_swap_m2': round(s2m['maxother_med']
                                       - r2m['maxother_med'], 4),
                    'curves': m2}
    log(f'E3 M2 spread: med_cos={med_cos_m2:.4f} '
        f'S_swap_m2={rep["e3_m2"]["S_swap_m2"]}')

    rep.update({'verdict': verdict, 'anchors': anchors,
                'qwen_true_vs_m1': qs, 'dS': dS, 'gate_d': GATE_D,
                'elapsed_s': None})
    tag = 'smoke' if SMOKE else 'main'
    with open(os.path.join(OUT, f'report_{tag}.json'), 'w',
              encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    if not SMOKE:
        np.savez_compressed(os.path.join(OUT, 'mock_results.npz'),
                            dS=dS)
    log(f'VERDICT: {verdict}')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    if MODE == 'capture':
        capture()
    else:
        t0 = time.time()
        analyze()
        log(f'analyze elapsed {time.time() - t0:.1f}s')
