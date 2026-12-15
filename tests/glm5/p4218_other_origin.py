#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4218 OTHER_ORIGIN_TRACE — per-layer origin of the other-row projection
separation (upstream of P4216 STATE_SIDE_PROJECTION_SWAP).

glm side: P4182 frozen states h34..h39 (zero GPU).
qwen side: new capture, P4208 protocol verbatim (INJECT_L=34, LOEO mate
ops, 36 entities x 252 cloze rows, 10 arms), saving per-layer states.

Quantity per layer l: Delta-r = rmsn(h_arm) - rmsn(h_base) projected onto
cand effective rows (gamma * W_cand); per-entity max6 (other) + gold;
paired same-rand separation profile; radial/direct exact decomposition.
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
OUT = os.path.join(RES, 'p4218_other_origin')
MAT20 = os.path.join(RES, 'p4020_cone_src', 'materials.json')
MODEL_DIR = os.path.join(ROOT, 'models', 'hf', 'Qwen3-14B')
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
EPS_Q = 1e-06
EPS_G = 1.5625e-07
INJECT_L = 34
N_LAYERS = 40
LAYERS = list(range(34, 40))
DOSES = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
RAND_DOSES = (0.5, 1.0, 2.0)
BATCH = 48
SEED = 4199
OPSEED = 4036
SMOKE = '--smoke' in sys.argv
CAPTURE = '--capture' in sys.argv
SELFTEST = '--selftest' in sys.argv
LOGF = os.path.join(OUT, 'smoke_log.txt' if SMOKE else 'run_log.txt')

sys.path[:0] = ['tests/gpt5', 'tests/glm5']

# P4216 frozen anchor values (full precision from report_main.json)
FROZEN = {
    'glm': {'same_2.0': 0.8588470372393258, 'rand_2.0': -0.31292409627045327},
    'qwen': {'same_2.0': -0.9986772926559431, 'rand_2.0': 0.29719927918273503},
}
TOL_SAME_SOURCE = 5e-4      # G-A1: same frozen states recomputed
TOL_BF16_MED = 0.02         # G-A2: cross-process bf16 (P4212 G-A1b)
TOL_IDENTITY = 1e-6         # G-A3: in-process mathematical identity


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
    """per-entity max over 6 other components + gold component."""
    n = proj.shape[0]
    gi = np.arange(n)
    om = np.ones((n, 7), bool)
    om[gi, gold_j] = False
    return proj[om].reshape(n, 6).max(1), proj[gi, gold_j]


def paired_sep(max6_same, max6_rand):
    d = max6_same - max6_rand
    if np.abs(d).max() == 0:
        return float(np.median(d)), 1.0
    w = stats.wilcoxon(d, alternative='two-sided')
    return float(np.median(d)), float(w.pvalue)


def radial_decompose(ha, hb, eps):
    """Delta-r = (1/rms_a)*Delta-h + (1/rms_a - 1/rms_b)*h_base (exact)."""
    ra = np.sqrt((ha ** 2).mean(-1, keepdims=True) + eps)
    rb = np.sqrt((hb ** 2).mean(-1, keepdims=True) + eps)
    direct = (ha - hb) / ra
    radial = (1.0 / ra - 1.0 / rb) * hb
    recon = direct + radial
    dr = ha / ra - hb / rb
    dev = float(np.abs(recon - dr).max())
    return dr, direct, radial, dev


def run_selftest():
    rng = np.random.default_rng(SEED)
    res = {}
    # s1: exact radial/direct decomposition identity
    ha = rng.standard_normal((5, 64)) * 3 + 1
    hb = rng.standard_normal((5, 64))
    _, _, _, dev = radial_decompose(ha, hb, 1e-6)
    res['s1_decompose'] = dev
    assert dev < 1e-10, f's1 {dev}'
    # s2: projection == logit-delta identity (small construction)
    W = rng.standard_normal((7, 64))
    g = rng.standard_normal(64)
    Wre = g[None, :] * W
    lga = rmsn(ha, 1e-6) @ Wre.T   # (5,7)
    lgb = rmsn(hb, 1e-6) @ Wre.T
    dr, _, _, _ = radial_decompose(ha, hb, 1e-6)
    lg_delta_proj = dr @ Wre.T
    dev2 = float(np.abs(lg_delta_proj - (lga - lgb)).max())
    res['s2_proj_identity'] = dev2
    assert dev2 < 1e-9, f's2 {dev2}'
    # s3: Wilcoxon all-zero -> p=1.0
    _, p = paired_sep(np.zeros(6), np.zeros(6))
    res['s3_zero_p'] = p
    assert p == 1.0
    # s4: rmsn scale invariance
    a = rmsn(ha * 7.0, 1e-6)
    b = rmsn(ha, 1e-6)
    dev4 = float(np.abs(a - b).max())
    res['s4_scale'] = dev4
    # scale invariance holds up to the eps term inside sqrt (O(eps/mean h^2))
    assert dev4 < 1e-6, f's4 {dev4}'
    log('selftest PASS: ' + json.dumps(res))
    return res


# ---------------------------------------------------------------------------
# capture (qwen GPU) — P4208 protocol verbatim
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

    e2g, e2c_map_src = None, None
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

    # ops (LOEO mate L39 state diff)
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
                  + Dstate[('ISA', mates[1])] - Dstate[('BASE', mates[1])]
                  ) / 2
    rng_np = np.random.default_rng(OPSEED)
    rand_v = {e: (lambda v: v / np.linalg.norm(v) * float(np.median(
        [np.linalg.norm(ops[x]) for x in es])))(
        rng_np.standard_normal(ops[e].shape[0])) for e in es}
    log('ops reconstructed')

    cloze = [f'{e}是一种{g}' for e in es for g in PARENTS]
    gold_rows = np.array([i * 7 + PARENTS.index(e2g[e])
                          for i, e in enumerate(es)])
    veccloth = {
        'same': np.concatenate([np.tile(ops[e], (7, 1)) for e in es],
                               axis=0),
        'rand': np.concatenate([np.tile(rand_v[e], (7, 1)) for e in es],
                               axis=0),
    }
    log(f'cloze rows={len(cloze)}')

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
    plan = [(arm, d) for arm in ('same', 'rand')
            for d in (DOSES if arm == 'same' else RAND_DOSES)]
    for k, (arm, d) in enumerate(plan):
        caps, lg = run_pass(model, cloze, add_vecs=veccloth[arm], dose=d)
        for l in LAYERS:
            store[f'h{l}_{arm}_{d}'] = caps[f'h{l}'].astype(np.float32)
        lg_store[f'{arm}_{d}'] = lg[gold_rows][:, cand_ids].astype(np.float64)
        log(f'arm {k + 1}/{len(plan)}: {arm}_{d} done '
            f'({time.strftime("%H:%M:%S")})')
    for k, v in lg_store.items():
        store[f'lg_{k}'] = v
    np.savez_compressed(os.path.join(OUT, 'qwen_states_layers.npz'),
                        **store)
    log('capture saved qwen_states_layers.npz')
    return {'g_r0': g_r0, 'r0_pass': bool(g_r0 <= 1e-4)}


# ---------------------------------------------------------------------------
# analyze (zero GPU)
# ---------------------------------------------------------------------------
def analyze():
    e2g, es, gold_j, row_ix = entity_map()
    n = len(es)
    report = {'phase': 4218, 'smoke': SMOKE, 'n_ent': n, 'anchors': {}}
    anchors = report['anchors']

    def other_stats(proj, gold_j_):
        m6, gold = max6_of(proj, gold_j_)
        return m6, gold

    # ---- build effective cand rows per model ------------------------------
    from transformers import AutoTokenizer
    store = {}
    # glm
    Wg, gg = load_two(os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf'))
    tg = AutoTokenizer.from_pretrained(
        os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf'),
        local_files_only=True, trust_remote_code=True)
    cg = np.array([tg.encode(g, add_special_tokens=False)[0]
                   for g in PARENTS])
    store['glm'] = {'W_eff': gg[None, :] * Wg[cg], 'eps': EPS_G,
                    'z': np.load(os.path.join(RES, 'p4182_r5a_gain_dose',
                                              'goldrow_data.npz'))}
    # qwen
    Wq, gq = load_two(MODEL_DIR)
    tq = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True,
                                       trust_remote_code=True)
    cq = np.array([tq.encode(g, add_special_tokens=False)[0]
                   for g in PARENTS])
    store['qwen'] = {'W_eff': gq[None, :] * Wq[cq], 'eps': EPS_Q,
                     'z': np.load(os.path.join(OUT, 'qwen_states_layers.npz'))}

    arm_keys = ([f'same_{d}' for d in DOSES] +
                [f'rand_{d}' for d in RAND_DOSES])
    prof_store = {}
    profiles = {}
    for mod in ('glm', 'qwen'):
        st = store[mod]
        z, W_eff, eps = st['z'], st['W_eff'], st['eps']
        n_state_rows = z[f'h34_base'].shape[0]
        if n_state_rows == n:
            sel = lambda a: a                      # glm main / qwen smoke
        elif n_state_rows == 36:
            sel = lambda a: a[row_ix]              # glm full-table, smoke
        else:
            sel = lambda a: a[z['gold_rows'].astype(int)]  # qwen cloze rows
        hb = {l: sel(z[f'h{l}_base'].astype(np.float64)) for l in LAYERS}
        profiles[mod] = {}
        for key in arm_keys:
            profiles[mod][key] = {}
            for l in LAYERS:
                ha = sel(z[f'h{l}_{key}'].astype(np.float64))
                dr, direct, radial, dev = radial_decompose(ha, hb[l], eps)
                assert dev < 1e-6, f'{mod} {key} L{l} decompose dev {dev}'
                pa = dr @ W_eff.T
                pd_ = direct @ W_eff.T
                pr = radial @ W_eff.T
                m6, gold = other_stats(pa, gold_j)
                m6d, goldd = other_stats(pd_, gold_j)
                m6r, goldr = other_stats(pr, gold_j)
                profiles[mod][key][l] = {
                    'max6': m6, 'gold': gold,
                    'max6_direct': m6d, 'max6_radial': m6r,
                    'radial_share_med': (float(np.median(np.abs(m6r)) /
                                               max(np.abs(np.median(m6)),
                                                   1e-12))),
                }
                prof_store[f'{mod}_{key}_L{l}_proj'] = pa
                prof_store[f'{mod}_{key}_L{l}_max6'] = m6
                prof_store[f'{mod}_{key}_L{l}_gold'] = gold
                prof_store[f'{mod}_{key}_L{l}_max6_radial'] = m6r

    # ---- anchors ----------------------------------------------------------
    # G-A1: glm L39 max6_med vs P4216 frozen (same-source recompute)
    if SMOKE:
        anchors['g_a1'] = 'skipped_smoke'
        log('G-A1 skipped in smoke')
    else:
        g_a1 = True
        for k in ('same_2.0', 'rand_2.0'):
            mine = float(np.median(profiles['glm'][k][39]['max6']))
            ref = FROZEN['glm'][k]
            diff = abs(mine - ref)
            g_a1 &= diff <= TOL_SAME_SOURCE
            log(f'G-A1 glm L39 {k} max6_med={mine:+.5f} vs frozen '
                f'{ref:+.5f} diff={diff:.2e}')
        anchors['g_a1'] = bool(g_a1)
    # G-A2: qwen L39 max6_med vs P4216 frozen (cross-process bf16)
    if SMOKE:
        anchors['g_a2'] = 'skipped_smoke'
        log('G-A2 skipped in smoke')
    else:
        g_a2 = True
        for k in ('same_2.0', 'rand_2.0'):
            mine = float(np.median(profiles['qwen'][k][39]['max6']))
            ref = FROZEN['qwen'][k]
            diff = abs(mine - ref)
            g_a2 &= diff <= TOL_BF16_MED
            log(f'G-A2 qwen L39 {k} max6_med={mine:+.5f} vs frozen '
                f'{ref:+.5f} diff={diff:.2e}')
        anchors['g_a2'] = bool(g_a2)
    # G-A3 (v1.1): numpy recompute of L39 cand logits from stored state
    # vs GPU lg_cand (P4212 G-A1a bf16 tolerance); pure-math identity is
    # covered by selftest s2.
    g_a3 = True
    zq = store['qwen']['z']
    grows_q = zq['gold_rows'].astype(int)
    h39b_q = zq['h39_base'].astype(np.float64)[grows_q]
    rms_b = np.sqrt((h39b_q ** 2).mean(-1, keepdims=True) + EPS_Q)
    for k in ('same_2.0', 'rand_2.0'):
        ha = zq[f'h39_{k}'].astype(np.float64)[grows_q]
        rms_a = np.sqrt((ha ** 2).mean(-1, keepdims=True) + EPS_Q)
        lg_re = (ha / rms_a - h39b_q / rms_b) @ \
            store['qwen']['W_eff'].T
        lg_gpu = zq[f'lg_{k}'] - zq['lg_base']
        d = np.abs(lg_re - lg_gpu)
        g_a3 &= (float(np.median(d)) <= TOL_BF16_MED and
                 float(d.max()) <= 0.31)
        log(f'G-A3 qwen L39 {k} state-recompute vs GPU lg: '
            f'med={np.median(d):.5f} max={d.max():.4f}')
    anchors['g_a3'] = bool(g_a3)

    # ---- separation profiles + emergence ----------------------------------
    sep_tab = {}
    emergence = {}
    for mod in ('glm', 'qwen'):
        sep_tab[mod] = {}
        for pair, ka, kr in (('same@2.0', 'same_2.0', 'rand_2.0'),
                             ('same@1.0', 'same_1.0', 'rand_1.0')):
            for l in LAYERS:
                m, p = paired_sep(profiles[mod][ka][l]['max6'],
                                  profiles[mod][kr][l]['max6'])
                sep_tab[mod][f'{pair}_L{l}'] = {'med': m, 'p': p}
        term = abs(sep_tab[mod]['same@2.0_L39']['med'])
        lstar = None
        for l in LAYERS:
            v = sep_tab[mod][f'same@2.0_L{l}']
            if abs(v['med']) >= 0.5 * term and v['p'] < 0.01:
                lstar = l
                break
        emergence[mod] = lstar
        log(f'{mod}: terminal |med|={term:.4f}, emergence layer l*={lstar}')

    ls = [emergence['glm'], emergence['qwen']]
    if all(x is not None and x >= 38 for x in ls):
        verdict = 'EMERGENT_LATE'
    elif all(x is not None and x <= 36 for x in ls):
        verdict = 'MIDBAND_ACCUMULATION'
    elif None in ls:
        verdict = 'MIXED'
    else:
        verdict = 'MODEL_SPLIT'
    report['verdict'] = verdict
    report['emergence'] = emergence
    report['separation_table'] = {
        k: {kk: {'med': round(vv['med'], 4), 'p': float(f'{vv["p"]:.2e}')}
            for kk, vv in v.items()} for k, v in sep_tab.items()}

    # radial share registry (same@2.0 per layer)
    report['radial_share'] = {
        mod: {f'L{l}': round(profiles[mod]['same_2.0'][l]
                             ['radial_share_med'], 4) for l in LAYERS}
        for mod in ('glm', 'qwen')}
    # gold projection registry (same@2.0 per layer)
    report['gold_proj_med'] = {
        mod: {f'L{l}': round(float(np.median(
            profiles[mod]['same_2.0'][l]['gold'])), 4) for l in LAYERS}
        for mod in ('glm', 'qwen')}

    np.savez_compressed(os.path.join(OUT, 'origin_profiles.npz'),
                        **prof_store)
    with open(os.path.join(OUT, 'report_main.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, indent=1, ensure_ascii=False, default=float)
    log(f'VERDICT: {verdict}  emergence={emergence}')
    return report


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    if SELFTEST:
        run_selftest()
    elif CAPTURE:
        res = capture_qwen()
        with open(os.path.join(OUT, 'report_capture.json'), 'w',
                  encoding='utf-8') as f:
            json.dump(res, f, indent=1)
    else:
        analyze()
