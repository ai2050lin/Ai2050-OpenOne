#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4206 QWEN_GENERIC_ABSORB — does qwen3-14b show the generic cone
absorption that glm4-9b does (P4205: rand displacement at L34 develops
anti-gold coherent cos at L39, |med|=0.0407, 36/36 negative)?
Rand-arm-only rerun of the P4199 machine; same-arm frozen profile used as
reference.  Verdict: GENERIC_PRESENT / PARTIAL_GENERIC / GENERIC_ABSENT.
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
OUT = os.path.join(RES, 'p4206_qwen_generic_absorb')
MAT20 = os.path.join(RES, 'p4020_cone_src', 'materials.json')
MODEL_DIR = os.path.join(ROOT, 'models', 'hf', 'Qwen3-14B')
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
EPS = 1e-06
INJECT_L = 34
N_LAYERS = 40
DOSES = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
RAND_DOSES = (0.5, 1.0, 2.0)
BATCH = 48
SEED = 4199
OPSEED = 4036
SMOKE = '--smoke' in sys.argv
LOGF = os.path.join(OUT, 'smoke_log.txt' if SMOKE else 'run_log.txt')

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3962_d2_qwen14_cross import build_batch          # noqa: E402
from kv_bf_qwen14 import Engine                        # noqa: E402


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def sha256(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def cos_u(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(a @ b / (na * nb))


def run_selftest(model):
    rng = np.random.default_rng(SEED)
    res = {}
    # s1: build_batch cloze-pad check on real batch
    sents = [f'{e}是一种{g}' for e in ('上衣', '裤子') for g in PARENTS]
    ids_list = [model.tok.encode(s, add_special_tokens=False)
                for s in sents]
    ids, vb, pos, mask, width = build_batch(ids_list, model.tok.pad_token_id,
                                            'cuda')
    r = width - 2
    res['s1_last_real'] = bool(vb[:, r].all())
    assert res['s1_last_real']
    # s2: signed cos numeric check
    a = np.array([3.0, 4.0])
    b = np.array([-3.0, -4.0])
    res['s2_signed'] = abs(cos_u(a, b) + 1.0) < 1e-12
    assert res['s2_signed']
    # s3: dose-0 equivalence (same batch, with/without injection machinery)
    # covered live in main via G-R0; here sanity of width
    res['s3_width'] = width
    log('selftest PASS: ' + json.dumps(res))
    return res


def forward_capture(model, ids, pos, mask, width, add_vecs=None, dose=1.0):
    """Blocks 0..INJECT_L-1, inject at r on all rows, tail capture L34..39."""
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
            caps[f'h{b}'] = xb[range(nn), r].float().detach().cpu().numpy()
    lg = model.logits(xb[:, r]).float().detach().cpu().numpy()
    assert np.isfinite(lg).all(), 'logits not finite'
    return caps, lg


def run_pass(model, sentences, add_vecs=None, dose=1.0):
    t = model.t
    pad = model.tok.pad_token_id
    caps = {f'h{l}': [] for l in range(INJECT_L, N_LAYERS)}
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


def run_main():
    t0 = time.time()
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
    run_selftest(model)

    # ---- ops (LOEO mate L39 state diff, P4040/P4182 convention) --------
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

    # ---- cloze rows -----------------------------------------------------
    cloze = [f'{e}是一种{g}' for e in es for g in PARENTS]
    gold_rows = np.array([i * 7 + PARENTS.index(e2g[e])
                          for i, e in enumerate(es)])
    gold_tok_arr = np.array([cand_ids[PARENTS.index(e2g[e])] for e in es])
    veccloth = {
        'same': np.concatenate([np.tile(ops[e], (7, 1)) for e in es],
                               axis=0),
        'rand': np.concatenate([np.tile(rand_v[e], (7, 1)) for e in es],
                               axis=0),
    }
    log(f'cloze rows={len(cloze)}')

    # ---- passes ----------------------------------------------------------
    h_base, lg_base = run_pass(model, cloze)
    # G-NAT: base nat gap all positive
    nat = np.array([float(lg_base[r, gold_tok_arr[i]])
                    for i, r in enumerate(gold_rows)])
    oth = np.array([[float(lg_base[r, c]) for j, c in enumerate(cand_ids)
                     if j != g]
                    for r, g in zip(gold_rows,
                                    [PARENTS.index(e2g[e]) for e in es])])
    gap = nat - np.median(oth, axis=1)
    g_nat = bool(np.all(gap > 0))
    log(f'G-NAT: min_gap={gap.min():.3f} med={np.median(gap):.3f} '
        f'all_pos={g_nat}')
    # G-R0: dose-0 rerun equivalence (same process, same batch order)
    _, lg_zero = run_pass(model, cloze)
    g_r0 = bool(np.abs(lg_zero - lg_base).max() <= 1e-4)
    log(f'G-R0: max|lg0-lgbase|={np.abs(lg_zero - lg_base).max():.2e} '
        f'pass={g_r0}')

    layers = list(range(INJECT_L, N_LAYERS))
    arms = {}
    dlog_gold = {}
    for arm in ('rand',):
        doses = RAND_DOSES
        for d in doses:
            caps, lg = run_pass(model, cloze, add_vecs=veccloth[arm], dose=d)
            arms[(arm, d)] = caps
            dlog = np.array([float(lg[r, gold_tok_arr[i]])
                             for i, r in enumerate(gold_rows)])
            dlog_gold[f'{arm}_{d}'] = [float(x) for x in dlog]
            log(f'{arm} d={d}: gold dlog med={np.median(dlog):+.3f} '
                f'med|.|={np.median(np.abs(dlog)):.3f}')

    # ---- signed cos profile (P4194 convention) ---------------------------
    # locate lm_head / final-norm shards via index
    import glob  # noqa: F401
    from safetensors.torch import safe_open
    idxf = os.path.join(MODEL_DIR, 'model.safetensors.index.json')
    wmap = json.load(open(idxf, encoding='utf-8'))['weight_map']
    f_lm = os.path.join(MODEL_DIR, wmap['lm_head.weight'])
    with safe_open(f_lm, framework='pt') as f:
        Wg_all = f.get_tensor('lm_head.weight').float().numpy().astype(
            np.float64)
    f_nm = os.path.join(MODEL_DIR, wmap['model.norm.weight'])
    with safe_open(f_nm, framework='pt') as f:
        gamma = f.get_tensor('model.norm.weight').float().numpy().astype(
            np.float64)
    Wg = Wg_all[cand_ids]
    wg_unit = Wg / (np.linalg.norm(Wg, axis=1, keepdims=True) + 1e-12)
    gold_j = [PARENTS.index(e2g[e]) for e in es]

    def signed_cos(caps):
        out = {}
        for l in layers:
            hd = caps[f'h{l}'].astype(np.float64)
            hdb = h_base[f'h{l}'].astype(np.float64)
            # readout-domain delta (P4194 convention: final RMSNorm domain)
            rms_h = np.sqrt((hd[gold_rows] ** 2).mean(-1, keepdims=True)
                            + EPS)
            rms_b = np.sqrt((hdb[gold_rows] ** 2).mean(-1, keepdims=True)
                            + EPS)
            dnn = (hd[gold_rows] / rms_h * gamma[None, :]
                   - hdb[gold_rows] / rms_b * gamma[None, :])
            cs = (dnn * wg_unit[gold_j]).sum(-1) / (
                np.linalg.norm(dnn, axis=1) + 1e-12)
            out[l] = cs
        return out

    SC = {}
    FR = {}
    for (arm, d) in arms:
        sc = signed_cos(arms[(arm, d)])
        for l in layers:
            SC[(l, d)] = sc[l]
            FR[(l, d)] = float(np.mean(sc[l] > 0))
    # G-REPRO: rand@d1 per-layer med|cos| vs P4199 frozen rand_med_abs
    ref = json.load(open(os.path.join(RES, 'p4199_qwen_align_profile',
                                      'report_main.json')))
    g_repro = True
    repro = {}
    for l in layers:
        m = float(np.median(np.abs(SC[(l, 1.0)])))
        r = ref['rand_med_abs'][str(l)]
        repro[str(l)] = {'live': round(m, 4), 'p4199': r}
        if abs(m - r) > 0.01:
            g_repro = False
    log('G-REPRO rand@d1: ' + json.dumps(repro) + f' pass={g_repro}')

    prof = {}
    for l in layers:
        prof[l] = {str(d): round(float(np.median(SC[(l, d)])), 4)
                   for d in RAND_DOSES}
    absprof = {l: {str(d): round(float(np.median(np.abs(SC[(l, d)]))), 4)
                   for d in RAND_DOSES} for l in layers}
    frp = {l: {str(d): round(FR[(l, d)], 2) for d in RAND_DOSES}
           for l in layers}
    for l in layers:
        log(f'L{l} rand signed med: {prof[l]} frac>0: {frp[l]}')

    # ---- verdict per PREREG ----------------------------------------------
    # frozen same@2.0 reference (P4199): L34..39 |med| = .0456 .0435 .0448
    # .0414 .0315 .0243, frac>0 all 0.00
    same2 = {'34': 0.0456, '35': 0.0435, '36': 0.0448, '37': 0.0414,
             '38': 0.0315, '39': 0.0243}
    n_frac = sum(1 for l in layers if FR[(l, 2.0)] <= 0.10)
    m39 = abs(prof[N_LAYERS - 1]['2.0'])
    n_frac_hi = sum(1 for l in layers if FR[(l, 2.0)] >= 0.30)
    small_all = all(absprof[l]['2.0'] < 0.3 * same2[str(l)] for l in layers)
    log(f'gates: n_frac<=0.10 @d2 = {n_frac}/6, |med|@39={m39:.4f} '
        f'(>=0.0122?), n_frac>=0.30 = {n_frac_hi}/6, '
        f'small_all(<0.3x same)={small_all}')
    if n_frac >= 4 and m39 >= 0.0122:
        verdict = 'GENERIC_PRESENT'
    elif small_all or n_frac_hi >= 4:
        verdict = 'GENERIC_ABSENT'
    else:
        verdict = 'PARTIAL_GENERIC'
    # rand dose exponent at L34/L39 (grid 0.5-2.0, short-span caveat)
    betas = {}
    for l in (INJECT_L, N_LAYERS - 1):
        xs = np.log(np.array(RAND_DOSES))
        ys = np.log(np.array([max(absprof[l][str(d)], 1e-9)
                              for d in RAND_DOSES]))
        betas[str(l)] = round(float(np.polyfit(xs, ys, 1)[0]), 3)
    rep = {
        'phase': 4206, 'seed': SEED, 'n_ent': len(es), 'smoke': SMOKE,
        'verdict': verdict,
        'anchors': {'g_nat_all_pos': g_nat, 'min_nat_gap': float(gap.min()),
                    'g_r0_maxdiff': float(np.abs(lg_zero - lg_base).max()),
                    'g_r0': g_r0, 'g_repro': g_repro},
        'g_repro_detail': repro,
        'signed_med': {str(l): prof[l] for l in layers},
        'abs_med': {str(l): absprof[l] for l in layers},
        'frac_pos': {str(l): frp[l] for l in layers},
        'gates_detail': {'n_frac_le_010_d2': n_frac, 'abs_med39_d2': m39,
                         'n_frac_ge_030_d2': n_frac_hi,
                         'small_all_vs_same2': small_all},
        'beta_rand': betas,
        'dlog_gold': dlog_gold,
        'p4199_rand_dlog_ref': {k: v for k, v in
                                ref['dlog_gold'].items()
                                if k.startswith('rand')},
        'elapsed_s': round(time.time() - t0, 1),
    }
    tag = 'smoke' if SMOKE else 'main'
    with open(os.path.join(OUT, f'report_{tag}.json'), 'w',
              encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    if not SMOKE:
        arr = np.zeros((len(layers), len(RAND_DOSES), len(es)))
        for li, l in enumerate(layers):
            for di, d in enumerate(RAND_DOSES):
                arr[li, di] = SC[(l, d)]
        np.savez_compressed(os.path.join(OUT, 'rand_signed_cos.npz'),
                            signed_cos=arr,
                            layers=np.array(layers),
                            doses=np.array(RAND_DOSES),
                            es=np.array(es, dtype='<U16'),
                            gold_rows=gold_rows)
    log(f'verdict: {verdict}; done in {rep["elapsed_s"]:.0f}s')
    return rep


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    run_main()
