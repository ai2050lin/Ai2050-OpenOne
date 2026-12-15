#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4208 QWEN_SELECTIVITY — behavioral-side selectivity decomposition on
qwen3-14b (glm P4205 E4/E5 ported).  Rerun base + same 6 doses + rand 3
doses, save per-pass candidate-column logits (252x7) to close the P4199 lg
gap.  Verdict: REAL_GOLD_BOOST / COMPETITIVE_RENORM (+ same-arm signature).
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
OUT = os.path.join(RES, 'p4208_qwen_selectivity')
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
    lg_cand = {}
    plan = [('base', None)] + [(arm, d) for arm in ('same', 'rand')
                               for d in (DOSES if arm == 'same'
                                         else RAND_DOSES)]
    for arm, d in plan:
        if arm == 'base':
            caps, lg = run_pass(model, cloze)
            key = 'base'
        else:
            caps, lg = run_pass(model, cloze, add_vecs=veccloth[arm], dose=d)
            key = f'{arm}_{d}'
        if arm != 'base':
            arms[(arm, d)] = caps
        # save candidate-column logits (252 x 7), gold rows only for size
        lg_cand[key] = lg[gold_rows][:, cand_ids].astype(np.float64)
        dlog = np.array([float(lg[r, gold_tok_arr[i]])
                         for i, r in enumerate(gold_rows)])
        dlog_gold[key] = [float(x) for x in dlog]
        log(f'{key}: gold dlog med={np.median(dlog):+.3f} '
            f'med|.|={np.median(np.abs(dlog)):.3f}')
    # G-REPRO strong anchor: gold dlog med vs P4199 frozen (all arms/doses)
    # NOTE: smoke subset med != frozen 36-ent med; anchor only in main.
    ref = json.load(open(os.path.join(RES, 'p4199_qwen_align_profile',
                                      'report_main.json')))
    g_repro = None if SMOKE else True
    repro = {}
    if not SMOKE:
        for k, v in ref['dlog_gold'].items():
            m_live = float(np.median(dlog_gold[k]))
            m_ref = float(np.median(v))
            repro[k] = {'live': round(m_live, 4), 'p4199': round(m_ref, 4)}
            if abs(m_live - m_ref) > 0.1:
                g_repro = False
        log('G-REPRO all-dose gold med: ' + json.dumps(repro) +
            f' pass={g_repro}')
    else:
        log('G-REPRO skipped in smoke (subset med vs frozen 36-ent med)')
    # baseline cand logits for deltas
    lgb = lg_cand['base']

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
    oth_mask = np.ones((len(es), 7), bool)
    oth_mask[np.arange(len(es)), gold_j] = False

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

    # ---- E1/E2/E3: margin & selectivity decomposition (lg_cand) ----------
    def margins(key):
        dl = lg_cand[key] - lgb                    # (n,7) cand dlog
        gi = np.arange(dl.shape[0])
        gold = dl[gi, gold_j]
        oth = dl[oth_mask]
        maxoth = dl[oth_mask].reshape(dl.shape[0], 6).max(1)
        margin = gold - maxoth
        return {'gold_med': round(float(np.median(gold)), 3),
                'oth_med': round(float(np.median(oth)), 3),
                'maxother_med': round(float(np.median(maxoth)), 3),
                'margin_med': round(float(np.median(margin)), 3),
                'sel_ratio': round(float(abs(np.median(gold))
                                         / max(abs(np.median(oth)), 1e-12)), 2)
                if np.median(oth) != 0 else None,
                'maxother_pos': bool(np.median(maxoth) > 0)}

    curve = {}
    for arm in ('same', 'rand'):
        doses = DOSES if arm == 'same' else RAND_DOSES
        curve[arm] = {str(d): margins(f'{arm}_{d}') for d in doses}
    curve['base'] = margins('base')
    for arm in ('same', 'rand'):
        for d, m in curve[arm].items():
            log(f'{arm}@{d}: {m}')
    log(f'base: ' + json.dumps(curve['base']))

    # maxother crossover per arm
    cross = {}
    for arm in ('same', 'rand'):
        doses = DOSES if arm == 'same' else RAND_DOSES
        xs = [float(d) for d in map(str, doses)
              if not curve[arm][str(d)]['maxother_pos']]
        cross[arm] = min(xs) if xs else None
    log(f'maxother crossover: {cross}')

    # ---- verdict ---------------------------------------------------------
    mb = curve['base']['margin_med']
    m2 = curve['rand']['2.0']['margin_med']
    if m2 > mb:
        verdict = 'REAL_GOLD_BOOST'
    else:
        verdict = 'COMPETITIVE_RENORM'
    # glm-signature check on same arm
    same_sig = {'same_maxother_crossover': cross['same'],
                'same_selective': cross['same'] is None
                or cross['same'] >= 4.0}
    # E3 specific residual (matched doses 1.0/2.0)
    dspec = {}
    for d in ('1.0', '2.0'):
        dls = lg_cand[f'same_{d}'] - lgb
        dlr = lg_cand[f'rand_{d}'] - lgb
        gi = np.arange(dls.shape[0])
        dspec[d] = {'gold_same_minus_rand':
                    round(float(np.median((dls - dlr)[gi, gold_j])), 3),
                    'oth_same_minus_rand':
                    round(float(np.median((dls - dlr)[oth_mask])), 3)}
    d_exps = {}
    for k in ('gold_same_minus_rand', 'oth_same_minus_rand'):
        vals = [abs(dspec[d][k]) for d in ('1.0', '2.0')]
        d_exps[k] = round(float(np.polyfit(np.log([1.0, 2.0]),
                                           np.log(np.array(vals) + 1e-12),
                                           1)[0]), 3)
    log(f'E3 specific residual: {json.dumps(dspec)} exps={d_exps}')

    rep = {
        'phase': 4208, 'seed': SEED, 'n_ent': len(es), 'smoke': SMOKE,
        'verdict': verdict,
        'anchors': {'g_nat_all_pos': g_nat, 'min_nat_gap': float(gap.min()),
                    'g_r0_maxdiff': float(np.abs(lg_zero - lg_base).max()),
                    'g_r0': g_r0, 'g_repro': g_repro},
        'g_repro_detail': repro,
        'margin_curves': curve,
        'maxother_crossover': cross,
        'same_signature': same_sig,
        'E3_specific_residual': {'diff': dspec, 'exponents': d_exps},
        'dlog_gold': dlog_gold,
        'elapsed_s': round(time.time() - t0, 1),
    }
    tag = 'smoke' if SMOKE else 'main'
    with open(os.path.join(OUT, f'report_{tag}.json'), 'w',
              encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    if not SMOKE:
        np.savez_compressed(os.path.join(OUT, 'lg_cand.npz'),
                            **{k: v for k, v in lg_cand.items()},
                            gold_rows=gold_rows, cand_ids=np.array(cand_ids))
    log(f'verdict: {verdict}; done in {rep["elapsed_s"]:.0f}s')
    return rep


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    run_main()
