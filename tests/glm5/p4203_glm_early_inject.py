#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4203 GLM_EARLY_INJECT — glm4-9b injection at L20 (P4182 protocol, INJECT_L
changed to 20, capture L20..39).  Decides layer-band tracking vs fixed late
gate on the glm side (PREREG_v1.md frozen before main).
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
OUT = os.path.join(RES, 'p4203_glm_early_inject')
MAT20 = os.path.join(RES, 'p4020_cone_src', 'materials.json')
P4182 = os.path.join(RES, 'p4182_r5a_gain_dose')
P4040DIR = os.path.join(RES, 'p4040_usep')
N_LAYERS = 40
INJECT_L = 20
BATCH = 72
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
DOSES = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
RAND_DOSES = (0.5, 1.0, 2.0)
EPS = 1.5625e-07
ANA = float(np.sqrt(2.0 / (np.pi * 4096)))     # analytic baseline 0.012468
GATE = 3.0 * ANA                                # 0.037405
SEED = 4203

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3962_d2_qwen14_cross import build_batch  # noqa: E402

SMOKE = '--smoke' in sys.argv
LOGF = os.path.join(OUT, 'smoke_log.txt' if SMOKE else 'run_log.txt')


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def forward_capture(model, ids, pos, mask, width, add_vecs=None, dose=1.0):
    """Blocks 0..INJECT_L-1, inject (all rows, P4040 convention), then tail
    INJECT_L..39 with capture.  Returns (caps dict, logits (nn, vocab) at r)."""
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
            assert bool(vb[:, r].all()), f'col {r} not all content'
            av = None if add_vecs is None else add_vecs[st:st + len(chunk)]
            c, lg = forward_capture(model, ids, pos, mask, width, av, dose)
            for k in caps:
                caps[k].append(c[k])
            lgs.append(lg)
            log(f'  packet {st // BATCH + 1}/'
                f'{(len(sentences) + BATCH - 1) // BATCH}')
    return ({k: np.concatenate(v) for k, v in caps.items()},
            np.concatenate(lgs))


def selftest():
    res = {}
    rng = np.random.RandomState(7)
    # s1: analytic baseline value
    assert abs(ANA - 0.0124669) < 1e-6, ANA
    res['s1_analytic'] = 'ok'
    # s2: signed cos identity on known vectors
    a = rng.standard_normal(64)
    c = float(a @ a / (np.linalg.norm(a) ** 2))
    assert abs(c - 1.0) < 1e-12
    res['s2_cos_identity'] = 'ok'
    # s3: frac computation
    x = np.array([-1.0, -2.0, 0.5])
    assert float(np.mean(x > 0)) == 1 / 3
    res['s3_frac'] = 'ok'
    json.dump(res, open(os.path.join(OUT, 'selftest.json'), 'w',
                        encoding='utf-8'))
    log('selftest PASS: ' + json.dumps(res))
    return res


def main():
    t0 = time.time()
    from kv_bf_glm9 import Engine
    from safetensors.torch import safe_open
    m20 = json.loads(open(MAT20, encoding='utf-8').read())
    e2c = {p['e']: p['c'] for p in m20['pairs']}
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2c)
    if SMOKE:
        keep_c = {'上衣', '裤子'}
        es = [e for e in es if e2c[e] in keep_c]
    model = Engine()
    tok = model.tok
    cand_ids = [tok.encode(g, add_special_tokens=False)[0] for g in PARENTS]
    assert len(set(cand_ids)) == 7
    log(f'entities={len(es)} inject_l={INJECT_L}')

    # gold directions (lm_head rows of the 7 parents) + final norm gamma
    with safe_open(os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf',
                                'model-00004-of-00004.safetensors'),
                   framework='pt') as f:
        Wg = f.get_tensor('lm_head.weight').float().numpy().astype(np.float64)
        gamma = f.get_tensor('model.norm.weight').float().numpy().astype(
            np.float64)
    wg_unit = Wg[cand_ids] / np.linalg.norm(Wg[cand_ids], axis=1,
                                            keepdims=True)

    # ---- ops exactly as P4040/P4182 (LOEO, L39 states, r_off=2) ---------
    sents, keys = [], []
    for e in es:
        sents.append(f'{e}是一种{e2g[e]}。')
        keys.append(('ISA', e))
        sents.append(f'{e}是一种{e2c[e]}。')
        keys.append(('BASE', e))
    Dstate = {}
    with model.t.no_grad():
        pad = model.tok.pad_token_id
        for st in range(0, len(sents), BATCH):
            chunk = sents[st:st + BATCH]
            ids_list = [tok.encode(s, add_special_tokens=False)
                        for s in chunk]
            ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
            r = width - 2
            assert bool(vb[:, r].all())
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
        assert len(mates) >= 2, f'entity {e} has <2 mates in smoke subset'
        ops[e] = (Dstate[('ISA', mates[0])] - Dstate[('BASE', mates[0])]
                  + Dstate[('ISA', mates[1])] - Dstate[('BASE', mates[1])]) / 2
    rng_np = np.random.default_rng(4036)
    rand_v = {e: (lambda v: v / np.linalg.norm(v) * float(np.median(
        [np.linalg.norm(ops[x]) for x in es])))(
        rng_np.standard_normal(ops[e].shape[0])) for e in es}
    log('ops reconstructed')

    # ---- cloze rows exactly as P4040 ------------------------------------
    cloze = [f'{e}是一种{g}' for e in es for g in PARENTS]
    gold_rows = np.array([i * 7 + PARENTS.index(e2g[e])
                          for i, e in enumerate(es)])
    gold_tok = np.array([cand_ids[PARENTS.index(e2g[e])] for e in es])
    gold_j = np.array([PARENTS.index(e2g[e]) for e in es])
    veccloth = {
        'same': np.concatenate([np.tile(ops[e], (7, 1)) for e in es], axis=0),
        'rand': np.concatenate([np.tile(rand_v[e], (7, 1)) for e in es],
                               axis=0)}

    # base pass with capture
    caps0, Lb = run_pass(model, cloze)
    log(f'base done: Lb shape={Lb.shape}')

    # ---- anchors ----------------------------------------------------------
    # G-NAT2 (v1.3): live nat matrix vs frozen P4040 logits_base nat matrix
    # (v1.0 all-positive gate was miscalibrated: frozen data has 5/36 negative
    # gaps, all 家电 members — P4194 lesson, registered in PREREG v1.3)
    Lb_frozen = np.load(os.path.join(P4040DIR, 'logits_base.npy')).astype(
        np.float64)
    nat_fr = Lb_frozen[gold_rows][:, cand_ids]
    nat_lv = Lb[gold_rows][:, cand_ids]
    pear = float(np.corrcoef(nat_lv.ravel(), nat_fr.ravel())[0, 1])
    maxd = float(np.abs(nat_lv - nat_fr).max())
    g_nat = bool(pear >= 0.999 and maxd <= 0.5)
    gap = nat_lv[np.arange(len(es)), gold_j] - np.delete(
        nat_lv, gold_j, axis=1).max(axis=1)
    log(f'G-NAT2: pear={pear:.5f} max|d|={maxd:.3f} '
        f'(frozen min gap={-2.75}) pass={g_nat}')
    # G-R0: same @ dose 0 == base
    caps_z, lg_z = run_pass(model, cloze, add_vecs=veccloth['same'], dose=0.0)
    med_dlg = float(np.median(np.abs(lg_z - Lb)))
    med_dh = float(np.median(np.abs(caps_z[f'h{N_LAYERS - 1}']
                                    - caps0[f'h{N_LAYERS - 1}'])))
    g_r0 = bool(med_dlg <= 0.02 and med_dh <= 1e-3)
    log(f'G-R0: med|dlg|={med_dlg:.5f} med|dh39|={med_dh:.6f} pass={g_r0}')
    # G-FROZEN: base h39 vs P4182 frozen h39_base (full run only)
    g_frz = None
    if not SMOKE:
        zz = np.load(os.path.join(P4182, 'goldrow_data.npz'))
        h39_frozen = zz['h39_base'].astype(np.float64)
        h39_live = caps0[f'h{N_LAYERS - 1}'][gold_rows].astype(np.float64)
        rel = np.linalg.norm(h39_live - h39_frozen, axis=1) / (
            np.linalg.norm(h39_frozen, axis=1) + 1e-12)
        g_frz = bool(np.median(rel) <= 1e-3)
        log(f'G-FROZEN: med rel diff={np.median(rel):.6f} pass={g_frz}')
    if not (g_nat and g_r0 and (g_frz is None or g_frz)):
        log('ANCHOR FAIL — abort before arms')
        rep = {'phase': 4203, 'smoke': SMOKE, 'anchors':
               {'g_nat': g_nat, 'g_r0': g_r0, 'g_frozen': g_frz},
               'verdict': 'ANCHOR_FAIL'}
        json.dump(rep, open(os.path.join(OUT, 'report_main.json'), 'w',
                            encoding='utf-8'), indent=1)
        return

    # ---- arms ---------------------------------------------------------------
    arms = {}
    for d in DOSES:
        caps, lg = run_pass(model, cloze, add_vecs=veccloth['same'], dose=d)
        arms[('same', d)] = (caps, lg)
        log(f'same {d} done')
    for d in RAND_DOSES:
        caps, lg = run_pass(model, cloze, add_vecs=veccloth['rand'], dose=d)
        arms[('rand', d)] = (caps, lg)
        log(f'rand {d} done')

    # ---- signed cos profile (P4194 convention) -----------------------------
    layers = list(range(INJECT_L, N_LAYERS))
    SC = {a: {} for a in ('same', 'rand')}
    FR = {a: {} for a in ('same', 'rand')}
    DLOG = {}
    for (arm, d), (caps, lg) in arms.items():
        dl = np.array([float(lg[r, gt] - Lb[r, gt])
                       for r, gt in zip(gold_rows, gold_tok)])
        DLOG[(arm, d)] = dl
        log(f'{arm} d={d}: gold dlog med={np.median(dl):+.3f}')
    for l in layers:
        hnb = caps0[f'h{l}'][gold_rows].astype(np.float64)
        rms_b = np.sqrt((hnb ** 2).mean(-1, keepdims=True) + EPS)
        hb_n = hnb / rms_b * gamma[None, :]
        for arm in ('same', 'rand'):
            for d in (DOSES if arm == 'same' else RAND_DOSES):
                caps, _ = arms[(arm, d)]
                hd = caps[f'h{l}'][gold_rows].astype(np.float64)
                rms_h = np.sqrt((hd ** 2).mean(-1, keepdims=True) + EPS)
                dn = hd / rms_h * gamma[None, :] - hb_n
                ref = wg_unit[gold_j]
                cs = (dn * ref).sum(-1) / (np.linalg.norm(dn, axis=1) + 1e-12)
                SC[arm][(l, d)] = cs
                FR[arm][(l, d)] = float(np.mean(cs > 0))

    def med(a):
        return float(np.median(a))

    signed_med = {arm: {str(l): {str(d): round(med(SC[arm][(l, d)]), 4)
                                 for d in (DOSES if arm == 'same'
                                           else RAND_DOSES)}
                        for l in layers} for arm in ('same', 'rand')}
    frac_pos = {arm: {str(l): {str(d): round(FR[arm][(l, d)], 2)
                               for d in (DOSES if arm == 'same'
                                         else RAND_DOSES)}
                      for l in layers} for arm in ('same', 'rand')}
    rand_med_signed = {str(l): {str(d): round(med(SC['rand'][(l, d)]), 4)
                                for d in RAND_DOSES} for l in layers}
    dlog_gold_med = {f'{a}_{d}': round(float(np.median(v)), 3)
                     for (a, d), v in DLOG.items()}

    # ---- gates ---------------------------------------------------------------
    # Q1 tracking: L20-23 d4 frac<=0.10 and |signed|>=gate
    q1 = all(FR['same'][(l, 4.0)] <= 0.10
             and abs(med(SC['same'][(l, 4.0)])) >= GATE
             for l in range(20, 24))
    # Q2 specificity: emergent layers same >= 2x |rand signed| same layer d4
    emerg = [l for l in layers
             if abs(signed_med['same'][str(l)]['4.0']) >= GATE]
    q2 = {}
    for l in emerg:
        rs = abs(rand_med_signed[str(l)]['2.0'])
        q2[l] = bool(abs(signed_med['same'][str(l)]['4.0']) >= 2.0 * rs)
    q2_all = all(q2.values()) if q2 else False
    # Q3 positive band: tail layers with frac>0 >= 0.5 at d=0.125
    pos_band = [l for l in layers if FR['same'][(l, 0.125)] >= 0.5]
    if q1:
        verdict = 'TRACKED_GLM_TOO'
    elif [l for l in (38, 39)
          if abs(signed_med['same'][str(l)]['4.0']) >= GATE]:
        verdict = 'FIXED_LATE_GATE_GLM'
    else:
        verdict = 'ABSENT_INVERT'
    if not q2_all and emerg:
        verdict += '_NONSPEC_SUSPECT'
    if pos_band:
        verdict += '_POSITIVE_BAND_PRESENT'
    else:
        verdict += '_NO_BAND'
    log(f'verdict: {verdict}  (Q1={q1} Q2={q2} pos_band={pos_band})')

    rep = {
        'phase': 4203, 'seed': SEED, 'n_ent': len(es), 'smoke': SMOKE,
        'verdict': verdict, 'inject_l': INJECT_L,
        'anchors': {'g_nat': g_nat, 'min_nat_gap': float(gap.min()),
                    'g_r0': g_r0, 'med_dlg_r0': med_dlg,
                    'med_dh39_r0': med_dh, 'g_frozen': g_frz},
        'analytic_gate': round(GATE, 6),
        'Q1_tracking': bool(q1), 'Q2_specific': q2, 'Q2_all': bool(q2_all),
        'Q3_pos_band_layers': pos_band,
        'signed_med': signed_med, 'frac_pos': frac_pos,
        'rand_med_signed': rand_med_signed,
        'dlog_gold_med': dlog_gold_med,
        'elapsed_s': round(time.time() - t0, 1)}
    json.dump(rep, open(os.path.join(OUT, 'report_main.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    np.savez_compressed(os.path.join(OUT, 'signed_cos.npz'),
                        **{f'{a}_{l}_{d}': SC[a][(l, d)]
                           for a in ('same', 'rand') for l in layers
                           for d in (DOSES if a == 'same' else RAND_DOSES)},
                        gold_rows=gold_rows, gold_tok=gold_tok)
    log(f'saved report_main.json ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    selftest()
    main()
