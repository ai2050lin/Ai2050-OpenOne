#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4204 ABSORB_CURVE — output-cone absorption calibration curve (rand-delta
anti-gold coherence at L39 vs injection depth L20/L26/L34) + positive-band
behavioral specificity (rand@0.125 at L20).  L20 point from P4203 frozen npz,
L34 point from P4182 frozen goldrow_data (zero GPU), L26 point live (GPU).
PREREG: tests/glm5/result/p4204_absorb_curve/PREREG_v1.md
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
OUT = os.path.join(RES, 'p4204_absorb_curve')
MAT20 = os.path.join(RES, 'p4020_cone_src', 'materials.json')
P4182 = os.path.join(RES, 'p4182_r5a_gain_dose')
P4040DIR = os.path.join(RES, 'p4040_usep')
N_LAYERS = 40
BATCH = 72
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
DOSES = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
RAND_DOSES = (0.125, 0.5, 1.0, 2.0)
EPS = 1.5625e-07
ANA = float(np.sqrt(2.0 / (np.pi * 4096)))
GATE = 3.0 * ANA

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3962_d2_qwen14_cross import build_batch  # noqa: E402

SMOKE = '--smoke' in sys.argv
LOGF = os.path.join(OUT, 'smoke_log.txt' if SMOKE else 'run_log.txt')


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def forward_capture(model, ids, pos, mask, width, inject_l,
                    add_vecs=None, dose=1.0):
    t = model.t
    nn = ids.shape[0]
    r = width - 2
    xb = model.decoder.embed_tokens(ids).cuda()
    ang = model.rope(xb, pos)
    for b in range(inject_l):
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
    for b in range(inject_l, N_LAYERS):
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


def run_pass(model, sentences, inject_l, add_vecs=None, dose=1.0):
    t = model.t
    pad = model.tok.pad_token_id
    caps = {f'h{l}': [] for l in range(inject_l, N_LAYERS)}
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
            c, lg = forward_capture(model, ids, pos, mask, width, inject_l,
                                    av, dose)
            for k in caps:
                caps[k].append(c[k])
            lgs.append(lg)
            log(f'  packet {st // BATCH + 1}/'
                f'{(len(sentences) + BATCH - 1) // BATCH}')
    return ({k: np.concatenate(v) for k, v in caps.items()},
            np.concatenate(lgs))


def selftest():
    res = {}
    # s1: verdict classifier on synthetic curves
    def classify(a, b, c):
        if a > b > c and a / max(b, 1e-12) >= 1.5 and b / max(c, 1e-12) >= 1.5:
            return 'ABSORPTION_DEPTH_GRADED'
        if b >= 0.74 * a and a >= 2 * c:
            return 'ABSORPTION_EARLY_SATURATED'
        if abs(b / max(c, 1e-12)) <= 1.5 and b <= 0.5 * a:
            return 'ABSORPTION_LOCAL_EARLY'
        return 'MIXED_PROFILE'
    assert classify(0.06, 0.03, 0.012) == 'ABSORPTION_DEPTH_GRADED'
    assert classify(0.06, 0.05, 0.012) == 'ABSORPTION_EARLY_SATURATED'
    assert classify(0.06, 0.015, 0.012) == 'ABSORPTION_LOCAL_EARLY'
    assert classify(0.06, 0.04, 0.03) == 'MIXED_PROFILE'
    res['s1_classifier'] = 'ok'
    # s2: analytic gate value
    assert abs(ANA - 0.0124669) < 1e-6
    res['s2_analytic'] = 'ok'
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
    es_full = sorted(e2c)
    es = es_full
    if SMOKE:
        keep_c = {'上衣', '裤子'}
        es = [e for e in es if e2c[e] in keep_c]
    row_map = np.array([es_full.index(e) for e in es])
    model = Engine()
    tok = model.tok
    cand_ids = [tok.encode(g, add_special_tokens=False)[0] for g in PARENTS]
    assert len(set(cand_ids)) == 7
    log(f'entities={len(es)}')

    with safe_open(os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf',
                                'model-00004-of-00004.safetensors'),
                   framework='pt') as f:
        Wg = f.get_tensor('lm_head.weight').float().numpy().astype(np.float64)
        gamma = f.get_tensor('model.norm.weight').float().numpy().astype(
            np.float64)
    wg_unit = Wg[cand_ids] / np.linalg.norm(Wg[cand_ids], axis=1,
                                            keepdims=True)

    # ---- ops exactly as P4040/P4182/P4203 -------------------------------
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
        assert len(mates) >= 2
        ops[e] = (Dstate[('ISA', mates[0])] - Dstate[('BASE', mates[0])]
                  + Dstate[('ISA', mates[1])] - Dstate[('BASE', mates[1])]) / 2
    rng_np = np.random.default_rng(4036)
    rand_v = {e: (lambda v: v / np.linalg.norm(v) * float(np.median(
        [np.linalg.norm(ops[x]) for x in es])))(
        rng_np.standard_normal(ops[e].shape[0])) for e in es}
    log('ops reconstructed')

    cloze = [f'{e}是一种{g}' for e in es for g in PARENTS]
    gold_rows = np.array([i * 7 + PARENTS.index(e2g[e])
                          for i, e in enumerate(es)])
    gold_tok = np.array([cand_ids[PARENTS.index(e2g[e])] for e in es])
    gold_j = np.array([PARENTS.index(e2g[e]) for e in es])
    veccloth = {
        'same': np.concatenate([np.tile(ops[e], (7, 1)) for e in es], axis=0),
        'rand': np.concatenate([np.tile(rand_v[e], (7, 1)) for e in es],
                               axis=0)}

    # base pass, capture from L20 (covers L20/L26 analyses)
    caps0, Lb = run_pass(model, cloze, inject_l=20)
    log(f'base done: Lb shape={Lb.shape}')

    # ---- anchors ----------------------------------------------------------
    Lb_frozen = np.load(os.path.join(P4040DIR, 'logits_base.npy')).astype(
        np.float64)
    nat_fr = Lb_frozen[[k * 7 + PARENTS.index(e2g[es_full[k]])
                        for k in row_map]][:, cand_ids]
    nat_lv = Lb[gold_rows][:, cand_ids]
    pear = float(np.corrcoef(nat_lv.ravel(), nat_fr.ravel())[0, 1])
    maxd = float(np.abs(nat_lv - nat_fr).max())
    g_nat = bool(pear >= 0.999 and maxd <= 0.5)
    log(f'G-NAT2: pear={pear:.5f} max|d|={maxd:.3f} pass={g_nat}')
    zz = np.load(os.path.join(P4182, 'goldrow_data.npz'))
    h39_frozen = zz['h39_base'].astype(np.float64)[row_map]
    h39_live = caps0['h39'][gold_rows].astype(np.float64)
    rel = np.linalg.norm(h39_live - h39_frozen, axis=1) / (
        np.linalg.norm(h39_frozen, axis=1) + 1e-12)
    g_frz = bool(np.median(rel) <= 1e-3)
    log(f'G-FROZEN: med rel={np.median(rel):.6f} pass={g_frz}')
    if not (g_nat and g_frz):
        log('ANCHOR FAIL — abort')
        json.dump({'phase': 4204, 'smoke': SMOKE, 'verdict': 'ANCHOR_FAIL',
                   'anchors': {'g_nat': g_nat, 'g_frozen': g_frz}},
                  open(os.path.join(OUT, 'report_main.json'), 'w',
                       encoding='utf-8'), indent=1)
        return

    # ---- L20 stage: rand@2.0 repro anchor + rand@0.125 specificity --------
    caps_r2, lg_r2 = run_pass(model, cloze, inject_l=20,
                              add_vecs=veccloth['rand'], dose=2.0)
    caps_r0125, lg_r0125 = run_pass(model, cloze, inject_l=20,
                                    add_vecs=veccloth['rand'], dose=0.125)
    dlog_r0125 = np.array([float(lg_r0125[r, gt] - Lb[r, gt])
                           for r, gt in zip(gold_rows, gold_tok)])
    log(f'L20 rand@0.125: dlog med={np.median(dlog_r0125):+.3f}')

    # ---- L26 stage: dose0 anchor + same x6 + rand x4 -----------------------
    caps_z26, lg_z26 = run_pass(model, cloze, inject_l=26,
                                add_vecs=veccloth['same'], dose=0.0)
    med_dlg = float(np.median(np.abs(lg_z26 - Lb)))
    med_dh = float(np.median(np.abs(caps_z26['h39'] - caps0['h39'])))
    g_r0 = bool(med_dlg <= 0.02 and med_dh <= 1e-3)
    log(f'G-R0(L26): med|dlg|={med_dlg:.5f} med|dh39|={med_dh:.6f} '
        f'pass={g_r0}')
    if not g_r0:
        log('ANCHOR FAIL (G-R0) — abort')
        json.dump({'phase': 4204, 'smoke': SMOKE, 'verdict': 'ANCHOR_FAIL',
                   'anchors': {'g_nat': g_nat, 'g_frozen': g_frz,
                               'g_r0': g_r0}},
                  open(os.path.join(OUT, 'report_main.json'), 'w',
                       encoding='utf-8'), indent=1)
        return
    arms26 = {}
    for d in DOSES:
        caps, lg = run_pass(model, cloze, inject_l=26,
                            add_vecs=veccloth['same'], dose=d)
        arms26[('same', d)] = (caps, lg)
        log(f'L26 same {d} done')
    for d in RAND_DOSES:
        caps, lg = run_pass(model, cloze, inject_l=26,
                            add_vecs=veccloth['rand'], dose=d)
        arms26[('rand', d)] = (caps, lg)
        log(f'L26 rand {d} done')

    # ---- signed cos helpers -----------------------------------------------
    def signed_med_frac(caps_arm, l, arm_base):
        hd = caps_arm[f'h{l}'][gold_rows].astype(np.float64)
        hnb = arm_base[f'h{l}'][gold_rows].astype(np.float64)
        rms_b = np.sqrt((hnb ** 2).mean(-1, keepdims=True) + EPS)
        rms_h = np.sqrt((hd ** 2).mean(-1, keepdims=True) + EPS)
        dn = hd / rms_h * gamma[None, :] - hnb / rms_b * gamma[None, :]
        cs = (dn * wg_unit[gold_j]).sum(-1) / (
            np.linalg.norm(dn, axis=1) + 1e-12)
        return float(np.median(cs)), float(np.mean(cs > 0))

    def dlog_med(lg):
        return float(np.median([lg[r, gt] - Lb[r, gt]
                                for r, gt in zip(gold_rows, gold_tok)]))

    # G-REPRO: L20 rand@2.0 signed med@L39 vs P4203 frozen (main only;
    # P4203 report is a 36-entity run, smoke subset not comparable)
    sm_r2, fr_r2 = signed_med_frac(caps_r2, 39, caps0)
    p4203 = json.load(open(os.path.join(RES, 'p4203_glm_early_inject',
                                        'report_main.json')))
    ref = p4203['rand_med_signed']['39']['2.0']
    g_repro = ('skip' if SMOKE
               else bool(abs(sm_r2 - ref) <= 0.01))
    log(f'G-REPRO: L20 rand@2.0 signed39 live={sm_r2:+.4f} '
        f'p4203={ref:+.4f} pass={g_repro}')
    if g_repro is False:
        log('ANCHOR FAIL (G-REPRO) — abort')
        json.dump({'phase': 4204, 'smoke': SMOKE, 'verdict': 'ANCHOR_FAIL',
                   'anchors': {'g_nat': g_nat, 'g_frozen': g_frz,
                               'g_r0': g_r0, 'g_repro': g_repro}},
                  open(os.path.join(OUT, 'report_main.json'), 'w',
                       encoding='utf-8'), indent=1)
        return

    # ---- zero-GPU points: L34 from P4182, L20 from P4203 npz --------------
    # L34: rand signed cos from goldrow_data (P4182 machine, same materials)
    def rmsn(h):
        return h / np.sqrt((h ** 2).mean(-1, keepdims=True) + EPS) * \
            gamma[None, :]
    gj_full = np.array([PARENTS.index(e2g[e]) for e in es_full])
    hb39n = rmsn(zz['h39_base'].astype(np.float64))
    l34 = {}
    for d in ('0.5', '1.0', '2.0'):
        hd = zz[f'h39_rand_{d}'].astype(np.float64)
        dn = rmsn(hd) - hb39n
        cs = (dn * wg_unit[gj_full]).sum(-1) / (
            np.linalg.norm(dn, axis=1) + 1e-12)
        l34[d] = {'signed_med': round(float(np.median(cs)), 4),
                  'frac_pos': round(float(np.mean(cs > 0)), 2)}
    log(f'L34 rand signed@39: {l34}')

    # L26 profiles
    l26 = {'same': {}, 'rand': {}}
    for arm in ('same', 'rand'):
        doses = DOSES if arm == 'same' else RAND_DOSES
        for d in doses:
            caps, lg = arms26[(arm, d)]
            sm, fr = signed_med_frac(caps, 39, caps0)
            l26[arm][str(d)] = {'signed39': round(sm, 4),
                                'frac39': round(fr, 2),
                                'dlog': round(dlog_med(lg), 3)}
    log(f'L26 profiles: {json.dumps(l26)}')

    # V1 curve at d=2.0
    a = abs(p4203['rand_med_signed']['39']['2.0'])
    b = abs(l26['rand']['2.0']['signed39'])
    c = abs(l34['2.0']['signed_med'])
    curve = {'L20': round(a, 4), 'L26': round(b, 4), 'L34': round(c, 4)}
    if a > b > c and a / max(b, 1e-12) >= 1.5 and b / max(c, 1e-12) >= 1.5:
        v1 = 'ABSORPTION_DEPTH_GRADED'
    elif b >= 0.74 * a and a >= 2 * c:
        v1 = 'ABSORPTION_EARLY_SATURATED'
    elif abs(b / max(c, 1e-12)) <= 1.5 and b <= 0.5 * a:
        v1 = 'ABSORPTION_LOCAL_EARLY'
    else:
        v1 = 'MIXED_PROFILE'
    # V2 specificity
    same_0125 = p4203['dlog_gold_med']['same_0.125']
    diff = same_0125 - float(np.median(dlog_r0125))
    v2 = ('POSITIVE_BAND_SPECIFIC' if diff >= 0.5
          else 'PARTIAL' if diff >= 0 else 'NONSPEC')
    # V3: L26 near-band (L26-28) same@d1
    v3 = {}
    for l in (26, 27, 28):
        caps, _ = arms26[('same', 1.0)]
        sm, fr = signed_med_frac(caps, l, caps0)
        if abs(sm) >= GATE:
            v3[l] = 'EMERGENT'
        elif fr >= 0.5:
            v3[l] = 'POSITIVE_WEAK'
        else:
            v3[l] = 'ABSENT_LOCAL'
    verdict = f'{v1}_{v2}'
    log(f'verdict: {verdict}  curve={curve} V3={v3}')

    rep = {'phase': 4204, 'smoke': SMOKE, 'n_ent': len(es),
           'verdict': verdict,
           'anchors': {'g_nat': g_nat, 'g_frozen': g_frz, 'g_r0': g_r0,
                       'g_repro': g_repro},
           'absorb_curve_abs_signed39_d2': curve,
           'V1': v1, 'V2': v2, 'V2_diff': round(diff, 3),
           'V2_rand_dlog_0125_med': round(float(np.median(dlog_r0125)), 3),
           'V2_same_dlog_0125': same_0125,
           'V3_near_band_L26': v3,
           'L34_rand_signed39': l34, 'L26_profiles': l26,
           'L20_rand_0125_dlog_med': round(float(np.median(dlog_r0125)), 3),
           'L20_rand_repro_signed39': round(sm_r2, 4),
           'elapsed_s': round(time.time() - t0, 1)}
    json.dump(rep, open(os.path.join(OUT, 'report_main.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    out_arrs = {}
    for arm in ('same', 'rand'):
        for d in (DOSES if arm == 'same' else RAND_DOSES):
            caps, _ = arms26[(arm, d)]
            hd = caps['h39'][gold_rows].astype(np.float64)
            hnb = caps0['h39'][gold_rows].astype(np.float64)
            dn = (hd / np.sqrt((hd ** 2).mean(-1, keepdims=True) + EPS)
                  * gamma[None, :]
                  - hnb / np.sqrt((hnb ** 2).mean(-1, keepdims=True) + EPS)
                  * gamma[None, :])
            cs = (dn * wg_unit[gold_j]).sum(-1) / (
                np.linalg.norm(dn, axis=1) + 1e-12)
            out_arrs[f'{arm}_{d}'] = cs
    np.savez_compressed(os.path.join(OUT, 'l26_signed_cos.npz'), **out_arrs)
    log(f'saved report_main.json ({time.time() - t0:.0f}s)')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    selftest()
    main()
