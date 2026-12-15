# -*- coding: utf-8 -*-
"""P4182 R5A_L38_GAIN_DOSE: dose-response localization of the terminal
nonlinearity (L38 threshold-amplifier hypothesis) that carries the group-level
direction gap found by P4181 R4b.

Protocol replicates P4040 exactly (252 cloze rows, BATCH=72, same order,
ops LOEO seed 4036 rand) so behavioral anchors are tight.  Arms:
  base(d=0) / same x doses {0.125,0.25,0.5,1.0,2.0,4.0} / rand x {0.5,1.0,2.0}
  / GAIN3-clamp x {1.0,4.0} (hh[L38][:, [4131,1643,12551]] clamped to base).
Captures: post-block states at r for layers 34..39, hh38, logits.

PREREG: tests/glm5/result/p4182_r5a_gain_dose/PREREG_v1.md (frozen before main).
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
OUT = os.path.join(RES, 'p4182_r5a_gain_dose')
MAT20 = os.path.join(RES, 'p4020_cone_src', 'materials.json')
P40 = os.path.join(RES, 'p4040_usep')
N_LAYERS = 40
INJECT_L = 34
BATCH = 72
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
GAIN3 = [4131, 1643, 12551]
DOSES = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
RAND_DOSES = (0.5, 1.0, 2.0)
CLAMP_DOSES = (1.0, 4.0)
DREF = 0.125
SEED = 4182

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3962_d2_qwen14_cross import build_batch  # noqa: E402

SMOKE = '--smoke' in sys.argv
LOGF = os.path.join(OUT, 'smoke_log.txt' if SMOKE else 'run_log.txt')


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def sha256(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def forward_capture(model, ids, pos, mask, width, add_vecs=None, dose=1.0,
                    clamp_gain3=False, hh0=None, stop=N_LAYERS):
    """Blocks 0..INJECT_L-1, inject (all rows, P4040 convention), then tail
    34..39 with capture.  Returns (caps dict, logits (nn, vocab) at r)."""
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
    for b in range(INJECT_L, stop):
        with model.block(b) as layer:
            q, k, v = model.qkv(layer, xb, ang)
            z = model.attention(layer, q, k, v, mask)
            z = z.reshape(nn, width, -1)
            pp = xb + layer.self_attn.o_proj(z)
            h = layer.post_attention_layernorm(pp)
            hh = model.mlp_hidden(layer, h)
            if b == N_LAYERS - 2:
                if clamp_gain3:
                    assert hh0 is not None
                    hh[:, r, GAIN3] = t.from_numpy(np.ascontiguousarray(
                        hh0[:, GAIN3].astype(np.float32))).to(
                        hh.device).to(hh.dtype)
                caps['hh38'] = hh[:, r, :].float().detach().cpu().numpy()
            xb = pp + layer.mlp.down_proj(hh)
            caps[f'h{b}'] = xb[range(nn), r].float().detach().cpu().numpy()
    lg = model.logits(xb[:, r]).float().detach().cpu().numpy()
    assert np.isfinite(lg).all(), 'logits not finite'
    return caps, lg


def run_pass(model, sentences, add_vecs=None, dose=1.0, clamp_gain3=False,
             hh0=None):
    t = model.t
    pad = model.tok.pad_token_id
    caps = {f'h{l}': [] for l in range(INJECT_L, N_LAYERS)}
    caps['hh38'] = []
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
            c, lg = forward_capture(model, ids, pos, mask, width, av, dose,
                                    clamp_gain3,
                                    hh0['h38'][st:st + len(chunk)]
                                    if hh0 else None)
            for k in caps:
                caps[k].append(c[k])
            lgs.append(lg)
            log(f'  packet {st // BATCH + 1}/'
                f'{(len(sentences) + BATCH - 1) // BATCH}')
    return ({k: np.concatenate(v) for k, v in caps.items()},
            np.concatenate(lgs))


def selftest():
    res = {}
    rng = np.random.RandomState(11)
    # s1: exponent fit recovers planted power law
    d = np.array([0.125, 0.25, 0.5, 1.0, 2.0, 4.0])
    y = 3.0 * d ** 1.7
    alpha = float(np.polyfit(np.log(d), np.log(y), 1)[0])
    assert abs(alpha - 1.7) < 1e-6, alpha
    res['s1_powerlaw'] = 'ok'
    # s2: angle() sane
    a = rng.standard_normal(64)
    assert abs(angle_between(a, a)) < 1e-9
    assert abs(angle_between(a, -a) - np.pi) < 1e-9
    res['s2_angle'] = 'ok'
    # s3: clamp branch shape check (synthetic)
    hh = rng.standard_normal((4, 5, 8))
    hh0 = rng.standard_normal((4, 5, 8))
    hh2 = hh.copy()
    hh2[:, :, [0, 1]] = hh0[:, :, [0, 1]]
    assert not np.allclose(hh, hh2)
    res['s3_clamp'] = 'ok'
    json.dump(res, open(os.path.join(OUT, 'selftest.json'), 'w',
                        encoding='utf-8'))
    log('selftest PASS: ' + json.dumps(res))
    return res


def angle_between(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return np.pi / 2
    c = float(np.dot(a, b) / (na * nb))
    return np.arccos(np.clip(c, -1.0, 1.0))


def run_main():
    t0 = time.time()
    from kv_bf_glm9 import Engine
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
    log(f'entities={len(es)}')

    # ---- ops exactly as P4040 (LOEO, L39 states, r_off=2) --------------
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
        ops[e] = (Dstate[('ISA', mates[0])] - Dstate[('BASE', mates[0])]
                  + Dstate[('ISA', mates[1])] - Dstate[('BASE', mates[1])]) / 2
    rng_np = np.random.default_rng(4036)
    rand_v = {e: (lambda v: v / np.linalg.norm(v) * float(np.median(
        [np.linalg.norm(ops[x]) for x in es])))(
        rng_np.standard_normal(ops[e].shape[0])) for e in es}
    log('ops reconstructed')

    # ---- cloze rows exactly as P4040 -----------------------------------
    cloze = [f'{e}是一种{g}' for e in es for g in PARENTS]
    gold_rows = np.array([i * 7 + PARENTS.index(e2g[e])
                          for i, e in enumerate(es)])
    veccloth = {
        'same': np.concatenate([np.tile(ops[e], (7, 1)) for e in es], axis=0),
        'rand': np.concatenate([np.tile(rand_v[e], (7, 1)) for e in es],
                               axis=0)}

    # base pass with capture
    caps0, Lb = run_pass(model, cloze)
    hh0 = {'h38': caps0['hh38']}
    log(f'base done: Lb shape={Lb.shape}')

    arms = {}
    for d in DOSES:
        caps, lg = run_pass(model, cloze, add_vecs=veccloth['same'], dose=d)
        arms[f'same_{d}'] = {'caps': caps, 'lg': lg}
        log(f'same {d} done')
    for d in RAND_DOSES:
        caps, lg = run_pass(model, cloze, add_vecs=veccloth['rand'], dose=d)
        arms[f'rand_{d}'] = {'caps': caps, 'lg': lg}
        log(f'rand {d} done')
    for d in CLAMP_DOSES:
        caps, lg = run_pass(model, cloze, add_vecs=veccloth['same'], dose=d,
                            clamp_gain3=True, hh0=hh0)
        arms[f'clamp_{d}'] = {'caps': caps, 'lg': lg}
        log(f'clamp {d} done')

    # ---- anchors ---------------------------------------------------------
    Lb_ref = np.load(os.path.join(P40, 'logits_base.npy'))
    La_ref = np.load(os.path.join(P40, 'logits_same_1.0.npy'))
    Lr_ref = np.load(os.path.join(P40, 'logits_rand_1.0.npy'))
    g_rows = gold_rows
    base_diff = np.abs(Lb[g_rows] - Lb_ref[g_rows])
    base_dmax = float(base_diff.max())
    base_dmed = float(np.median(base_diff))
    tg_ref = np.array([float(La_ref[i * 7 + PARENTS.index(e2g[e]),
                                  cand_ids[PARENTS.index(e2g[e])]]
                             - Lb_ref[i * 7 + PARENTS.index(e2g[e]),
                                      cand_ids[PARENTS.index(e2g[e])]])
                       for i, e in enumerate(es)])
    ours_1 = np.array([float(arms['same_1.0']['lg'][r, cand_ids[PARENTS.index(e2g[e])]]
                             - Lb[r, cand_ids[PARENTS.index(e2g[e])]])
                       for r, e in zip(gold_rows, es)])
    from scipy.stats import pearsonr
    anc_pear = float(pearsonr(ours_1, tg_ref).statistic)
    anc_medd = float(abs(np.median(ours_1) - np.median(tg_ref)))
    tr_ref = np.array([float(Lr_ref[i * 7 + PARENTS.index(e2g[e]),
                                  cand_ids[PARENTS.index(e2g[e])]]
                             - Lb_ref[i * 7 + PARENTS.index(e2g[e]),
                                      cand_ids[PARENTS.index(e2g[e])]])
                       for i, e in enumerate(es)])
    ours_r1 = np.array([float(arms['rand_1.0']['lg'][r, cand_ids[PARENTS.index(e2g[e])]]
                              - Lb[r, cand_ids[PARENTS.index(e2g[e])]])
                        for r, e in zip(gold_rows, es)])
    anc_rand = float(pearsonr(ours_r1, tr_ref).statistic)
    # v1.1 amended tolerance (bf16 cross-process noise, see PREREG v1.1)
    g_s0 = bool(base_dmed <= 0.05 and base_dmax <= 0.5
                and anc_pear >= 0.95 and anc_medd <= 0.2)
    if SMOKE:
        # smoke subset changes batch width -> r column lands on different
        # tokens than P4040's 252-row batch; anchor mismatch is expected.
        log('SMOKE: anchor not gate-relevant (batch composition differs)')
    log(f'G-S0 anchor: base_dmax={base_dmax:.4f} pear_same={anc_pear:.4f} '
        f'med_diff={anc_medd:.4f} pear_rand={anc_rand:.4f} pass={g_s0}')

    # ---- dose-response analysis (gold rows) -----------------------------
    n = len(es)
    layers = list(range(INJECT_L, N_LAYERS))

    def delta_l(arm, d, layer):
        return arms[f'{arm}_{d}']['caps'][f'h{layer}'][g_rows] \
            - caps0[f'h{layer}'][g_rows]

    theta = {}
    nrat = {}
    for arm in ('same', 'rand'):
        dref = DREF if arm == 'same' else min(RAND_DOSES)
        for l in layers:
            ref = delta_l(arm, dref, l)
            nref = np.linalg.norm(ref, axis=1, keepdims=True)
            nref[nref == 0] = 1e-12
            theta[(arm, l)] = {}
            nrat[(arm, l)] = {}
            for d in DOSES if arm == 'same' else RAND_DOSES:
                if d <= dref:
                    continue
                dl = delta_l(arm, d, l)
                pred = ref * (d / dref)
                th = [angle_between(dl[i], pred[i]) for i in range(n)]
                theta[(arm, l)][d] = float(np.median(th))
                nrat[(arm, l)][d] = float(np.median(
                    np.linalg.norm(dl, axis=1) / (nref[:, 0] * d / dref)))
    # G-S1 localization at d=4.0 (same arm)
    th40 = {l: theta[('same', l)].get(4.0) for l in layers}
    l_best = max(layers, key=lambda l: th40[l])
    th_early_max = max(th40[l] for l in layers if l <= 37)
    g_s1 = bool(l_best in (38, 39) and th40[l_best] >= 1.5 * th_early_max)
    # rand control: same localization test
    th40r = {l: theta[('rand', l)].get(2.0) for l in layers}
    l_best_r = max(layers, key=lambda l: th40r[l])
    g_s1r = bool(l_best_r in (38, 39)
                 and th40r[l_best_r] >= 1.5 * max(th40r[l] for l in layers
                                                  if l <= 37))
    log(f'G-S1: best layer={l_best} th={th40[l_best]:.3f} '
        f'early_max={th_early_max:.3f} pass={g_s1}; rand(d=2.0) best='
        f'{l_best_r} localized={g_s1r}')

    # G-S2 exponents at L39: common vs entity residual
    d_arr = np.array(DOSES)
    com_norm, res_norm = [], []
    for d in DOSES:
        dl = delta_l('same', d, 39)
        com = dl.mean(axis=0)
        res = dl - com[None, :]
        com_norm.append(float(np.linalg.norm(com)))
        res_norm.append(float(np.mean(np.linalg.norm(res, axis=1))))
    a_com = float(np.polyfit(np.log(d_arr), np.log(com_norm), 1)[0])
    a_res = float(np.polyfit(np.log(d_arr), np.log(res_norm), 1)[0])
    g_s2 = bool(a_com - a_res >= 0.15)
    log(f'G-S2: alpha_common={a_com:.3f} alpha_entity={a_res:.3f} '
        f'diff={a_com - a_res:.3f} pass={g_s2}')

    # behavioral dose curve + exponent
    beh = {}
    for d in DOSES:
        dg = [float(arms[f'same_{d}']['lg'][r, cand_ids[PARENTS.index(e2g[e])]]
                    - Lb[r, cand_ids[PARENTS.index(e2g[e])]])
              for r, e in zip(gold_rows, es)]
        beh[d] = {'med': float(np.median(dg)), 'mean': float(np.mean(dg))}
    beh_alpha = float(np.polyfit(
        np.log(d_arr), np.log([abs(beh[d]['med']) + 1e-9 for d in DOSES]),
        1)[0])
    log(f'behavioral dose curve: {[round(beh[d]["med"], 3) for d in DOSES]} '
        f'alpha={beh_alpha:.3f}')

    # G-S3 GAIN3 clamp relief
    relief = {}
    for d in CLAMP_DOSES:
        dgi = np.array([float(arms[f'same_{d}']['lg'][r, cand_ids[PARENTS.index(e2g[e])]]
                              - Lb[r, cand_ids[PARENTS.index(e2g[e])]])
                        for r, e in zip(gold_rows, es)])
        dgc = np.array([float(arms[f'clamp_{d}']['lg'][r, cand_ids[PARENTS.index(e2g[e])]]
                              - Lb[r, cand_ids[PARENTS.index(e2g[e])]])
                        for r, e in zip(gold_rows, es)])
        rate = float(np.median((dgc - dgi) / np.where(
            np.abs(dgi) > 1e-9, -dgi, np.nan)))
        d39_inj = float(np.median(np.linalg.norm(
            delta_l('same', d, 39), axis=1)))
        d39_cl = float(np.median(np.linalg.norm(
            arms[f'clamp_{d}']['caps'][f'h{39}'][g_rows]
            - caps0[f'h{39}'][g_rows], axis=1)))
        relief[d] = {'logit_relief_med': rate,
                     'norm39_inj': d39_inj, 'norm39_clamp': d39_cl}
        log(f'clamp d={d}: logit relief={rate:.3f} '
            f'||d39|| {d39_inj:.2f}->{d39_cl:.2f}')
    g_s3 = bool(relief[1.0]['logit_relief_med'] >= 0.05)

    verdict = (f'R5A_S0_{int(g_s0)}_LOCAL_'
               f'{"L38_39" if g_s1 else "DIFFUSE"}_GROUP_'
               f'{"NONLINEAR" if g_s2 else "EQUAL"}_GAIN3_'
               f'{"CONTRIB" if g_s3 else "NEGLIGIBLE"}')

    # persist gold-row full data (audit requirement: full per-sentence values)
    _lgd = {f'lg_{k}': v['lg'][g_rows].astype(np.float16)
            for k, v in arms.items()}
    _std = {f'h{l}_{k}': v['caps'][f'h{l}'][g_rows]
            for k, v in arms.items() for l in range(INJECT_L, N_LAYERS)}
    _std0 = {f'h{l}_base': caps0[f'h{l}'][g_rows]
             for l in range(INJECT_L, N_LAYERS)}
    _std0['hh38_base'] = caps0['hh38'][g_rows]
    np.savez_compressed(os.path.join(OUT, 'goldrow_data.npz'),
                        logits_base=Lb[g_rows].astype(np.float16),
                        gold_rows=gold_rows, **_lgd, **_std, **_std0)

    report = {
        'phase': 4182, 'model': 'glm', 'seed': SEED, 'smoke': SMOKE,
        'n_entities': n, 'doses': list(DOSES), 'gain3': GAIN3,
        'anchors': {'base_max_abs_diff': base_dmax,
                    'base_median_abs_diff': base_dmed,
                    'pear_same_1.0': anc_pear, 'med_diff_same_1.0': anc_medd,
                    'pear_rand_1.0': anc_rand, 'pass': g_s0},
        'theta_med': {f'{arm}_L{l}_d{d}': v for (arm, l), dd in theta.items()
                      for d, v in dd.items()},
        'norm_ratio': {f'{arm}_L{l}_d{d}': v for (arm, l), dd in nrat.items()
                       for d, v in dd.items()},
        'g_s1': {'best_layer': int(l_best), 'th_best': th40[l_best],
                 'th_early_max': th_early_max, 'pass': g_s1,
                 'rand_best_layer': int(l_best_r), 'rand_localized': g_s1r},
        'g_s2': {'alpha_common': a_com, 'alpha_entity': a_res,
                 'common_norms': com_norm, 'entity_norms': res_norm,
                 'pass': g_s2},
        'behavioral': {str(d): beh[d] for d in DOSES}
        | {'alpha_med_abs': beh_alpha},
        'gain3_relief': {str(d): relief[d] for d in CLAMP_DOSES},
        'gates': {'G_S0': g_s0, 'G_S1_local': g_s1,
                  'G_S1_rand_localized': g_s1r, 'G_S2_group': g_s2,
                  'G_S3_gain3': g_s3},
        'verdict': verdict,
        'elapsed_s': round(time.time() - t0, 1),
    }
    if not SMOKE:
        report['sha_script'] = sha256(os.path.abspath(__file__))[:16]
        report['sha_prereg'] = sha256(os.path.join(
            OUT, 'PREREG_v1.md'))[:16]
    json.dump(report, open(os.path.join(
        OUT, 'report_smoke.json' if SMOKE else 'report_main.json'), 'w',
        encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'verdict={verdict} elapsed={report["elapsed_s"]}s')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    if SMOKE:
        run_main()
    else:
        selftest()
        run_main()
