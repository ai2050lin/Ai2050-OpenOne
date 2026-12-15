#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4194 ALIGN_BAND_ORIGIN — layer-band origin of the gold-alignment channel.

Zero GPU. Uses frozen P4182 goldrow_data (h34..h39 x 6 doses, same/rand arms).
Computes per-layer alignment profile cos(delta_norm(l,d), w_gold) and dose
exponents beta(l); locates where the alignment builds across L34->L39.
Gates frozen in tests/glm5/result/p4194_align_band_origin/PREREG_v1.md.
"""
import json
import os
import sys
import time

import numpy as np

os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
RES = 'tests/glm5/result'
OUT = os.path.join(RES, 'p4194_align_band_origin')
os.makedirs(OUT, exist_ok=True)
SRC = os.path.join(RES, 'p4182_r5a_gain_dose/goldrow_data.npz')
EPS = 1.5625e-07
MODEL_DIR = 'models/hf/glm4-9b-chat-hf'
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
DOSES = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0]
RAND_DOSES = [0.5, 1.0, 2.0]
LAYERS = [34, 35, 36, 37, 38, 39]
LOGF = os.path.join(OUT, 'run_log.txt')


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def slope(doses, vals):
    x = np.log(np.asarray(doses, dtype=np.float64))
    y = np.log(np.asarray(vals, dtype=np.float64) + 1e-12)
    return float(np.polyfit(x, y, 1)[0])


def rmsnorm_forward(h, gamma):
    """P4181/P4193 readout convention: final RMSNorm -> lm_head."""
    rms = np.sqrt((h ** 2).mean(-1, keepdims=True) + EPS)
    return h / rms * gamma[None, :]


def load_weights(cand):
    from safetensors.torch import safe_open
    with safe_open(os.path.join(MODEL_DIR,
                                'model-00004-of-00004.safetensors'),
                   framework='pt') as f:
        Wg = f.get_tensor('lm_head.weight')[cand].float().numpy().astype(
            np.float64)
        gamma = f.get_tensor('model.norm.weight').float().numpy().astype(
            np.float64)
    return Wg, gamma


def selftest():
    rng = np.random.default_rng(4194)
    r = {}
    d = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0]
    vals = [0.3 * (x ** 1.5) for x in d]
    assert abs(slope(d, vals) - 1.5) < 1e-6
    r['s1_slope'] = 'ok'
    # s2 cos identity
    v = rng.standard_normal(16)
    w = v / np.linalg.norm(v)
    def cos(a, b):
        return abs(float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    assert abs(cos(v, w) - 1.0) < 1e-9
    perp = rng.standard_normal(16)
    perp = perp - (perp @ w) * w
    assert cos(perp, w) < 1e-7
    r['s2_cos'] = 'ok'
    # s3 random-baseline magnitude in 4096-dim
    a = rng.standard_normal((2000, 4096))
    b = rng.standard_normal((2000, 4096))
    cs = np.abs((a * b).sum(1) / (np.linalg.norm(a, axis=1)
                                  * np.linalg.norm(b, axis=1)))
    exp = float(np.sqrt(2 / (np.pi * 4096)))
    assert abs(float(cs.mean()) - exp) < 0.004, (cs.mean(), exp)
    r['s3_randbase'] = f'ok mean={cs.mean():.5f} exp={exp:.5f}'
    log('selftest PASS ' + json.dumps(r))
    return r


def compute_align(z, gamma, layers, doses, arm, wg_unit, es, u_rand=None):
    """align[l_idx, d_idx, i] = |cos(delta_norm, ref_i)|.

    delta_norm(l,d,i) = rmsnorm(h_l_arm_d[i]) - rmsnorm(h_l_base[i])
    (per-layer base, same convention both arms).
    """
    A = np.zeros((len(layers), len(doses), len(es)))
    for li, l in enumerate(layers):
        hnb = rmsnorm_forward(z[f'h{l}_base'].astype(np.float64), gamma)
        for di, d in enumerate(doses):
            hd = z[f'h{l}_{arm}_{d}'].astype(np.float64)[:len(es)]
            dn = rmsnorm_forward(hd, gamma) - hnb[:len(es)]
            ref = wg_unit if u_rand is None else u_rand[None, :]
            cs = (dn * ref).sum(-1) / (np.linalg.norm(dn, axis=1) + 1e-12)
            A[li, di] = np.abs(cs)
    return A


def summarize(A, doses):
    """medians m(l,d), beta(l), growth shares at dose 1.0."""
    m = np.median(A, axis=2)                      # (L, D)
    betas = [slope(doses, m[li]) for li in range(m.shape[0])]
    return m, betas


def run(n_layers=None, n_doses=None, n_ent=None, smoke=False):
    z = np.load(SRC)
    m20 = json.load(open(os.path.join(RES, 'p4020_cone_src/materials.json'),
                         encoding='utf-8'))
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es_all = sorted(e2g)
    assert len(es_all) == 36
    es = es_all if n_ent is None else es_all[:n_ent]
    gold_j = [PARENTS.index(e2g[e]) for e in es]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True,
                                        trust_remote_code=True)
    cand = [tok.encode(g, add_special_tokens=False)[0] for g in PARENTS]
    global gamma
    Wg, gamma = load_weights(cand)
    wg_unit = Wg[gold_j] / (np.linalg.norm(Wg[gold_j], axis=1,
                                           keepdims=True) + 1e-12)
    rng = np.random.default_rng(4194)
    u_rand = rng.standard_normal(4096)
    u_rand = u_rand / np.linalg.norm(u_rand)
    layers = LAYERS if n_layers is None else LAYERS[:n_layers]
    doses = DOSES if n_doses is None else DOSES[:n_doses]
    rdoses = RAND_DOSES if n_doses is None else RAND_DOSES[:n_doses]
    rep = {}
    A_same = compute_align(z, gamma, layers, doses, 'same', wg_unit, es)
    A_rand = compute_align(z, gamma, layers, rdoses, 'rand', wg_unit, es,
                           u_rand=u_rand)
    m_same, betas = summarize(A_same, doses)
    m_rand = np.median(A_rand, axis=2)
    rep['m_same'] = {str(LAYERS[li] if n_layers is None else layers[li]):
                     {str(doses[di]): round(float(m_same[li, di]), 4)
                      for di in range(len(doses))}
                     for li in range(len(layers))}
    rep['betas'] = {str(LAYERS[li] if n_layers is None else layers[li]):
                    round(b, 3) for li, b in enumerate(betas)}
    rep['m_rand_last_layer'] = {str(rdoses[di]):
                                round(float(m_rand[-1, di]), 4)
                                for di in range(m_rand.shape[1])}
    if not smoke:
        # gates (frozen)
        beta39 = betas[-1]
        a1 = bool(abs(beta39 - 0.67) <= 0.05)
        a2 = bool(float(m_same[-1, doses.index(1.0)]) >= 0.20)
        r1 = bool(float(m_rand[-1, (RAND_DOSES if n_doses is None
                                    else doses).index(1.0)]) <= 0.10)
        # origin labels at dose 1.0
        m1 = m_same[:, doses.index(1.0)]
        Lstar = next((layers[li] for li in range(len(layers))
                      if m1[li] >= 0.5 * m1[-1]), None)
        denom = m1[-1] - m1[0]
        shares = [(m1[li] - m1[li - 1]) / denom if abs(denom) > 1e-9 else 0.0
                  for li in range(1, len(layers))]
        li36 = layers.index(36) if 36 in layers else None
        if li36 is not None and len(layers) == 6:
            early = float(sum(shares[:li36]))
            late = float(sum(shares[li36:]))
            label = ('ORIGIN_LATE_DOMINANT' if late >= 0.6 else
                     'ORIGIN_EARLY_DOMINANT' if early >= 0.6 else
                     'ORIGIN_GRADUAL')
        else:
            early = late = None
            label = 'SMOKE'
        beta_gain = all(betas[li] > 0.3 for li, l in enumerate(layers)
                        if Lstar is not None and l >= Lstar)
        beta_mono = all(betas[li + 1] >= betas[li] - 0.05
                        for li in range(len(betas) - 1))
        beta_label = ('MONO' if beta_mono else
                      'LATE_GAINED' if beta_gain and Lstar is not None
                      else 'MIXED')
        rep['gates'] = {'A1_beta39': round(beta39, 4), 'A1': a1,
                        'A2_align39_d1': round(float(m_same[-1,
                                                          doses.index(1.0)]),
                                               4), 'A2': a2,
                        'R1_rand39_d1': round(float(m_rand[-1,
                       (RAND_DOSES if n_doses is None else doses).index(1.0)]),
                       4), 'R1': r1}
        rep['origin'] = {'L_star': Lstar,
                         'shares_d1': {str(layers[li + 1]):
                                       round(s, 3) for li, s in
                                       enumerate(shares)},
                         'early_share': None if early is None
                         else round(early, 3),
                         'late_share': None if late is None
                         else round(late, 3),
                         'label': label, 'beta_label': beta_label}
    rep['mode'] = 'smoke' if smoke else 'main'
    fname = 'report_smoke.json' if smoke else 'report_main.json'
    json.dump(rep, open(os.path.join(OUT, fname), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    if not smoke:
        np.savez_compressed(os.path.join(OUT, 'align_profiles.npz'),
                            align_same=A_same, align_rand=A_rand,
                            m_same=m_same, m_rand=m_rand,
                            betas=np.array(betas),
                            layers=np.array(layers),
                            doses=np.array(doses))
    return rep


if __name__ == '__main__':
    selftest()
    if '--smoke' in sys.argv:
        rep = run(n_layers=2, n_doses=2, n_ent=8, smoke=True)
        log('smoke done label=' + rep.get('origin', {}).get('label',
                                                            'SMOKE'))
    else:
        rep = run()
        log('main done: gates=' + json.dumps(rep.get('gates', {})))
        log('origin=' + json.dumps(rep.get('origin', {})))
