#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4192 AXIS_LEAK_LIVE — live separation of wrong-arm overwrite delta into
recipient-axis component vs rest, per P4190 PREREG (frozen gates).

Arms per recipient family f (wrong donor family g=(f+1)%4):
  B-main      comp = own pair delta (G-L3 replica)
  B-full_wrong comp = wrong donor abs - rec abs (G-L4 replica, column-faithful)
  B-axis      comp = (Dw.muhat)muhat  (per layer x suffix position)
  B-rest      comp = Dw - axis
  B-rand      comp = gaussian Frobenius-matched to Dw (descriptive)
All injections: dst = rec_states + comp, M132._fwd_swap layers 1..39 'all'.
"""
import json
import os
import sys
import time

import numpy as np

os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
sys.path[:0] = ['tests/glm5', 'tests/gpt5']
RES = 'tests/glm5/result'
OUT = os.path.join(RES, 'p4192_axis_leak_live')
os.makedirs(OUT, exist_ok=True)
FAMS = ['POL', 'TENSE', 'NUM', 'CLS']
SMOKE = '--smoke' in sys.argv
LOGF = os.path.join(OUT, 'smoke_log.txt' if SMOKE else 'run_log.txt')


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


import p4132_syn_ladder as M132          # noqa: E402
import p4142_lockbox2_exam as M142       # noqa: E402
import p4189_carry_main as P189          # noqa: E402  (probe_ids, NAT_GATE)

LAYERS = M132.LAYERS
SWAP_LAYERS = set(range(1, LAYERS))


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def selftest():
    rng = np.random.default_rng(4192)
    r = {}
    # s1 projection orthogonality on (L,P,W) field
    mu = unit(rng.standard_normal((3, 2, 8)))
    X = rng.standard_normal((5, 3, 2, 8))
    par = (X * mu[None]).sum(-1, keepdims=True) * mu[None]
    assert np.allclose(((X - par) * mu[None]).sum(-1), 0, atol=1e-9)
    r['s1_proj'] = 'ok'
    # s2 column-faithful mapping: np.resize cycles exactly as P4142
    col_idx = np.resize(np.arange(4), 7)
    assert list(col_idx) == [0, 1, 2, 3, 0, 1, 2]
    r['s2_cols'] = 'ok'
    # s3 restore formula
    assert np.allclose((np.array([1., 3.]) - 2.) / 1.5, [-2 / 3, 2 / 3])
    r['s3_rec'] = 'ok'
    log('selftest PASS ' + json.dumps(r))
    return r


def run_family(model, fams, tok, f, rng):
    fam = fams[f]
    pid = P189.probe_ids(fam, tok)
    aid, bid = pid['A'], pid['B']
    n_s_full = len(fam['seen']) // 2
    n_r_full = len(fam['lock']) // 2
    n_s = min(n_s_full, 4) if SMOKE else n_s_full
    n_r = min(n_r_full, 4) if SMOKE else n_r_full
    seen_texts = fam['seen'][:2 * n_s]
    lock_texts = fam['lock'][:2 * n_r]

    log(f'{f}: capture seen {2 * n_s}')
    _, st_seen = M142.capture_family(model, fam, seen_texts, f + '/seen')
    log(f'{f}: capture lock {2 * n_r}')
    base_lg, st_lock = M142.capture_family(model, fam, lock_texts, f + '/lock')
    st_seen = st_seen.astype(np.float32)      # (2n_s,L,sd,W)
    st_lock = st_lock.astype(np.float32)      # (2n_r,L,sr,W)
    sd, sr = st_seen.shape[2], st_lock.shape[2]

    g = base_lg[:, aid].mean(1) - base_lg[:, bid].mean(1)
    nat = float(g[0::2].mean() - g[1::2].mean())
    g_rec_base = float(g[1::2].mean())
    nat_ok = nat >= P189.NAT_GATE[f]
    log(f'{f} precheck nat={nat:.3f} gate={P189.NAT_GATE[f]} pass={nat_ok}')

    rec_states = st_lock[1::2]                       # (n_r,L,sr,W)
    rec_texts = [lock_texts[r] for r in range(1, 2 * n_r, 2)]
    # own pair delta & full-field axis
    Dp_own = np.stack([st_seen[2 * (i % n_s)] - rec_states[i]
                       for i in range(n_r)]).astype(np.float32)
    mu_delta = (st_seen[0::2] - st_seen[1::2]).mean(0)   # (L,sd,W)
    # broadcast to recipient grid: own-axis field defined on donor grid; map
    if sd == sr:
        muhat_r = unit(mu_delta)
    else:
        # own-axis field defined on donor grid; map to recipient grid by
        # column-faithful resize of the DELTA mean (not the unit vectors)
        col_idx = np.resize(np.arange(sd), sr)
        mu_delta_r = mu_delta[:, col_idx, :]
        muhat_r = unit(mu_delta_r)                   # (L,sr,W)

    def swap(comp):
        lgs = []
        for s in range(0, n_r, 8):
            dst = np.ascontiguousarray(rec_states[s:s + 8]
                                       + comp[s:s + 8])
            lgs.append(M132._fwd_swap(model, rec_texts[s:s + 8], dst,
                                      SWAP_LAYERS, fam['suf_len'], 'all'))
        lg = np.concatenate(lgs, 0)
        g2 = lg[:, aid].mean(1) - lg[:, bid].mean(1)
        return [float(x) for x in (g2 - g_rec_base) / (nat + 1e-12)]

    arms = {}
    arms['B-main'] = swap(Dp_own)
    # wrong donor (column-faithful)
    fi = FAMS.index(f)
    gname = FAMS[(fi + 1) % 4]
    n_dw = len(fams[gname]['seen']) // 2
    if SMOKE:
        n_dw = min(n_dw, 4)
    log(f'{f}: capture wrong donor {gname} {2 * n_dw}')
    _, st_g = M142.capture_family(model, fams[gname],
                                  fams[gname]['seen'][:2 * n_dw],
                                  f + '/wrong')
    st_g = st_g.astype(np.float32)               # (2n_dw,L,sd_g,W)
    sd_g = st_g.shape[2]
    # column-faithful P4142 mapping: DONOR suffix count cycled/trimmed to
    # recipient suf_len
    col_map = np.resize(np.arange(sd_g), sr)
    donor_abs = np.stack([st_g[2 * (i % n_dw)][:, col_map, :]
                          for i in range(n_r)])
    Dw = (donor_abs - rec_states).astype(np.float32)
    par = ((Dw * muhat_r[None]).sum(-1, keepdims=True) * muhat_r[None])
    rest = Dw - par
    arms['B-full_wrong'] = swap(Dw)
    arms['B-axis'] = swap(par)
    arms['B-rest'] = swap(rest)
    rnd = rng.standard_normal(Dw.shape).astype(np.float32).reshape(n_r, -1)
    rnd /= np.linalg.norm(rnd, axis=1, keepdims=True)
    rnd *= np.linalg.norm(Dw.reshape(n_r, -1), axis=1)[:, None]
    rnd = rnd.reshape(Dw.shape)
    # B-rand: P4142 convention — absolute random states written (dst=rnd)
    lgs = []
    for s in range(0, n_r, 8):
        lgs.append(M132._fwd_swap(model, rec_texts[s:s + 8],
                                  np.ascontiguousarray(rnd[s:s + 8]),
                                  SWAP_LAYERS, fam['suf_len'], 'all'))
    lg = np.concatenate(lgs, 0)
    g2 = lg[:, aid].mean(1) - lg[:, bid].mean(1)
    arms['B-rand'] = [float(x) for x in (g2 - g_rec_base) / (nat + 1e-12)]
    # isolation arms (descriptive, PREREG v1.1): B-zero removes recipient
    # state entirely; B-typ writes family-mean recipient state
    lgs = []
    for s in range(0, n_r, 8):
        lgs.append(M132._fwd_swap(model, rec_texts[s:s + 8],
                                  np.zeros_like(rec_states[s:s + 8]),
                                  SWAP_LAYERS, fam['suf_len'], 'all'))
    lg = np.concatenate(lgs, 0)
    g2 = lg[:, aid].mean(1) - lg[:, bid].mean(1)
    arms['B-zero'] = [float(x) for x in (g2 - g_rec_base) / (nat + 1e-12)]
    rec_typ = np.broadcast_to(rec_states.mean(0)[None],
                              rec_states.shape).astype(np.float32)
    lgs = []
    for s in range(0, n_r, 8):
        lgs.append(M132._fwd_swap(model, rec_texts[s:s + 8],
                                  np.ascontiguousarray(rec_typ[s:s + 8]),
                                  SWAP_LAYERS, fam['suf_len'], 'all'))
    lg = np.concatenate(lgs, 0)
    g2 = lg[:, aid].mean(1) - lg[:, bid].mean(1)
    arms['B-typ'] = [float(x) for x in (g2 - g_rec_base) / (nat + 1e-12)]
    # state-field persistence (P4187 lesson): seen/lock full fields
    np.savez_compressed(os.path.join(
        OUT, f'states_{f}_{"smoke" if SMOKE else "main"}.npz'),
        seen=st_seen, lock=st_lock)

    med = {k: float(np.median(v)) for k, v in arms.items()}
    out = {'nat': nat, 'nat_ok': nat_ok, 'n_s': n_s, 'n_r': n_r,
           'sd': int(sd), 'sr': int(sr),
           'axis_share_dw': float((np.linalg.norm(par.reshape(n_r, -1),
                                                  axis=1) ** 2).mean()
                                  / (np.linalg.norm(Dw.reshape(n_r, -1),
                                                    axis=1) ** 2).mean()),
           'arms': arms, 'med': med}
    log(f'{f} med: ' + ' '.join(f'{k}={v:.3f}' for k, v in med.items())
        + f' axis_share_dw={out["axis_share_dw"]:.3f}')
    del st_seen, st_lock, st_g, donor_abs, Dw, par, rest, Dp_own
    return out


def main():
    import p4189_carry_main  # noqa: F811  (module-level SMOKE off)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('models/hf/glm4-9b-chat-hf',
                                        local_files_only=True,
                                        trust_remote_code=True)
    mat = json.load(open(os.path.join(
        RES, 'p4142_lockbox2/materials_frozen_v1.json'), encoding='utf-8'))
    fams = M142.build_family_materials(mat['pool'], tok)
    model = __import__('kv_bf_glm9').Engine()
    rng = np.random.default_rng(4192)

    report = {'families': {}}
    mu_full = {}
    for f in FAMS:
        fr = run_family(model, fams, tok, f, rng)
        report['families'][f] = fr
    # A0-1: cross-family muhat_full alignment (recompute cheaply from medians
    # is not possible; compute during capture — simplified: use P4189 lastcol
    # muhat cross-cos as proxy anchor, already 0.1828 in P4190; recompute here
    # from saved P4189 fields)
    zs = {}
    for a in FAMS:
        za = np.load(os.path.join(RES,
                                  f'p4189_carry_main/states_{a}_main.npz'))
        zs[a] = za['seen_lastcol'].astype(np.float64)
    mx = 0.0
    for i, a in enumerate(FAMS):
        for b in FAMS[i + 1:]:
            ma = (zs[a][0::2] - zs[a][1::2]).mean(0)
            mb = (zs[b][0::2] - zs[b][1::2]).mean(0)
            c = np.abs((ma * mb).sum(-1) / (np.linalg.norm(ma, axis=1)
                                            * np.linalg.norm(mb, axis=1)
                                            + 1e-12))
            mx = max(mx, float(c.max()))
    a0 = bool(mx <= 0.30)
    all_nat = all(report['families'][f]['nat_ok'] for f in FAMS)
    weak = [f for f in FAMS
            if report['families'][f]['med']['B-main'] < 0.30]
    g_s0 = not weak
    # PREREG v1.1: robust ratio gate — valid families only
    valid, ratios_valid, adds = [], [], []
    for f in FAMS:
        m = report['families'][f]['med']
        if abs(m['B-full_wrong']) >= 0.10 * max(m['B-main'], 1e-9):
            valid.append(f)
            ratios_valid.append(m['B-axis'] / m['B-full_wrong'])
        if abs(m['B-full_wrong']) > 0.10:
            adds.append(abs(m['B-axis'] + m['B-rest'] - m['B-full_wrong'])
                        / abs(m['B-full_wrong']))
    g_la1 = bool(len(valid) >= 2
                 and float(np.median(ratios_valid)) >= 0.45)
    g_add = bool(all(a <= 0.15 for a in adds))
    if not (a0 and all_nat):
        verdict = 'INSTRUMENT_NOTE_ONLY'
    elif not g_s0:
        verdict = 'MIGRATION_WEAK_' + '_'.join(weak)
    elif g_la1:
        verdict = 'AXIS_LEAKAGE_SUFFICIENT_LIVE'
    else:
        verdict = 'AXIS_LEAKAGE_INSUFFICIENT'
    report['gates'] = {'a0_mu_cross': round(mx, 5), 'a0': a0,
                       'nat_all': all_nat, 'g_s0': g_s0, 'weak': weak,
                       'valid_families': valid,
                       'la1_ratio_valid': [round(x, 3)
                                           for x in ratios_valid],
                       'la1_med': round(float(np.median(ratios_valid)), 3)
                       if ratios_valid else None,
                       'la1': g_la1,
                       'additivity': [round(x, 3) for x in adds],
                       'g_add': g_add}
    report['verdict'] = verdict
    # Q-null (descriptive, zero-GPU arithmetic on P4142 frozen values):
    # gap-destruction null rec_null = -g_rec_base/nat; if rec_wrong/rec_rand
    # collapse onto it, G-L4 "carrying" = gap destruction artifact
    rep42 = json.load(open(os.path.join(RES,
                        'p4142_lockbox2/report_main.json'),
                        encoding='utf-8'))
    qnull = {}
    for f in FAMS:
        fr = rep42['families'][f]
        pc = fr['precheck']
        rn = -pc['recipient_gap'] / fr['nat_gap_lock']
        qnull[f] = {'rec_null': round(rn, 3),
                    'wrong_minus_null': round(fr['rec_wrong'] - rn, 3),
                    'rand_minus_null': round(fr['rec_rand'] - rn, 3)}
    report['qnull'] = qnull
    log('Q-null (gap-destruction): ' + json.dumps(qnull))
    log(f'GATES a0={a0}({mx:.4f}) nat={all_nat} s0={g_s0}(weak={weak}) '
        f'la1={g_la1}(valid={valid}, ratios={ratios_valid}, '
        f'med={np.median(ratios_valid) if ratios_valid else float("nan"):.3f}) '
        f'add={g_add}({adds})')
    log(f'VERDICT: {verdict}')
    json.dump(report, open(os.path.join(
        OUT, 'report_smoke.json' if SMOKE else 'report_main.json'), 'w',
        encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    selftest()
    main()
