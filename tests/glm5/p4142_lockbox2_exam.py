"""P4142 LOCKBOX2 exam: one-shot opening under LOCKBOX2_DESIGN_v1.1.

Design: research/glm5/docs/previews/LOCKBOX2_DESIGN_v1.1.md (frozen).
Materials: tests/glm5/result/p4142_lockbox2/materials_frozen_v1.json
(hash 9f9594bb..., zero-overlap vs active exam-line pools, decode-asserted).
Component v2 (non-operator route): centroid conditional direction d_cell =
unit(mean Delta-h of seen pairs), row30 last-position states.
Gates (frozen): G-PRE endpoint precheck (nat_gap>=0.05/family on seen only);
G-L1 sign-agreement rho_unseen >= rho_seen-0.10 (per-family + mean);
G-L2 pseudo (donor-donor/recipient-recipient irrelevant-factor diffs)
median |cos| <= seen LOO residual q95; G-L3 FULL_L39 swap-rec >= 0.30/family
(P4132 frozen machinery); G-L4 wrong-arm & random donors <= 0.5x main.
Verdict: LOCKBOX2_PASS / _PARTIAL / _FAIL (one-shot; failures -> attribution).
Model: qwen3-14b. GPU serial.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4122_clozesteer as P122
import p4129_dirfamily2 as M29
import p4128_classladder as M128
import p4132_syn_ladder as M132          # frozen swap machinery + FIX_W/LAYERS

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4142_lockbox2')
MAT = os.path.join(RES, 'materials_frozen_v1.json')
ROW = 29                                  # st layer index for block30 (row30)
ROW_NAME = 'row30'
SEED = 4142
PRE_THRESHOLD = 0.05                      # P4132 precedent
RHO_MARGIN = 0.10
L3_THRESHOLD = 0.30
L4_RATIO = 0.5
SWAP_LAYERS = set(range(1, M132.LAYERS))  # FULL_L39 (P4124/P4132 top cond)

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(a @ b / (na * nb))


def softmax(x):
    return P122.softmax(x)


def build_family_materials(pool, tok):
    """Return per-family dict: seen/lock texts (interleaved donor,recipient),
    A/B probe word lists, suffix string.
    v2 frames (endpoint redesign after v1 precheck failure, P4138 precedent;
    attribution in PREREG_v2 note): POL=P4122-proven experience-cloze,
    NUM=P4138 subject-verb agreement (was/were), CLS=P4128 generic-category
    context with new places as the entity dimension."""
    places = pool['places']
    fams = {}

    def mk(texts, suf):
        for t in texts:
            assert t.endswith(suf), f'suffix misaligned: {t!r}'
        return texts

    # POL (v2: P4122-proven cloze endpoint)
    suf = ', and overall the experience was'
    pairs_seen, pairs_lock = [], []
    for i, n in enumerate(pool['main_seen']):
        plc = places[i % len(places)]
        ap, an = pool['adj_pairs'][i % len(pool['adj_pairs'])]
        pairs_seen.append((f'The {n[0]} was {ap} near the {plc}' + suf,
                           f'The {n[0]} was {an} near the {plc}' + suf))
    for i, n in enumerate(pool['main_lock']):
        plc = places[(i + 7) % len(places)]
        ap, an = pool['adj_pairs'][i % len(pool['adj_pairs'])]
        pairs_lock.append((f'The {n[0]} was {ap} near the {plc}' + suf,
                           f'The {n[0]} was {an} near the {plc}' + suf))
    fams['POL'] = {
        'seen': mk([t for p in pairs_seen for t in p], suf),
        'lock': mk([t for p in pairs_lock for t in p], suf),
        'A': P122.POS_WORDS, 'B': P122.NEG_WORDS, 'suf': suf}
    # TENSE (v1 frame passed precheck, unchanged)
    suf = ', and later she said that she'
    v_past, v_base = pool['verb_pairs'][0]
    for key, ents in (('seen', pool['main_seen']), ('lock', pool['main_lock'])):
        ts = []
        for i, n in enumerate(ents):
            plc = places[(i * 3 + 1) % len(places)]
            ts.append(f'Near the {plc}, the {n[0]} {v_past} beyond the fence'
                      + suf)
            ts.append(f'Near the {plc}, the {n[0]} will {v_base} '
                      f'beyond the fence' + suf)
        fams.setdefault('TENSE', {})[key] = mk(ts, suf)
    fams['TENSE']['A'] = M29.PAST_W
    fams['TENSE']['B'] = M29.FUT_W
    fams['TENSE']['suf'] = suf
    # NUM (v2: P4138 subject-verb agreement; constant tail for all rows)
    suf = ' beside the old wall'
    for key, ents in (('seen', pool['main_seen']), ('lock', pool['main_lock'])):
        ts = []
        for n in ents:
            ts.append(f'Nobody doubted that the {n[0]}' + suf)
            ts.append(f'Nobody doubted that the {n[1]}' + suf)
        fams.setdefault('NUM', {})[key] = mk(ts, suf)
    fams['NUM']['A'] = [' was']
    fams['NUM']['B'] = [' were']
    fams['NUM']['suf'] = suf
    # CLS (v2: P4128 generic-category context; entity dimension = places)
    suf = ', and the guide whispered it was a'
    n_pl = len(places)
    half = n_pl // 2
    for key, pls in (('seen', places[:half]), ('lock', places[half:])):
        ts = []
        for plc in pls:
            ts.append(f'{plc}, the keeper fed a small animal' + suf)
            ts.append(f'{plc}, the cook sliced a ripe fruit' + suf)
        fams.setdefault('CLS', {})[key] = mk(ts, suf)
    fams['CLS']['A'] = M128.ANIMALS
    fams['CLS']['B'] = M128.FRUITS
    fams['CLS']['suf'] = suf
    # suffix token length + probe ids
    for f in fams:
        fams[f]['suf_len'] = len(tok.encode(fams[f]['suf'],
                                            add_special_tokens=False))
        fams[f]['aid'] = [tok.encode(w, add_special_tokens=False)[0]
                          for w in fams[f]['A']]
        fams[f]['bid'] = [tok.encode(w, add_special_tokens=False)[0]
                          for w in fams[f]['B']]
    return fams


def capture_family(model, fam, texts, tag=''):
    """Base logits + suffix states for a text list (interleaved)."""
    lg_all, st_all = [], []
    n = len(texts)
    for s in range(0, n, 16):
        lg, st = M132._fwd_capture(model, texts[s:s + 16], fam['suf_len'])
        lg_all.append(lg)
        st_all.append(st)
        log(f'capture {tag} {s + len(lg)}/{n}')
    return np.concatenate(lg_all), np.concatenate(st_all)


def gaps_of(fam, logits):
    P = softmax(logits)
    return P[:, fam['aid']].sum(1) - P[:, fam['bid']].sum(1)


def delta_states(st):
    """Delta-h donor-recipient per pair, row30 last suffix column."""
    n2 = st.shape[0] // 2
    d = st[0::2, ROW, -1] - st[1::2, ROW, -1]
    return d, n2


def run_smoke():
    from kv_bf_qwen14 import Engine
    pool = json.load(open(MAT, encoding='utf-8'))['pool']
    model = Engine()
    fams = build_family_materials(pool, model.tok)
    for f in fams:
        log(f"{f}: suf_len={fams[f]['suf_len']} "
            f"seen={len(fams[f]['seen'])} lock={len(fams[f]['lock'])}")
    fam = fams['POL']
    lg, st = M132._fwd_capture(model, fam['seen'][:4], fam['suf_len'])
    assert st.shape[1] == M132.LAYERS
    g = gaps_of(fam, lg)
    assert abs(g[0] - g[1]) > 1e-6, 'gap not sensitive'
    # swap changes output
    d_st = st[0:1]
    lg2 = M132._fwd_swap(model, fam['seen'][1:2], d_st, SWAP_LAYERS,
                         fam['suf_len'], 'all')
    g2 = gaps_of(fam, lg2)
    log(f'smoke: base gaps {g[:2].round(3)} swapped recip gap {g2[0]:.3f}')
    assert abs(float(g2[0]) - float(g[1])) > 1e-6, 'swap had no effect'
    log('smoke PASS')
    return True


def run_main():
    t0 = time.time()
    from kv_bf_qwen14 import Engine
    pool = json.load(open(MAT, encoding='utf-8'))['pool']
    model = Engine()
    fams = build_family_materials(pool, model.tok)
    rng = np.random.RandomState(SEED)

    report = {'phase': 4142, 'seed': SEED, 'row': ROW_NAME,
              'materials_sha': json.load(open(MAT, encoding='utf-8'))
              ['pool_sha256'], 'families': {}}
    # ---------- G-PRE on seen only ----------
    base_seen, st_seen = {}, {}
    pre = {}
    for f in fams:
        lg, st = capture_family(model, fams[f], fams[f]['seen'], f)
        base_seen[f], st_seen[f] = lg, st
        g = gaps_of(fams[f], lg)
        nat = float(g[0::2].mean() - g[1::2].mean())
        pre[f] = {'nat_gap_seen': nat, 'donor_gap': float(g[0::2].mean()),
                  'recipient_gap': float(g[1::2].mean()),
                  'pass': bool(nat >= PRE_THRESHOLD)}
        log(f"G-PRE {f}: nat_gap={nat:+.4f} "
            f"(donor {g[0::2].mean():+.4f} / recip {g[1::2].mean():+.4f}) "
            f"pass={pre[f]['pass']}")
    if not all(pre[f]['pass'] for f in pre):
        verdict = ('ENDPOINT_PRECHECK_FAIL_' +
                   '_'.join(f for f in pre if not pre[f]['pass']))
        log(f'VERDICT: {verdict} (lockbox combos never captured)')
        report.update({'precheck': pre, 'verdict': verdict,
                       'elapsed_s': time.time() - t0})
        _save(report)
        return verdict

    # ---------- lockbox opening: capture lock ----------
    base_lock, st_lock = {}, {}
    for f in fams:
        lg, st = capture_family(model, fams[f], fams[f]['lock'], f)
        base_lock[f], st_lock[f] = lg, st

    # ---------- component v2 + gates ----------
    n_fail = 0
    for fi, f in enumerate(fams):
        fam = fams[f]
        d_seen, n_seen = delta_states(st_seen[f])
        d_lock, n_lock = delta_states(st_lock[f])
        d_cell = d_seen.mean(0)
        d_cell /= (np.linalg.norm(d_cell) + 1e-12)
        # LOO seen cos
        loo = []
        for i in range(n_seen):
            rest = np.delete(d_seen, i, axis=0).mean(0)
            rest /= (np.linalg.norm(rest) + 1e-12)
            loo.append(abs(cos(d_seen[i], rest)))
        q95_res = float(np.quantile(loo, 0.95))
        rho_seen = float(np.mean([cos(d_seen[i], np.delete(d_seen, i, 0)
                                  .mean(0) / (np.linalg.norm(
                                      np.delete(d_seen, i, 0).mean(0)) + 1e-12))
                                  > 0 for i in range(n_seen)]))
        cs_lock = [cos(d_lock[i], d_cell) for i in range(n_lock)]
        rho_unseen = float(np.mean([c > 0 for c in cs_lock]))
        gl1 = bool(rho_unseen >= rho_seen - RHO_MARGIN)
        # G-L2 pseudo: irrelevant-factor diffs (donor-donor, recip-recip)
        dh_d = st_seen[f][0::2, ROW, -1]
        dh_r = st_seen[f][1::2, ROW, -1]
        pseudo = []
        for _ in range(40):
            i, j = rng.choice(len(dh_d), 2, replace=False)
            pseudo.append(dh_d[i] - dh_d[j])
            i, j = rng.choice(len(dh_r), 2, replace=False)
            pseudo.append(dh_r[i] - dh_r[j])
        cs_pseudo = [abs(cos(p, d_cell)) for p in pseudo]
        gl2 = bool(np.median(cs_pseudo) <= q95_res)
        # G-L3 swap-rec: seen donors -> lock recipients, FULL_L39
        g_base = gaps_of(fam, base_lock[f])
        n_nat = float(g_base[0::2].mean() - g_base[1::2].mean())
        don_idx = [int(i % n_seen) for i in range(n_lock)]
        need = sorted(set(don_idx))
        dcache = {}
        for s in range(0, len(need), 16):
            ch = need[s:s + 16]
            _, stx = M132._fwd_capture(model, [fam['seen'][2 * d]
                                               for d in ch],
                                       fam['suf_len'])
            for k, d in enumerate(ch):
                dcache[d] = stx[k]
        dst = np.stack([dcache[i] for i in don_idx])
        rec_rows = list(range(1, n_lock * 2, 2))
        lg_sw = M132._fwd_swap(model, [fam['lock'][r] for r in rec_rows],
                               dst, SWAP_LAYERS, fam['suf_len'], 'all')
        g_sw = gaps_of(fam, lg_sw)
        d_sw = float((g_sw - g_base[1::2]).mean())
        rec_main = d_sw / (n_nat + 1e-12)
        gl3 = bool(rec_main >= L3_THRESHOLD)
        # G-L4 wrong-arm + random donors
        g_name = list(fams)[(fi + 1) % len(fams)]
        dw, _ = delta_states(st_seen[g_name])
        n_dw = min(len(dw), n_lock)
        # cross-family donor: align donor suffix columns to the recipient
        # family's suf_len (trim if longer, cycle-pad if shorter)
        sd = st_seen[g_name].shape[2]
        sr = fam['suf_len']
        col_idx = np.resize(np.arange(sd), sr)
        dst_w = np.stack([st_seen[g_name][2 * (i % n_dw)][:, col_idx, :]
                          for i in range(n_lock)])
        lg_w = M132._fwd_swap(model, [fam['lock'][r] for r in rec_rows],
                              dst_w, SWAP_LAYERS, fam['suf_len'], 'all')
        g_w = gaps_of(fam, lg_w)
        rec_wrong = float((g_w - g_base[1::2]).mean()) / (n_nat + 1e-12)
        shape = dst.shape
        rand = rng.standard_normal(shape).astype(np.float32)
        scale = np.linalg.norm(dst.reshape(shape[0], -1), axis=1)
        rand = rand.reshape(shape[0], -1)
        rand /= np.linalg.norm(rand, axis=1, keepdims=True)
        rand *= scale[:, None]
        rand = rand.reshape(shape)
        lg_r = M132._fwd_swap(model, [fam['lock'][r] for r in rec_rows],
                              rand, SWAP_LAYERS, fam['suf_len'], 'all')
        g_r = gaps_of(fam, lg_r)
        rec_rand = float((g_r - g_base[1::2]).mean()) / (n_nat + 1e-12)
        gl4 = bool(abs(rec_wrong) <= L4_RATIO * abs(rec_main)
                   and abs(rec_rand) <= L4_RATIO * abs(rec_main))
        fam_pass = bool(gl1 and gl2 and gl3 and gl4)
        n_fail += 0 if fam_pass else 1
        report['families'][f] = {
            'precheck': pre[f],
            'd_cell_norm': float(np.linalg.norm(d_seen.mean(0))),
            'rho_seen_loo': rho_seen, 'rho_unseen': rho_unseen,
            'lock_cos': cs_lock, 'G_L1': gl1,
            'pseudo_cos_med': float(np.median(cs_pseudo)),
            'seen_residual_q95': q95_res, 'G_L2': gl2,
            'nat_gap_lock': n_nat, 'rec_main': rec_main,
            'rec_wrong': rec_wrong, 'rec_rand': rec_rand,
            'G_L3': gl3, 'G_L4': gl4,
            'per_pair_gap_lock': [float(x) for x in g_base],
            'per_pair_gap_swap': [float(x) for x in g_sw],
            'family_pass': fam_pass,
        }
        log(f"{f}: rho {rho_seen:.2f}->{rho_unseen:.2f} L1={gl1} | "
            f"pseudo {np.median(cs_pseudo):.3f}<=q95 {q95_res:.3f} "
            f"L2={gl2} | rec {rec_main:.3f} (wrong {rec_wrong:.3f}/rand "
            f"{rec_rand:.3f}) L3={gl3} L4={gl4} => {fam_pass}")
    if n_fail == 0:
        verdict = 'LOCKBOX2_PASS'
    elif n_fail < len(fams):
        verdict = 'LOCKBOX2_PARTIAL'
    else:
        verdict = 'LOCKBOX2_FAIL'
    log(f'VERDICT: {verdict} ({len(fams) - n_fail}/{len(fams)} families)')
    report.update({'verdict': verdict, 'elapsed_s': time.time() - t0})
    _save(report)
    return verdict


def _save(report):
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['smoke', 'main'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    if a.stage == 'smoke':
        run_smoke()
    else:
        run_main()
    suffix = '' if a.stage == 'main' else '_smoke'
    with open(os.path.join(RES, f'run_log{suffix}.txt'), 'w',
              encoding='utf-8') as f:
        f.write('\n'.join(log_lines))


if __name__ == '__main__':
    main()
