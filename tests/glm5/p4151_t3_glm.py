"""P4151: cross-model replication T3 -- tail-channel three criteria on
glm4-9b (full-swap restore / norm control / late-band localization), plus
wrong-family & shuffled-donor non-specific carrying characterization.
Frames: P4141 T_ref (tense), P4137 F_syn_n (number; was/were backup if
endpoint weak). PREREG_v1 frozen. Run after P4150 (GPU serial, glm).
"""
import os
import sys
import json
import time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4130_glm_ladder as M130
import p4141_head_stage_c as M141
import p4129_dirfamily2 as M29
import p4137_head_atlas_b as M137

M130.SUF_LEN = 1
SEED = 20261215
LAYERS = M130.LAYERS
RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4151_t3_glm')
PRECHECK_NAT = 0.3
LATE = 20                      # block index >= 20 = late band (P4147 parity)

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def build_num_backup(sg):
    plmap = {'mouse': 'mice', 'wolf': 'wolves', 'goose': 'geese'}
    plc = ['the shed', 'the yard', 'the barn', 'the field']
    texts, ys = [], []
    for i, n in enumerate(sg):
        npl = plmap.get(n, n + 's')
        p = plc[i % 4]
        texts.append(f'The keeper said that the {n} was resting in {p}.')
        ys.append(1)
        texts.append(f'The keeper said that the {npl} were resting in {p}.')
        ys.append(-1)
    return texts, ys


def run_main():
    t0 = time.time()
    from kv_bf_glm9 import Engine
    model = Engine()
    tok = model.tok
    rng = np.random.RandomState(SEED)
    report = {'phase': 4151, 'seed': SEED, 'layers': LAYERS,
              'late_band_from': LATE, 'families': {}, 'precheck': {}}

    frames = {
        'TENSE': {'texts': M141.build_frames()['T_ref']['texts'],
                  'A': M29.PAST_W, 'B': M29.FUT_W},
        'NUM': {'texts': M137.build_holdout()['F_syn_n']['texts'],
                'A': M29.SG_W, 'B': M29.PL_W},
    }

    for f, fr in frames.items():
        aid = [tok.encode(w, add_special_tokens=False)[0] for w in fr['A']]
        bid = [tok.encode(w, add_special_tokens=False)[0] for w in fr['B']]
        lg, _ = M130._fwd_capture(model, fr['texts'])
        g = lg[:, aid].mean(1) - lg[:, bid].mean(1)
        y = np.array([1, -1] * (len(g) // 2))
        nat = float(g[y == 1].mean() - g[y == -1].mean())
        report['precheck'][f] = {'nat_logit': nat,
                                 'sign_consistency':
                                 float(np.mean(np.sign(g) == y))}
        log(f'precheck {f}: nat_logit={nat:+.3f}')
        if f == 'NUM' and abs(nat) < PRECHECK_NAT:
            log('NUM endpoint weak -> was/were backup frame')
            texts, ys = build_num_backup(
                [w.strip() for w in M137.ANIMALS[:10] + M137.FOODS[:10]])
            fr = {'texts': texts, 'A': [' was'], 'B': [' were']}
            frames[f] = fr
            aid = [tok.encode(w, add_special_tokens=False)[0]
                   for w in fr['A']]
            bid = [tok.encode(w, add_special_tokens=False)[0]
                   for w in fr['B']]
            lg, _ = M130._fwd_capture(model, texts)
            g = lg[:, aid].mean(1) - lg[:, bid].mean(1)
            y = np.array(ys)
            nat = float(g[y == 1].mean() - g[y == -1].mean())
            report['precheck'][f] = {
                'nat_logit': nat, 'frame': 'was_were_backup',
                'sign_consistency': float(np.mean(np.sign(g) == y))}
            log(f'precheck NUM(backup): nat_logit={nat:+.3f}')
        fr['aid'], fr['bid'], fr['nat'] = aid, bid, nat

        texts = fr['texts']
        n2 = len(texts) // 2
        don_rows = list(range(0, len(texts), 2))
        rec_rows = list(range(1, len(texts), 2))

        base_lg, st = M130._fwd_capture(model, texts)
        g = base_lg[:, aid].mean(1) - base_lg[:, bid].mean(1)
        g_rec = g[rec_rows]
        g_rec_base = float(g[rec_rows].mean())
        nat = fr['nat']
        don_st = st[don_rows]                    # (n2, L, 1, 4096)
        rec_st = st[rec_rows]
        W = st.shape[-1]

        def restore(lg):
            # P4143 displacement convention: baseline shift / nat
            gg = lg[:, aid].mean(1) - lg[:, bid].mean(1)
            return float((gg.mean() - g_rec_base) / nat)

        donor_gap_base = float(g[don_rows].mean())
        full_displacement_ref = float(donor_gap_base - g_rec_base)

        arms = {}
        all_layers = set(range(1, LAYERS))
        late_layers = set(range(LATE + 1, LAYERS))
        early_layers = set(range(1, LATE + 1))

        # 1. full swap (donor per-recipient, aligned pairs)
        arms['full'] = restore(M130._fwd_swap(model, [texts[r] for r in
                                                     rec_rows],
                                              don_st, all_layers, 'last'))
        # 2. norm control (recipient rescaled to donor ensemble norm profile)
        prof = np.linalg.norm(don_st[:, :, 0, :], axis=-1).mean(0)  # (L,)
        rn = np.linalg.norm(rec_st[:, :, 0, :], axis=-1) + 1e-12
        unit_rec = rec_st[:, :, 0, :] / rn[:, :, None]
        normed = (unit_rec * prof[None, :, None]).astype(np.float32)
        dst = rec_st.copy()
        dst[:, :, 0, :] = normed
        arms['norm'] = restore(M130._fwd_swap(model, [texts[r] for r in
                                                      rec_rows],
                                              dst, all_layers, 'last'))
        # 3/4. band swaps
        arms['early_band'] = restore(M130._fwd_swap(model, [texts[r] for r
                                                            in rec_rows],
                                                    don_st, early_layers,
                                                    'last'))
        arms['late_band'] = restore(M130._fwd_swap(model, [texts[r] for r
                                                           in rec_rows],
                                                   don_st, late_layers,
                                                   'last'))
        # 5. wrong-family donor (other family's donor states)
        other = 'NUM' if f == 'TENSE' else 'TENSE'
        arms['_needs_other'] = other   # filled in second pass below
        # 6. shuffled donor (permutation within family, no identity)
        perm = rng.permutation(n2)
        while np.all(perm == np.arange(n2)):
            perm = rng.permutation(n2)
        arms['shuffled'] = restore(M130._fwd_swap(model, [texts[r] for r
                                                          in rec_rows],
                                                  don_st[perm], all_layers,
                                                  'last'))

        fam_rep = {'nat_logit': nat,
                   'donor_gap_base': donor_gap_base,
                   'g_rec_base': g_rec_base,
                   'full_displacement_ref': full_displacement_ref,
                   'arms': arms, 'per_pair_full': None}
        # per-pair raw restore for full arm
        lg_full = M130._fwd_swap(model, [texts[r] for r in rec_rows],
                                 don_st, all_layers, 'last')
        gg = lg_full[:, aid].mean(1) - lg_full[:, bid].mean(1)
        fam_rep['per_pair_full'] = ((gg - g_rec_base) / nat).tolist()
        report['families'][f] = fam_rep
        log(f'{f}: full={arms["full"]:.3f} norm={arms["norm"]:+.3f} '
            f'early={arms["early_band"]:.3f} late={arms["late_band"]:.3f} '
            f'shuffled={arms["shuffled"]:.3f}')

    # second pass: wrong-family donor injection
    order = list(frames)
    for f in order:
        fr, fr_oth = frames[f], frames[order[1] if order[0] == f else order[0]]
        if f == 'TENSE':
            fr_oth = frames['NUM']
        else:
            fr_oth = frames['TENSE']
        aid, bid = fr['aid'], fr['bid']
        texts = fr['texts']
        n2 = len(texts) // 2
        rec_rows = list(range(1, len(texts), 2))
        _, st_oth = M130._fwd_capture(model, fr_oth['texts'])
        don_oth = st_oth[::2]                     # other family donor rows
        # tile/crop to n2 recipients
        idx = np.resize(np.arange(don_oth.shape[0]), n2)
        don_w = don_oth[idx]
        nat = fr['nat']

        lg = M130._fwd_swap(model, [texts[r] for r in rec_rows], don_w,
                            set(range(1, LAYERS)), 'last')
        gg = lg[:, aid].mean(1) - lg[:, bid].mean(1)
        rec = float((gg.mean() - report['families'][f]['g_rec_base']) / nat)
        report['families'][f]['arms']['wrong_family'] = rec
        del report['families'][f]['arms']['_needs_other']
        oth_name = 'NUM' if f == 'TENSE' else 'TENSE'
        log(f'{f}: wrong_family(donor={oth_name})={rec:+.3f}')

    # ---------- gates ----------
    gates = {}
    for f in order:
        a = report['families'][f]['arms']
        full = a['full']
        gates[f] = {
            'T3_1_full_ge_0.8': bool(full >= 0.8),
            'T3_2_norm_le_0.05full': bool(abs(a['norm'])
                                          <= 0.05 * max(full, 1e-9)),
            'T3_3_late_ge_0.9full': bool(a['late_band'] >= 0.9 * full),
            'T3_3_early_le_0.1full': bool(a['early_band'] <= 0.1 * full),
        }
    report['gates'] = gates
    n_pass = sum(1 for f in order if all(gates[f].values()))
    report['verdict'] = ('T3_REPLICATED' if n_pass == len(order)
                         else f'T3_PARTIAL_{n_pass}of{len(order)}')
    report['elapsed_s'] = round(time.time() - t0, 1)

    os.makedirs(RES, exist_ok=True)
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(report, fh, indent=1, default=bool)
    with open(os.path.join(RES, 'main_console.log'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(log_lines))
    log(f'VERDICT: {report["verdict"]} ({report["elapsed_s"]}s)')
    return True


if __name__ == '__main__':
    run_main()
