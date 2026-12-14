"""P4150: head-atlas candidate causal-role batch annotation (glm4-9b).

Per-head KO (zero head block before o_proj) on each family's frozen frame;
behavioral endpoint drop classifies each candidate as writer (>=50%),
partial contributor (10-50%), or readout/none (<10%). Extends P4147
single-cluster result to all 13 atlas candidates. PREREG_v1 frozen.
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

import p4130_glm_ladder as M130            # glm pipeline (SUF_LEN global)
import p4141_head_stage_c as M141          # frozen T_ref frames
import p4129_dirfamily2 as M29             # PAST_W / FUT_W probes
from p4147_head_writer import fwd          # verified KO-capable forward

M130.SUF_LEN = 1
SEED = 4150
HEAD_DIM = 128
RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4150_head_roles')

# candidate -> (family, block_idx0, head)   block_idx0 = layer-1
CANDS = {
    'F_syn_t': [('L15h8', 14, 8), ('L26h19', 25, 19), ('L28h4', 27, 4),
                ('L28h13', 27, 13), ('L30h14', 29, 14), ('L31h10', 30, 10)],
    'F_syn_n': [('L26h20', 25, 20), ('L32h23', 31, 23), ('L32h26', 31, 26),
                ('L33h24', 32, 24)],
    'F_cls':   [('L24h9', 23, 9), ('L31h14', 30, 14), ('L38h27', 37, 27)],
}
N_RAND_CTRL = 2          # random heads per family (same layer span)
PRECHECK_NAT = 0.3       # min |nat_logit| for a family to be KO-tested

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def build_num_backup(sg):
    """P4138-style subject-verb-agreement frame (was/were endpoint)."""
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


def classify(drop):
    if drop >= 0.50:
        return 'writer'
    if drop >= 0.10:
        return 'partial_contributor'
    return 'readout_or_none'


def run_main():
    t0 = time.time()
    from kv_bf_glm9 import Engine
    import p4137_head_atlas_b as M137

    model = Engine()
    tok = model.tok
    rng = np.random.RandomState(SEED)
    report = {'phase': 4150, 'seed': SEED, 'precheck_nat_gate': PRECHECK_NAT,
              'families': {}, 'precheck': {}}

    frames = {}
    # tense: P4141 T_ref (P4147 verified nat=2.57 logit domain)
    frames['F_syn_t'] = {'texts': M141.build_frames()['T_ref']['texts'],
                         'A': M29.PAST_W, 'B': M29.FUT_W}
    # number + cls: P4137 holdout frames
    hold = M137.build_holdout()
    frames['F_syn_n'] = {'texts': hold['F_syn_n']['texts'],
                         'A': M29.SG_W, 'B': M29.PL_W}
    frames['F_cls'] = {'texts': hold['F_cls']['texts'],
                       'A': M137.ANIMALS, 'B': M137.FOODS}

    # ---------- endpoint precheck (logit domain) ----------
    for f, fr in frames.items():
        aid = [tok.encode(w, add_special_tokens=False)[0] for w in fr['A']]
        bid = [tok.encode(w, add_special_tokens=False)[0] for w in fr['B']]
        lg, _, _, _ = fwd(model, fr['texts'])
        g = lg[:, aid].mean(1) - lg[:, bid].mean(1)
        y = np.array([1, -1] * (len(g) // 2))
        nat = float(g[y == 1].mean() - g[y == -1].mean())
        sep = float(np.mean((g[y == 1] > g[y == -1]) == (y[y == 1] == 1)))
        report['precheck'][f] = {'nat_logit': nat,
                                 'sign_consistency': float(
                                     np.mean(np.sign(g) == y))}
        log(f'precheck {f}: nat_logit={nat:+.3f} '
            f'sign={report["precheck"][f]["sign_consistency"]:.2f}')
        if f == 'F_syn_n' and abs(nat) < PRECHECK_NAT:
            log('F_syn_n endpoint weak -> switching to was/were backup frame')
            texts, ys = build_num_backup(
                [w.strip() for w in M137.ANIMALS[:10] + M137.FOODS[:10]])
            fr = {'texts': texts, 'A': [' was'], 'B': [' were']}
            frames[f] = fr
            aid = [tok.encode(w, add_special_tokens=False)[0] for w in fr['A']]
            bid = [tok.encode(w, add_special_tokens=False)[0] for w in fr['B']]
            lg, _, _, _ = fwd(model, texts)
            g = lg[:, aid].mean(1) - lg[:, bid].mean(1)
            y = np.array(ys)
            nat = float(g[y == 1].mean() - g[y == -1].mean())
            report['precheck'][f] = {
                'nat_logit': nat, 'frame': 'was_were_backup',
                'sign_consistency': float(np.mean(np.sign(g) == y))}
            log(f'precheck F_syn_n(backup): nat_logit={nat:+.3f}')
        fr['aid'], fr['bid'] = aid, bid
        fr['nat'] = nat
        fr['endpoint_usable'] = abs(nat) >= PRECHECK_NAT

    # ---------- per-head KO ----------
    for f, fr in frames.items():
        if not fr['endpoint_usable']:
            report['families'][f] = {'status': 'ENDPOINT_ABSENT',
                                     'nat_logit': fr['nat']}
            log(f'{f}: endpoint absent (nat={fr["nat"]:+.3f}) -> skip KO')
            continue
        texts = fr['texts']
        y = np.array([1, -1] * (len(texts) // 2))
        lg0, _, _, _ = fwd(model, texts)
        g0 = lg0[:, fr['aid']].mean(1) - lg0[:, fr['bid']].mean(1)
        nat = fr['nat']

        def drop_of(lg):
            g = lg[:, fr['aid']].mean(1) - lg[:, fr['bid']].mean(1)
            return float((nat - (g[y == 1].mean() - g[y == -1].mean()))
                         / abs(nat))

        fam_rep = {'base_nat_logit': nat, 'candidates': {}, 'controls': {}}
        for name, b, h in CANDS[f]:
            lgk, _, _, _ = fwd(model, texts, ko=(b, [h]))
            d = drop_of(lgk)
            fam_rep['candidates'][name] = {
                'block': b, 'head': h, 'drop': d, 'role': classify(d)}
            log(f'{f} KO {name}: drop={d:+.3f} -> {classify(d)}')
        # multi-block cluster KO deferred: fwd supports one block per call,
        # sequential per-block KO is not equivalent to simultaneous KO
        # (states shift between blocks) -- registered as limitation
        # random controls
        for ci in range(N_RAND_CTRL):
            while True:
                b = int(rng.randint(15, 38))
                h = int(rng.randint(0, 32))
                if (f, (b, h)) not in [(cf, (cb, ch))
                                       for cf, cl in CANDS.items()
                                       for _, cb, ch in cl]:
                    break
            lgk, _, _, _ = fwd(model, texts, ko=(b, [h]))
            d = drop_of(lgk)
            fam_rep['controls'][f'L{b + 1}h{h}'] = {'drop': d,
                                                    'role': classify(d)}
            log(f'{f} KO ctrl L{b + 1}h{h}: drop={d:+.3f}')
        report['families'][f] = fam_rep

    # ---------- verdict summary ----------
    roles = {}
    for f, fr in report['families'].items():
        if 'candidates' not in fr:
            continue
        for name, x in fr['candidates'].items():
            roles[name] = (f, x['role'], x['drop'])
    counts = {}
    for _, r, _ in roles.values():
        counts[r] = counts.get(r, 0) + 1
    report['role_counts'] = counts
    report['roles'] = {k: v for k, v in roles.items()}
    report['verdict'] = 'HEAD_ROLE_ANNOTATED_' + json.dumps(counts)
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
