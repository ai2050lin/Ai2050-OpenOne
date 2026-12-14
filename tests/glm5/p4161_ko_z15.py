"""P4161: corrected-index KO batch over all 44 atlas cells (13 ledger + 31 new).

AUDIT FIX: ledger cell names are 0-based (P4131 code + frozen-matrix value
check).  P4150 mapped block = L-1, i.e. KO'd the neighbouring head one layer
below every candidate; its 13/13 readout_or_none verdict is invalid and is
re-run here at the correct blocks.  Also: offline recomputation of the
P4137 Stage B gates (which used the same off-by-one) from frozen z_holdout
matrices.  F_sem / F_evt families are added (endpoint precheck gated).
PREREG_v1 frozen before main.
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
import p4129_dirfamily2 as M29             # PAST_W / FUT_W / SG_W / PL_W
import p4121_sempol as M21                 # semantic pairs (F_sem texts)
import p4122_clozesteer as M22             # cloze texts + POS/NEG words
from p4147_head_writer import fwd          # KO-capable forward (block 0-based)

M130.SUF_LEN = 1
SEED = 4161
HEAD_DIM = 128
RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4161_ko_z15')
P4160_REPORT = os.path.join(ROOT, 'tests', 'glm5', 'result',
                            'p4160_atlas_z15', 'report_rescan.json')
ATLAS_V1 = os.path.join(ROOT, 'tests', 'glm5', 'result',
                        'p4141_head_stage_c', 'head_atlas_v1.json')
P4137_RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4137_head_atlas_b')
PRECHECK_NAT = 0.3
N_RAND_CTRL = 2

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def classify(drop):
    if drop >= 0.50:
        return 'writer'
    if drop >= 0.10:
        return 'partial_contributor'
    return 'readout_or_none'


def load_cells():
    """44 cells: ledger 13 (family from atlas_v1) + new 31 (primary family
    = families_hit[0] of P4160 rescan).  Returns list of dicts with
    0-based block = number in name."""
    rescan = json.load(open(P4160_REPORT, encoding='utf-8'))
    atlas = json.load(open(ATLAS_V1, encoding='utf-8'))
    led_fam = {}
    for grp in ('seeds', 'new_candidates'):
        for item in atlas['ledger'].get(grp, []):
            if isinstance(item, dict) and 'cell' in item:
                led_fam[item['cell']] = item['family']
    # ledger new_candidates may be dict cell->info
    for grp, val in atlas['ledger'].items():
        if isinstance(val, dict):
            for cell, info in val.items():
                if isinstance(info, dict) and 'family' in info:
                    led_fam[cell] = info['family']
    cells = []
    for c in rescan['atlas_v1_cells']:
        l = int(c[1:c.index('h')])
        h = int(c[c.index('h') + 1:])
        cells.append({'cell': c, 'block': l, 'head': h,
                      'family': led_fam.get(c, 'F_cls'), 'source': 'ledger'})
    for c, info in rescan['new_candidates_1p5'].items():
        l = int(c[1:c.index('h')])
        h = int(c[c.index('h') + 1:])
        cells.append({'cell': c, 'block': l, 'head': h,
                      'family': info['families_hit'][0],
                      'z_max': info['z_max'], 'source': 'z15_new'})
    assert len(cells) == 44, f'expected 44 cells, got {len(cells)}'
    return cells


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


def zmat_for(fam):
    """frozen z matrix (40,32) for a family, median over dirs for F_cls."""
    if fam == 'F_cls':
        a = np.load(os.path.join(ROOT, 'tests', 'glm5', 'result',
                                 'p4086_attnprobe', 'z_attn.npy'))
        return np.median(a, axis=0)
    return np.load(os.path.join(ROOT, 'tests', 'glm5', 'result',
                                'p4131_head_atlas_a', f'z_head_{fam}.npy'))


def stage_b_recompute():
    """Offline: P4137 Stage B gates recomputed with 0-based interpretation
    (the frozen run used L-1).  Ledger new_candidates lack family info, so
    the family is derived from the frozen Stage-A matrices (argmax z >= 2.0
    at the 0-based cell -- G-R0 already verified all 13 cells hit >=2.0).
    Returns comparison dict."""
    atlas = json.load(open(ATLAS_V1, encoding='utf-8'))
    cands = []
    for item in atlas['ledger'].get('seeds', []):
        if isinstance(item, dict) and 'cell' in item:
            cands.append((item['cell'], item['family']))
    seen = {c for c, _ in cands}
    for grp, val in atlas['ledger'].items():
        if isinstance(val, dict):
            for cell in val:
                if cell not in seen:
                    cands.append((cell, None))
                    seen.add(cell)
    fam_mats = {f: zmat_for(f) for f in
                ('F_cls', 'F_sem', 'F_evt', 'F_syn_t', 'F_syn_n')}
    resolved = []
    for cell, fam in cands:
        L = int(cell[1:cell.index('h')])
        h = int(cell[cell.index('h') + 1:])
        if fam is None:
            zs = {f: float(m[L, h]) for f, m in fam_mats.items()}
            fam = max(zs, key=zs.get)     # argmax (>=2.0 guaranteed by G-R0)
        resolved.append((cell, fam, L, h))
    hold = {}
    for f in ('F_cls', 'F_sem', 'F_evt', 'F_syn_t', 'F_syn_n'):
        p = os.path.join(P4137_RES, f'z_holdout_{f}.npy')
        if os.path.exists(p):
            hold[f] = np.load(p)
    out = {'n_candidates': len(resolved), 'rows': []}
    n_b1_old = n_b1_new = 0
    frozen_path = os.path.join(P4137_RES, 'report_main.json')
    frozen = {}
    if os.path.exists(frozen_path):
        fr = json.load(open(frozen_path, encoding='utf-8'))
        for r in fr.get('results', []):
            frozen[r['cell']] = r.get('z_holdout_own')
    for cell, fam, L, h in resolved:
        if fam not in hold:
            continue
        z_new = float(hold[fam][L, h])          # corrected 0-based
        z_old = frozen.get(cell)                # frozen L-1 value
        b1_new = bool(z_new >= 2.0)
        b1_old = bool(z_old is not None and z_old >= 2.0)
        n_b1_new += b1_new
        n_b1_old += b1_old
        out['rows'].append({'cell': cell, 'family': fam,
                            'z_holdout_0based': round(z_new, 3),
                            'z_holdout_frozen_L-1': z_old,
                            'B1_corrected': b1_new,
                            'B1_frozen': b1_old})
    out['n_B1_corrected'] = n_b1_new
    out['n_B1_frozen'] = n_b1_old
    out['note'] = ('frozen Stage B run parsed ledger names as 1-based '
                   '(L-1 -> row); corrected here to 0-based; family for '
                   'new_candidates derived from Stage-A argmax')
    return out


def run_selftest():
    # CPU: cell parsing + 0-based chain consistency vs frozen z matrices
    cells = load_cells()
    assert all(c['block'] == int(c['cell'][1:c['cell'].index('h')])
               for c in cells), 'block must equal name number (0-based)'
    rng = np.random.RandomState(SEED)
    for c in rng.choice(cells, 6, replace=False):
        zm = zmat_for(c['family'])
        z_at_cell = float(zm[c['block'], c['head']])
        if c['source'] == 'z15_new':
            assert abs(z_at_cell - c['z_max']) < 0.02, \
                f'{c["cell"]}: matrix {z_at_cell} vs rescan {c["z_max"]}'
    log('selftest CPU PASS (0-based chain: name==block, z values match)')
    # GPU smoke: one KO forward + F_sem/F_evt precheck forward
    from kv_bf_glm9 import Engine
    model = Engine()
    tok = model.tok
    fams = M130  # noqa (keep linter quiet)
    texts_sm = M141.build_frames()['T_ref']['texts'][:4]
    lg0, _, _, _ = fwd(model, texts_sm)
    lg1, _, _, _ = fwd(model, texts_sm, ko=(31, [10]))
    assert np.isfinite(lg1).all() and not np.allclose(lg0, lg1), 'KO no-op'
    sem = [a for a, _ in M21.SEMANTIC_PAIRS[:4]] + \
          [b for _, b in M21.SEMANTIC_PAIRS[:4]]
    lg2, _, _, _ = fwd(model, sem)
    assert np.isfinite(lg2).all(), 'F_sem forward failed'
    aid = [tok.encode(w, add_special_tokens=False)[0] for w in M22.POS_WORDS]
    bid = [tok.encode(w, add_special_tokens=False)[0] for w in M22.NEG_WORDS]
    for w in M22.POS_WORDS + M22.NEG_WORDS:
        ids = tok.encode(w, add_special_tokens=False)
        assert len(ids) == 1, f'{w!r} not single token'
    log('selftest GPU PASS (KO branch + F_sem forward + probe roundtrip)')
    return True


def run_main():
    t0 = time.time()
    from kv_bf_glm9 import Engine
    import p4137_head_atlas_b as M137

    cells = load_cells()
    model = Engine()
    tok = model.tok
    rng = np.random.RandomState(SEED)
    report = {'phase': 4161, 'seed': SEED, 'n_cells': len(cells),
              'precheck': {}, 'families': {}, 'stageB_recompute': None}

    # ---------- Stage B offline recompute (no GPU) ----------
    report['stageB_recompute'] = stage_b_recompute()
    log(f"stageB recompute: B1 corrected="
        f"{report['stageB_recompute']['n_B1_corrected']}/13 "
        f"(frozen L-1: {report['stageB_recompute']['n_B1_frozen']}/13)")

    # ---------- endpoint frames ----------
    hold = M137.build_holdout()
    t_evt, fam_evt = M22.build_texts()
    frames = {
        'F_syn_t': {'texts': M141.build_frames()['T_ref']['texts'],
                    'A': M29.PAST_W, 'B': M29.FUT_W},
        'F_cls': {'texts': hold['F_cls']['texts'],
                  'A': M137.ANIMALS, 'B': M137.FOODS},
        'F_syn_n': {'texts': hold['F_syn_n']['texts'],
                    'A': M29.SG_W, 'B': M29.PL_W},
        'F_sem': {'texts': [t for pair in M21.SEMANTIC_PAIRS for t in pair],
                  'A': M22.POS_WORDS, 'B': M22.NEG_WORDS},
        'F_evt': {'texts': t_evt, 'A': M22.POS_WORDS, 'B': M22.NEG_WORDS,
                  'y_evt': np.where(fam_evt == 0, 1, -1)},
    }
    needed_fams = sorted({c['family'] for c in cells})
    log(f'families needed: {needed_fams}')

    for f in needed_fams:
        fr = frames[f]
        aid = [tok.encode(w, add_special_tokens=False)[0] for w in fr['A']]
        bid = [tok.encode(w, add_special_tokens=False)[0] for w in fr['B']]
        lg, _, _, _ = fwd(model, fr['texts'])
        g = lg[:, aid].mean(1) - lg[:, bid].mean(1)
        if f == 'F_evt':
            y = fr['y_evt']
        else:
            y = np.array([1, -1] * (len(g) // 2))
        nat = float(g[y == 1].mean() - g[y == -1].mean())
        fr['aid'], fr['bid'], fr['nat'], fr['y'] = aid, bid, nat, y
        fr['endpoint_usable'] = abs(nat) >= PRECHECK_NAT
        report['precheck'][f] = {'nat_logit': nat, 'n_texts': len(fr['texts']),
                                 'pass': bool(fr['endpoint_usable'])}
        log(f'precheck {f}: nat_logit={nat:+.3f} '
            f'usable={fr["endpoint_usable"]}')
        if f == 'F_syn_n' and not fr['endpoint_usable']:
            log('F_syn_n weak -> was/were backup frame')
            texts, ys = build_num_backup(
                [w.strip() for w in M137.ANIMALS[:10] + M137.FOODS[:10]])
            fr = {'texts': texts, 'A': [' was'], 'B': [' were']}
            aid = [tok.encode(w, add_special_tokens=False)[0]
                   for w in fr['A']]
            bid = [tok.encode(w, add_special_tokens=False)[0]
                   for w in fr['B']]
            lg, _, _, _ = fwd(model, texts)
            g = lg[:, aid].mean(1) - lg[:, bid].mean(1)
            y = np.array(ys)
            nat = float(g[y == 1].mean() - g[y == -1].mean())
            fr['aid'], fr['bid'], fr['nat'], fr['y'] = aid, bid, nat, y
            fr['endpoint_usable'] = abs(nat) >= PRECHECK_NAT
            frames[f] = fr
            report['precheck'][f] = {'nat_logit': nat, 'frame':
                                     'was_were_backup',
                                     'pass': bool(fr['endpoint_usable'])}
            log(f'precheck F_syn_n(backup): nat_logit={nat:+.3f}')

    # ---------- per-head KO ----------
    all_koed = {(c['block'], c['head']) for c in cells}
    for f in needed_fams:
        fr = frames[f]
        if not fr['endpoint_usable']:
            report['families'][f] = {'status': 'ENDPOINT_ABSENT',
                                     'nat_logit': fr['nat']}
            log(f'{f}: endpoint absent -> KO skipped')
            continue
        texts = fr['texts']
        y = fr['y']
        lg0, _, _, _ = fwd(model, texts)
        g0 = lg0[:, fr['aid']].mean(1) - lg0[:, fr['bid']].mean(1)
        nat = fr['nat']

        def drop_of(lg):
            g = lg[:, fr['aid']].mean(1) - lg[:, fr['bid']].mean(1)
            return float((nat - (g[y == 1].mean() - g[y == -1].mean()))
                         / abs(nat))

        base_gap = float(g0[y == 1].mean() - g0[y == -1].mean())
        fam_rep = {'base_nat_logit': nat, 'candidates': {}, 'controls': {}}
        fam_cells = [c for c in cells if c['family'] == f]
        for c in fam_cells:
            lgk, _, _, _ = fwd(model, texts, ko=(c['block'], [c['head']]))
            d = drop_of(lgk)
            fam_rep['candidates'][c['cell']] = {
                'block': c['block'], 'head': c['head'], 'drop': d,
                'role': classify(d), 'source': c['source'],
                'z_max': c.get('z_max')}
            log(f'{f} KO {c["cell"]} (b{c["block"]}h{c["head"]}): '
                f'drop={d:+.3f} -> {classify(d)}')
        for ci in range(N_RAND_CTRL):
            while True:
                b = int(rng.randint(15, 38))
                h = int(rng.randint(0, 32))
                if (b, h) not in all_koed:
                    all_koed.add((b, h))
                    break
            lgk, _, _, _ = fwd(model, texts, ko=(b, [h]))
            d = drop_of(lgk)
            fam_rep['controls'][f'L{b}h{h}'] = {'drop': d,
                                                'role': classify(d)}
            log(f'{f} KO ctrl L{b}h{h}: drop={d:+.3f}')
        fam_rep['base_gap_check'] = base_gap
        report['families'][f] = fam_rep

    # ---------- verdict ----------
    roles = {}
    for f, fr in report['families'].items():
        for name, x in fr.get('candidates', {}).items():
            roles[name] = (f, x['role'], x['drop'])
    counts = {}
    for _, r, _ in roles.values():
        counts[r] = counts.get(r, 0) + 1
    ctrl_max = max((x['drop'] for fr in report['families'].values()
                    for x in fr.get('controls', {}).values()),
                   default=0.0)
    g_k2 = bool(ctrl_max < 0.10)
    report['role_counts'] = counts
    report['roles'] = roles
    report['controls_max_drop'] = ctrl_max
    report['G_K2_controls_below_10pct'] = g_k2
    report['verdict'] = ('KO_Z15_CORRECTED_'
                         f'{counts.get("writer", 0)}W_'
                         f'{counts.get("partial_contributor", 0)}P_'
                         f'{counts.get("readout_or_none", 0)}R'
                         + ('' if g_k2 else '|CTRL_FAIL'))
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
    ap = __import__('argparse').ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['selftest', 'main'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    if a.stage == 'selftest':
        run_selftest()
    else:
        run_main()
