"""P4141 head-atlas Stage C: within-family frame scan of the L31h10 tense
signal + head_atlas_v1 downgrade ledger.

Prereg: tests/glm5/result/p4141_head_stage_c/PREREG_v1.md (frozen pre-main).
Reuses P4137 frozen capture recipe (gpu_capture_holdout) and permutation
nulls verbatim. 6 tense frames x 20 noun pairs; T_ref = P4137 F_syn_t text
(same-session anchor, must reproduce z >= 5.27). Verdict tree in prereg.
Model: glm4-9b, GPU serial (after P4140 qwen run).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4070_entitycirc as P70          # TOK_PATH (glm tokenizer)
import p4129_dirfamily2 as M29          # frozen PAST_W / FUT_W
from p4137_head_atlas_b import (gpu_capture_holdout, perm_null_from_rows,
                                ANIMALS, FOODS)

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4141_head_stage_c')
ATLAS_V0 = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4134_ledger_merge',
                        'head_atlas_v0.json')
ATLAS_V1 = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4141_head_stage_c',
                        'head_atlas_v1.json')
TARGET = 'L31h10'
SEED = 4141
N_PERM = 200
Q999_REF = 5.2687225          # P4137 F_syn_t calibration (prereg anchor)

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def z_of(cell, z_head, f):
    L = int(cell[1:cell.index('h')]) - 1
    h = int(cell[cell.index('h') + 1:])
    return float(z_head[f][L, h])


def build_frames():
    places = ['the shed', 'the yard', 'the barn', 'the field']
    pairs = list(zip(ANIMALS, FOODS))          # 20 glm-validated nouns

    def frame(text_fn):
        texts, ys = [], []
        for i, (a, b) in enumerate(pairs):
            plc = places[i % 4]
            texts.append(text_fn(a, plc, past=True))
            ys.append(1)
            texts.append(text_fn(b, plc, past=False))
            ys.append(-1)
        return {'texts': texts, 'y': ys,
                'A': M29.PAST_W, 'B': M29.FUT_W}

    fams = {
        'T_ref': frame(lambda n, p, past: (
            f'The{n} rested in {p}.' if past else f'The{n} will rest in {p}.')),
        'T1': frame(lambda n, p, past: (
            f'The{n} slept near the shed.' if past
            else f'The{n} will sleep near the shed.')),
        'T2': frame(lambda n, p, past: (
            f'The{n} walked to the river.' if past
            else f'The{n} will walk to the river.')),
        'T3': frame(lambda n, p, past: (
            f'The{n} ate in the yard.' if past
            else f'The{n} will eat in the yard.')),
        'T4': frame(lambda n, p, past: (
            f'The{n} drank from the stream.' if past
            else f'The{n} will drink from the stream.')),
        'T5': frame(lambda n, p, past: (
            f'Yesterday the{n} rested in {p}.' if past
            else f'Tomorrow the{n} will rest in {p}.')),
    }
    return fams


def run_main():
    t0 = time.time()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(P70.TOK_PATH),
                                        trust_remote_code=True)
    # vocab roundtrip assertion (discipline: entity_vocab style)
    for w in ANIMALS + FOODS:
        ids = tok.encode(w, add_special_tokens=False)
        assert len(ids) == 1 and tok.decode(ids) == w, f'vocab fail {w!r}'
    log('glm vocab roundtrip: 40/40 PASS')
    fams = build_frames()
    n_tot = sum(len(fams[f]['texts']) for f in fams)
    log('frames: ' + ' '.join(f'{f}={len(fams[f]["texts"])}' for f in fams))
    z_head, gap_rows = gpu_capture_holdout(fams, tok)
    log(f'capture done {time.time() - t0:.0f}s')
    for f in fams:
        np.save(os.path.join(RES, f'z_stageC_{f}.npy'), z_head[f])
        np.save(os.path.join(RES, f'gaprows_{f}.npy'), gap_rows[f])

    calib, z_t = {}, {}
    for f in fams:
        nulls = perm_null_from_rows(gap_rows[f], n_perm=N_PERM, seed=SEED)
        calib[f] = {'q999': float(np.quantile(np.abs(nulls), 0.999)),
                    'q95': float(np.quantile(np.abs(nulls), 0.95))}
        z_t[f] = z_of(TARGET, z_head, f)
        log(f'{f}: z(L31h10)={z_t[f]:.3f} q999={calib[f]["q999"]:.3f} '
            f'q95={calib[f]["q95"]:.3f}')
    anchor_pass = bool(z_t['T_ref'] >= Q999_REF)
    new_frames = ['T1', 'T2', 'T3', 'T4', 'T5']
    passes = {f: bool(z_t[f] >= calib[f]['q999']) for f in new_frames}
    n_pass = sum(passes.values())
    if not anchor_pass:
        verdict = 'ANCHOR_FAIL_NO_VERDICT'
    elif n_pass >= 4:
        verdict = 'TENSE_SIGNAL_FRAME_GENERAL'
    elif n_pass >= 1:
        verdict = 'TENSE_SIGNAL_FRAME_PARTIAL'
    else:
        verdict = 'TENSE_SIGNAL_FRAME_BOUND'

    # diagnostics: top-5 heads per frame; animal/food subgroup z
    tops = {}
    for f in fams:
        zf = z_head[f]
        flat = [(f'L{l + 1}h{h}', float(zf[l, h]))
                for l in range(zf.shape[0]) for h in range(zf.shape[1])]
        flat.sort(key=lambda x: -x[1])
        tops[f] = flat[:5]
        log(f'top5 {f}: {[(c, round(v, 2)) for c, v in flat[:5]]}')
    sub = {}
    for f in fams:
        rows = gap_rows[f]                    # (L, 40, 32)
        L = int(TARGET[1:TARGET.index('h')]) - 1
        h = int(TARGET[TARGET.index('h') + 1:])
        zr = rows[L, :, h]                    # per-row z, y-signed
        # rows alternate: even=animal(+1), odd=food(-1) -> y-signed already
        za = float(np.median(zr[0::2]))
        zb = float(np.median(zr[1::2]))
        sub[f] = {'animal_med': za, 'food_med': zb}
    # cross-family silence from P4137 saved data (no GPU)
    p4137 = json.load(open(os.path.join(
        ROOT, 'tests', 'glm5', 'result', 'p4137_head_atlas_b',
        'report_main.json'), encoding='utf-8'))
    fam_others = None
    for x in p4137['results']:
        if x['cell'] == TARGET:
            fam_others = {**{x['family']: x['z_holdout_own']},
                          **x['z_holdout_others']}
    report = {
        'phase': 4141, 'target': TARGET, 'seed': SEED,
        'frames': {f: len(fams[f]['texts']) for f in fams},
        'z_target_per_frame': z_t, 'calibration': calib,
        'anchor': {'T_ref_z': z_t['T_ref'], 'threshold': Q999_REF,
                   'pass': anchor_pass},
        'new_frame_pass': passes, 'n_new_pass': n_pass,
        'top5_per_frame': tops, 'subgroup_z': sub,
        'cross_family_z_p4137': fam_others,
        'verdict': verdict, 'elapsed_s': time.time() - t0,
    }
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as f2:
        json.dump(report, f2, ensure_ascii=False, indent=1)
    log(f'new-frame pass: {n_pass}/5 {passes}')
    log(f'VERDICT: {verdict}')


def run_ledger():
    """head_atlas_v1: downgrade annotations + Stage C verdict (zero GPU)."""
    v0 = json.load(open(ATLAS_V0, encoding='utf-8'))
    rep = json.load(open(os.path.join(RES, 'report_main.json'),
                         encoding='utf-8'))
    v1 = dict(v0)
    v1['phase'] = 4141
    v1['type'] = 'head_atlas_v1'
    note = []
    seeds = []
    for s in v0['ledger']['seeds']:
        s2 = dict(s)
        s2['status'] = 'frame_bound_candidate'
        s2['downgrade'] = ('Stage B 0/13 own-family reproduction fail '
                           '(P4137); P4092/P4095 confirmation chain scope '
                           'limited to original frame')
        seeds.append(s2)
    nc = {}
    for cell, v in v0['ledger']['new_candidates'].items():
        v2 = dict(v)
        v2['status'] = 'frame_bound_candidate'
        v2['downgrade'] = 'Stage B 0/13 own-family reproduction fail (P4137)'
        nc[cell] = v2
    nc[TARGET] = {
        'families_hit': ['F_syn_t'],
        'status': 'stage_c_' + rep['verdict'],
        'stage_c': {k: rep[k] for k in ('z_target_per_frame',
                                        'new_frame_pass', 'n_new_pass',
                                        'anchor')},
        'note': ('Stage B discovery: silent in 4/5 holdout frames '
                 '(|z|<0.21), strong only in tense frame z=9.26'),
    }
    v1['ledger'] = {'seeds': seeds, 'new_candidates': nc}
    v1['note'] = (str(v0.get('note', '')) + ' | v1: 13 candidates downgraded '
                  'to frame-bound (P4137 Stage B 0/13); L31h10 tense signal '
                  'adjudicated Stage C: ' + rep['verdict'])
    with open(ATLAS_V1, 'w', encoding='utf-8') as f:
        json.dump(v1, f, ensure_ascii=False, indent=1)
    log(f'head_atlas_v1 written: {ATLAS_V1}')
    log('13 candidates -> frame_bound_candidate; L31h10 -> '
        + rep['verdict'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='main',
                    choices=['main', 'ledger'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    if a.stage == 'main':
        run_main()
    else:
        run_ledger()
    suffix = '' if a.stage == 'main' else '_ledger'
    with open(os.path.join(RES, f'run_log{suffix}.txt'), 'w',
              encoding='utf-8') as f:
        f.write('\n'.join(log_lines))


if __name__ == '__main__':
    main()
