"""P4138 number-agreement endpoint remade + state-swap ladder.

Prereg: tests/glm5/result/p4138_number_endpoint/PREREG_v1.md
Reuses P4132 frozen machinery (_fwd_capture/_fwd_swap/_offline_readout/
twins/perm_utils) with new material: subject-verb agreement endpoint.
Model: qwen3-14b, GPU serial discipline.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.getcwd(), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4132_syn_ladder as B            # frozen machinery
import p4122_clozesteer as P122          # softmax
import perm_utils as PU

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4138_number_endpoint')
SEED = 4138
N_PERM = 1000
N_BOOT = 1000
TAG = 'number_agreement'

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def build_texts(tok):
    import p4136_d2_exam as M36
    nouns = M36.resolve_nouns(tok, n_need=40)
    texts = []
    for n, npl in nouns:
        texts.append(f'Everyone could see that the {n} near the garden')
        texts.append(f'Everyone could see that the {npl} near the garden')
    fam = np.array([0, 1] * 40)
    suf = ' near the garden'
    sid = tok.encode(suf, add_special_tokens=False)
    assert len(sid) == 3, sid
    for t in texts:
        ids = tok.encode(t, add_special_tokens=False)
        assert ids[-3:] == sid, t
    for w in (' was', ' were'):
        wid = tok.encode(w, add_special_tokens=False)
        assert len(wid) == 1 and tok.decode(wid) == w, w
    return texts, fam, suf


def main():
    from kv_bf_qwen14 import Engine
    t0 = time.time()
    model = Engine()
    texts, fam, suf = build_texts(model.tok)
    out = B.run_arm(model, texts, fam, [' was'], [' were'], suf, 3, TAG)
    out['phase'] = 4138
    out['material'] = 'number-agreement cloze (P4136 noun pool x40)'
    verdict_map = {'SUFFICIENCY_FULL_CLOSED': 'NUMBER_ENDPOINT_CLOSED'}
    out['verdict_final'] = verdict_map.get(out['verdict'], out['verdict'])
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=float)
    log(f"nat_gap={out.get('nat_gap'):.4f} "
        f"verdict={out.get('verdict')} -> {out['verdict_final']}")
    log(f'elapsed {time.time() - t0:.0f}s')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='main', choices=['main'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    main()
    with open(os.path.join(RES, 'run_log.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(log_lines))
