# -*- coding: utf-8 -*-
"""P6q (3927): ISO0 full-layer r-profile vs frozen FULL profile — layer
distribution of context suppression on entity class geometry (A/B vocab).
Verdict gates preregistered in P6Q_ISO_FULL_PROFILE_PREREG_v1.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from kv_bf_glm9 import Engine                                    # noqa: E402
import p6c_isa_expanded as p6c                                   # noqa: E402
import p6h_seed_replication as p6h                               # noqa: E402
from p6a_isa_first import entity_mean, r_between                 # noqa: E402

OUT = Path('tests/gpt5/result/p6q_iso_full_profile')
LAYERS = tuple(range(2, 40, 2))          # 19 layers, == frozen FULL grid
FROZEN = {
    'A': json.load(open('tests/gpt5/result/p6c_isa_expanded/report.json',
                        encoding='utf-8'))['geometry']['r_scan'],
    'B': json.load(open('tests/gpt5/result/p6h_seed_replication/report.json',
                        encoding='utf-8'))['geometry']['r_scan'],
}
EARLY = (2, 4, 6, 8, 10, 12, 14, 16)
LATE = (28, 30, 32, 34, 36, 38)
GATE = 0.02


def vocab_labels(mod):
    ents, labels, l1n = [], [], []
    for g, cs in mod.GROUPS.items():
        for c, es in cs.items():
            li = len(l1n)
            l1n.append(c)
            for e in es:
                ents.append(e)
                labels.append(li)
    return ents, labels


def r_of(states, esp, labels):
    em = entity_mean(states, esp)
    return float(r_between(em, list(labels), sorted(set(labels))))


def verdict_from(d_early, d_late):
    """d = supp(B) - supp(A), per window (positive: B suppressed more)."""
    diff = d_late - d_early
    if diff >= GATE:
        return 'LATE-DOMINANT'
    if diff <= -GATE:
        return 'EARLY-DOMINANT'
    return 'UNIFORM'


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    model = Engine()
    prof = {}
    cells = (('A', p6c),) if smoke else (('A', p6c), ('B', p6h))
    for tag, mod in cells:
        ents, labels = vocab_labels(mod)
        if smoke:
            ents, labels = ents[:16], labels[:16]
        p0 = list(ents)
        esp = [list(range(len(model.tok.encode(p, add_special_tokens=False))))
               for p in p0]
        H0 = p6h.capture_fixed(model, p0, esp, esp, LAYERS)[0]
        assert len(H0[2]) == len(p0)
        r_iso0 = {L: round(r_of(H0[L], esp, labels), 4) for L in LAYERS}
        supp = {L: round(r_iso0[L] - float(FROZEN[tag][str(L)]), 4)
                for L in LAYERS}
        prof[tag] = dict(r_iso0=r_iso0, supp=supp)
        print(f'{tag} r_iso0: {r_iso0}', flush=True)
        print(f'{tag} supp   : {supp}', flush=True)
    model.close()

    if smoke:
        (OUT / 'smoke_report.json').write_text(
            json.dumps(dict(phase=3927, smoke=True, profiles=prof),
                       ensure_ascii=False, indent=1), encoding='utf-8')
        print('smoke ok (single cell, no verdict)', flush=True)
        return prof

    d_early = float(np.mean([prof['B']['supp'][L] - prof['A']['supp'][L]
                             for L in EARLY]))
    d_late = float(np.mean([prof['B']['supp'][L] - prof['A']['supp'][L]
                            for L in LATE]))
    v = verdict_from(d_early, d_late)
    iso_climb = {tag: round(float(np.mean([prof[tag]['r_iso0'][L]
                                           for L in LATE])) -
                            float(np.mean([prof[tag]['r_iso0'][L]
                                           for L in EARLY])), 4)
                 for tag in prof}
    body = dict(phase=3927, smoke=smoke, verdict=v,
                prereg='research/glm5/docs/P6Q_ISO_FULL_PROFILE_PREREG_v1.md',
                d_early=round(d_early, 4), d_late=round(d_late, 4),
                iso_climb=iso_climb, profiles=prof,
                frozen_full={k: {str(L): FROZEN[k][str(L)] for L in LAYERS}
                             for k in prof})
    (OUT / ('smoke_report.json' if smoke else 'report.json')).write_text(
        json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'd_early={d_early:.4f} d_late={d_late:.4f} '
          f'iso_climb={iso_climb}', flush=True)
    print(f'VERDICT: {v}', flush=True)
    return body


def selftest():
    assert len(LAYERS) == 19 and LAYERS[0] == 2 and LAYERS[-1] == 38
    for k in FROZEN:
        for L in LAYERS:
            assert str(L) in FROZEN[k], (k, L)
    assert verdict_from(0.01, 0.01) == 'UNIFORM'
    assert verdict_from(0.01, 0.04) == 'LATE-DOMINANT'
    assert verdict_from(0.04, 0.01) == 'EARLY-DOMINANT'
    assert verdict_from(0.005, 0.03) == 'LATE-DOMINANT'
    ents, labels = vocab_labels(p6c)
    assert len(ents) == 64 and len(labels) == 64 and max(labels) == 15
    ents_b, labels_b = vocab_labels(p6h)
    assert len(ents_b) == 64 and max(labels_b) == 15
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
