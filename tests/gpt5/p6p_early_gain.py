"""P6p (3924): early-window computation-gain localization.

bare -> L2 entity class-geometry gain: A(P6c vocab) +0.058 vs
B(P6h vocab) +0.009 (P6o).  Where does the gain come from?
  ISO0: forward with prompt = entity word alone (in-word computation)
  ISOQ: forward with prompt = entity + question frame (no fewshot)
  FULL: frozen r_scan[L2] (complete prompt, P6c/P6h frozen reports)
  BARE: embed lookup (P6o frozen report)

verdict: SELF-DRIVEN | FRAME-DRIVEN | FEWSHOT-DRIVEN | MIXED
(+ VOCAB-GAIN-AT tag for the A-vs-B difference carrier)
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

from kv_bf_glm9 import Engine  # noqa: E402
import p6c_isa_expanded as p6c  # noqa: E402
import p6h_seed_replication as p6h  # noqa: E402
from p6a_isa_first import entity_mean, r_between  # noqa: E402

OUT = Path('tests/gpt5/result/p6p_early_gain')
OUT.mkdir(parents=True, exist_ok=True)

LAYERS = (0, 2, 4, 6)
GAIN_GATE = 0.04
RATIO = 2.0
FROZEN = {  # cell -> (r_bare, r_full_L2)
    'A': (0.3200, 0.3783),
    'B': (0.3680, 0.3770),
}
CELLS = {'A': p6c, 'B': p6h}


def rows_isoq(groups):
    """1088 rows matching the frozen probe structure:
    TRUE_L1 / TRUE_L2 / FALSE_SIB x3 / FALSE_CROSS x12 per entity."""
    l1_names, group_of = [], {}
    rows = []
    for gi, (g, cs) in enumerate(groups.items()):
        for c in cs:
            l1_names.append(c)
            group_of[c] = gi
    for g, cs in groups.items():
        gname = g
        for c, es in cs.items():
            for e in es:
                probes = [(c, True), (gname, True)]
                probes += [(c2, False) for c2 in cs if c2 != c]
                probes += [(c3, False) for c3 in l1_names
                           if group_of[c3] != group_of[c]]
                for cat, _ in probes:
                    rows.append(dict(entity=e, cat=cat,
                                     prompt=f'{e}是一种{cat}吗？答：'))
    return rows


def r_of(states, esp, labels):
    em = entity_mean(states, esp)
    return float(r_between(em, list(labels), sorted(set(labels))))


def main(smoke=False):
    model = Engine()
    res = {}
    for tag, mod in CELLS.items():
        # ---- ISO0: entity word alone ----
        ents, labels = [], []
        for g, cs in mod.GROUPS.items():
            for c, es in cs.items():
                for e in es:
                    ents.append(e)
                    labels.append(len(labels))
        labels = []
        l1n = []
        for g, cs in mod.GROUPS.items():
            for c, es in cs.items():
                li = len(l1n)
                l1n.append(c)
                for e in es:
                    labels.append(li)
        p_iso0 = [e for e in ents]
        esp0 = [list(range(len(model.tok.encode(p,
                add_special_tokens=False)))) for p in p_iso0]
        H0 = p6h.capture_fixed(model, p_iso0, esp0, esp0, LAYERS)[0]
        r_iso0 = {L: r_of(H0[L], esp0, labels) for L in LAYERS}
        print(f'{tag} ISO0: ' +
              str({L: round(r_iso0[L], 4) for L in LAYERS}), flush=True)

        # ---- ISOQ: entity + question frame (no fewshot) ----
        rows_q = rows_isoq(mod.GROUPS) if not smoke else \
            rows_isoq(mod.GROUPS)[:32]
        qlabels = [labels[ents.index(r['entity'])] for r in rows_q]
        p_isoq = [r['prompt'] for r in rows_q]
        espq = []
        for p in p_isoq:
            n1 = len(model.tok.encode(p, add_special_tokens=False))
            ne = len(model.tok.encode(
                p.split('是一种')[0], add_special_tokens=False))
            espq.append(list(range(ne)))
        cspq = []
        for p in p_isoq:
            a = p.index('是一种') + 3
            b = p.index('吗')
            enc = model.tok(p, add_special_tokens=False,
                            return_offsets_mapping=True)
            offs = enc['offset_mapping']
            cspq.append([i for i, (x, y) in enumerate(offs)
                         if x < b and y > a])
        HQ = p6h.capture_fixed(model, p_isoq, espq, cspq, LAYERS)[0]
        r_isoq = {L: r_of(HQ[L], espq, qlabels) for L in LAYERS}
        print(f'{tag} ISOQ: ' +
              str({L: round(r_isoq[L], 4) for L in LAYERS}), flush=True)
        res[tag] = dict(r_iso0={str(L): round(r_iso0[L], 4)
                                for L in LAYERS},
                        r_isoq={str(L): round(r_isoq[L], 4)
                                for L in LAYERS})
    model.close()

    out = {}
    for tag in ('A', 'B'):
        rb, rf = FROZEN[tag]
        r0 = res[tag]['r_iso0']['2']
        rq = res[tag]['r_isoq']['2']
        g_self = r0 - rb
        g_frame = rq - r0
        g_fewshot = rf - rq
        tri = dict(self=round(g_self, 4), frame=round(g_frame, 4),
                   fewshot=round(g_fewshot, 4))
        m = max(tri.values())
        if m < GAIN_GATE:
            v = 'GAIN-NULL'
        elif tri['self'] >= GAIN_GATE and \
                tri['self'] > RATIO * max(tri['frame'], tri['fewshot']):
            v = 'SELF-DRIVEN'
        elif tri['frame'] >= GAIN_GATE and \
                tri['frame'] > RATIO * max(tri['self'], tri['fewshot']):
            v = 'FRAME-DRIVEN'
        elif tri['fewshot'] >= GAIN_GATE and \
                tri['fewshot'] > RATIO * max(tri['self'], tri['frame']):
            v = 'FEWSHOT-DRIVEN'
        else:
            v = 'MIXED'
        out[tag] = dict(gain=tri, verdict=v,
                        r=dict(bare=rb, iso0=round(r0, 4),
                               isoq=round(rq, 4), full=rf))
        print(f'{tag}: {tri} -> {v}', flush=True)
    # vocab-difference carrier: largest component of A vs same of B
    dA = out['A']['gain']
    dB = out['B']['gain']
    best = max(dA, key=dA.get)
    carrier = (f'VOCAB-GAIN-AT:{best}'
               if dA[best] - dB[best] >= 0.03 else 'GAIN-DIFF-NULL')
    body = dict(phase=3924, smoke=smoke,
                prereg='research/glm5/docs/P6P_EARLY_GAIN_PREREG_v1.md',
                profiles=res, cells=out, carrier=carrier,
                verdict=out['A']['verdict'])
    (OUT / f'{"smoke_" if smoke else ""}report.json').write_text(
        json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'carrier: {carrier}', flush=True)
    print(f'VERDICT: {out["A"]["verdict"]}', flush=True)
    return body


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        for mod in (p6c, p6h):
            rows = rows_isoq(mod.GROUPS)
            assert len(rows) == 1088, len(rows)
            assert all(r['prompt'].startswith(r['entity']) for r in rows)
            assert all('是一种' in r['prompt'] and
                       r['prompt'].endswith('吗？答：') for r in rows)
        # verdict logic
        def v(gs, gf, gw):
            tri = dict(self=gs, frame=gf, fewshot=gw)
            m = max(tri.values())
            if m < GAIN_GATE:
                return 'GAIN-NULL'
            if gs >= GAIN_GATE and gs > RATIO * max(gf, gw):
                return 'SELF-DRIVEN'
            if gf >= GAIN_GATE and gf > RATIO * max(gs, gw):
                return 'FRAME-DRIVEN'
            if gw >= GAIN_GATE and gw > RATIO * max(gs, gf):
                return 'FEWSHOT-DRIVEN'
            return 'MIXED'
        assert v(0.05, 0.01, 0.00) == 'SELF-DRIVEN'
        assert v(0.01, 0.05, 0.00) == 'FRAME-DRIVEN'
        assert v(0.01, 0.01, 0.05) == 'FEWSHOT-DRIVEN'
        assert v(0.05, 0.03, 0.01) == 'MIXED'
        assert v(0.01, 0.01, 0.005) == 'GAIN-NULL'
        print('selftest ok', flush=True)
    elif mode == 'smoke':
        main(smoke=True)
    elif mode == 'main':
        main(smoke=False)
