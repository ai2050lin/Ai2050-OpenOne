# -*- coding: utf-8 -*-
"""P6t (3929): cat double-dip valley attribution — context erasure vs
word-internal self-dip. ISO-CAT (cat word alone) vs FULL-GROUP (P6c
material, cat spans, 4 group labels). Prereg P6T_CAT_VALLEY_PREREG_v1.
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

OUT = Path('tests/gpt5/result/p6t_cat_valley')
LAYERS = tuple(range(2, 40, 2))            # same grid as P6f/P6q
VALLEY = (14, 16, 18)
PLATEAU = (8, 10, 12, 22, 24, 26, 28)      # plateau layers excl. valley
BARE_GROUP = 0.25                          # frozen P6o (both vocabs)
BARE_GATE = 0.05
SUPP_GATE = 0.05


def group_of_cat():
    g_of = {}
    for gi, (g, cs) in enumerate(p6c.GROUPS.items()):
        for c in cs:
            g_of[c] = gi
    return g_of


def verdict_from(dip, supp):
    ctx = supp >= SUPP_GATE
    slf = dip >= SUPP_GATE
    if ctx and slf:
        return 'MIXED'
    if ctx:
        return 'VALLEY-CONTEXTUAL'
    if slf:
        return 'VALLEY-SELF'
    return 'VALLEY-FLAT'


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    model = Engine()
    try:
        # ---- ISO-CAT: cat word alone ----
        g_of = group_of_cat()
        cats = sorted(g_of)
        gl = [g_of[c] for c in cats]
        pc = list(cats)
        esp = [list(range(len(model.tok.encode(p, add_special_tokens=False))))
               for p in pc]
        H = p6h.capture_fixed(model, pc, esp, esp, LAYERS)[0]
        r_iso = {L: float(r_between(entity_mean(H[L], esp), gl,
                                    sorted(set(gl)))) for L in LAYERS}
        print('iso:', {L: round(v, 4) for L, v in r_iso.items()}, flush=True)

        # ---- FULL-GROUP: P6c material, cat spans, group labels ----
        rows, ents, l1_names, gmap = p6c.build_rows(smoke)
        if smoke:
            rows = [r for r in rows if r['ptype'] == 'TRUE_L1']
        cls_idx = {nm: k for k, nm in enumerate(l1_names)}
        cat_rows = [i for i, r in enumerate(rows) if r['cat'] in cls_idx]
        spans = p6c.spans_of(model, rows)
        cat_spans = p6c.cat_spans_of(model, rows)
        prompts = [r['prompt'] for r in rows]
        Hs_span, Hs_cat, Hs_ans, LG, widths, width = p6h.capture_fixed(
            model, prompts, spans, cat_spans, LAYERS)
        grp = [g_of[rows[i]['cat']] for i in cat_rows]
        r_full = {}
        for L in LAYERS:
            cm = entity_mean([Hs_cat[L][i] for i in cat_rows],
                             [cat_spans[i] for i in cat_rows])
            r_full[L] = float(r_between(cm, grp, sorted(set(grp))))
        print('full:', {L: round(v, 4) for L, v in r_full.items()},
              flush=True)
    finally:
        model.close()

    iso_dip = (float(np.mean([r_iso[L] for L in PLATEAU])) -
               float(np.mean([r_iso[L] for L in VALLEY])))
    supp_val = (float(np.mean([r_iso[L] for L in VALLEY])) -
                float(np.mean([r_full[L] for L in VALLEY])))
    supp_late = (float(np.mean([r_iso[L] for L in (28, 30, 32)])) -
                 float(np.mean([r_full[L] for L in (28, 30, 32)])))
    early_gain = float(np.mean([r_iso[L] for L in (2, 4)])) - BARE_GROUP
    v = verdict_from(iso_dip, supp_val)
    body = dict(phase=3929, smoke=smoke, verdict=v,
                prereg='research/glm5/docs/P6T_CAT_VALLEY_PREREG_v1.md',
                r_iso={str(L): round(v, 4) for L, v in r_iso.items()},
                r_full={str(L): round(v, 4) for L, v in r_full.items()},
                iso_dip=round(iso_dip, 4), supp_valley=round(supp_val, 4),
                supp_late=round(supp_late, 4),
                iso_early_gain_vs_bare=round(early_gain, 4))
    for k in ('iso_dip', 'supp_valley'):
        pass
    (OUT / ('smoke_report.json' if smoke else 'report.json')).write_text(
        json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'iso_dip={iso_dip:.4f} supp_valley={supp_val:.4f} '
          f'supp_late={supp_late:.4f} early_gain={early_gain:.4f}',
          flush=True)
    print(f'VERDICT: {v}', flush=True)
    return body


def selftest():
    g_of = group_of_cat()
    assert len(g_of) == 16 and sorted(set(g_of.values())) == [0, 1, 2, 3]
    assert verdict_from(0.01, 0.10) == 'VALLEY-CONTEXTUAL'
    assert verdict_from(0.10, 0.01) == 'VALLEY-SELF'
    assert verdict_from(0.10, 0.10) == 'MIXED'
    assert verdict_from(0.01, 0.01) == 'VALLEY-FLAT'
    assert LAYERS[0] == 2 and LAYERS[-1] == 38 and len(LAYERS) == 19
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
