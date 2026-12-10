# -*- coding: utf-8 -*-
"""P5l (Phase 3873): early dom profile L2-L20 -- asked-span attention mass.

Resolves P5i flaw 2: was the early span V-replacement ineffective because the
early blocks do not read the span ("unread"), or do they read it but not for
colour content ("read-not-colour")?

Prereg: COLOUR_P5L_GLM9_EARLYDOM_PREREG_v1.md (gates frozen).
Verdicts: EARLY-DOM-ABSENT / EARLY-DOM-PRESENT / EARLY-DOM-MIXED /
CAPTURE-ANCHOR-FAIL.
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

import unaided_colour_p5c_glm9_attn_face as P5C  # noqa: E402
from unaided_colour_p3i_glm9_hrank_collect import gen_material_v2  # noqa: E402
from kv_bf_glm9 import Engine  # noqa: E402

OUT = REPO / 'tests/gpt5/result/unaided_colour_p5l_glm9_earlydom'
P5C_REPORT = REPO / 'tests/gpt5/result/unaided_colour_p5c_glm9_attn_face/report.json'
BLOCKS = (2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 32, 38)
SMOKE_BLOCKS = (6, 16, 24)
ANCHOR_B = 24
ANCHOR_TOL = 0.20          # +/-20% vs P5c Pass A dom (0.0838)
EARLY_BLOCKS = (2, 4, 6, 8, 10, 12, 14, 16)
SEL_RATIO = 2.0            # asked >= 2x rand -> selective
LEVEL_RATIO = 0.5          # asked >= 0.5 x anchor -> comparable level
VAL_KEY = {'color': 'ground_color', 'size': 'ground_size',
           'texture': 'ground_texture'}


def verdict_from(asked, rand, anchor_val, anchor_ref):
    if abs(anchor_val - anchor_ref) > ANCHOR_TOL * anchor_ref:
        return 'CAPTURE-ANCHOR-FAIL'
    early_a = [asked[b] for b in EARLY_BLOCKS]
    early_r = [rand[b] for b in EARLY_BLOCKS]
    sel = any(a >= SEL_RATIO * r for a, r in zip(early_a, early_r))
    lvl = any(a >= LEVEL_RATIO * anchor_val for a in early_a)
    if sel and lvl:
        return 'EARLY-DOM-PRESENT'
    if (not sel) and (not lvl):
        return 'EARLY-DOM-ABSENT'
    return 'EARLY-DOM-MIXED'


def verdict_report(vname, prof, anchor_ref, smoke):
    msgs = {
        'EARLY-DOM-ABSENT':
            ('EARLY-DOM-ABSENT（E1）：L2-L16 asked-span 注意量≈背景且远低于 L24 '
             '——「没被读」分支：读出晚于任何写入窗口，写入段否定坐实。'),
        'EARLY-DOM-PRESENT':
            ('EARLY-DOM-PRESENT（E1）：早期已在读 asked span（量级与选择性俱备）'
             '而 V 内容替换无效——「读了非颜色」分支：结构门控解释权重上升。'),
        'EARLY-DOM-MIXED':
            ('EARLY-DOM-MIXED（E1）：早期有读出但量级/选择性不全——两分支证据'
             '并存，如实并列。'),
        'CAPTURE-ANCHOR-FAIL':
            ('CAPTURE-ANCHOR-FAIL：L24 锚与 P5c report 偏差 >20%——机器异常，'
             '判决不进账本。'),
    }
    return dict(verdict=vname, e_class='E1', msg=msgs[vname], smoke=smoke,
                phase=3873, prereg='COLOUR_P5L_GLM9_EARLYDOM_PREREG_v1.md',
                anchor_ref=anchor_ref, profile=prof)


def selftest():
    # 1) verdict tree
    asked = {b: 0.01 for b in EARLY_BLOCKS}
    asked[24], asked[32], asked[38] = 0.08, 0.04, 0.002
    rand = {b: 0.008 for b in EARLY_BLOCKS}
    rand[24], rand[32], rand[38] = 0.006, 0.005, 0.002
    assert verdict_from(asked, rand, 0.08, 0.084) == 'EARLY-DOM-ABSENT'
    asked2 = dict(asked); asked2[8] = 0.05; rand2 = dict(rand); rand2[8] = 0.01
    assert verdict_from(asked2, rand2, 0.08, 0.084) == 'EARLY-DOM-PRESENT'
    asked3 = dict(asked); asked3[8] = 0.05; rand3 = dict(rand); rand3[8] = 0.04
    assert verdict_from(asked3, rand3, 0.08, 0.084) == 'EARLY-DOM-MIXED'
    assert verdict_from(asked, rand, 0.20, 0.084) == 'CAPTURE-ANCHOR-FAIL'
    assert isinstance(verdict_report('EARLY-DOM-ABSENT', {}, 0.084, True), dict)
    print('SELFTEST-1 verdict tree ok', flush=True)
    # 2) material + spans machinery
    rows = [r for r in gen_material_v2()[:12] if r['ask'] in P5C.SINGLE_ASKS][:6]
    sp = [P5C.spans_for_row(r['prompt'], r['ask']) for r in rows]
    tok = P5C.get_tok()
    n_toks = [len(tok(r['prompt'], add_special_tokens=False)['input_ids'])
              for r in rows]
    rng = np.random.default_rng(1)
    rs = P5C.rand_span_machine(rows, sp, n_toks, rng)
    assert all(len(x) > 0 for x in rs)
    # synthetic pad-offset mass check (regression for the P5c lesson)
    Pb = np.zeros((1, 2, 8), dtype=np.float32)
    Pb[0, :, 7] = 2.0
    M = P5C.span_mass(Pb, [{'ground_color': [4]}], ('ground_color',), [5])
    assert np.allclose(M[0], 2.0)
    print('SELFTEST-2 spans + pad-offset ok', flush=True)
    print('P5L-SELFTEST-OK', flush=True)


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    blocks = SMOKE_BLOCKS if smoke else BLOCKS
    n_rows = 12 if smoke else None
    model = Engine()
    try:
        rows = [r for r in gen_material_v2() if r['ask'] in P5C.SINGLE_ASKS]
        if smoke:
            rows = rows[:12]
        tok = P5C.get_tok()
        n_toks = [len(tok(r['prompt'], add_special_tokens=False)['input_ids'])
                  for r in rows]
        spans_all = [P5C.spans_for_row(r['prompt'], r['ask']) for r in rows]
        rng = np.random.default_rng(38731)
        rand_spans = P5C.rand_span_machine(rows, spans_all, n_toks, rng)
        print(f'== capture blocks {blocks} on {len(rows)} rows ==', flush=True)
        P = P5C.forward_attn_capture(model, rows, blocks)

        # per-block profile
        ask_attr = [P5C.attr_values(r)['attr'] for r in rows]
        prof = {}
        for b, Pb in P.items():
            Mk = {k: P5C.span_mass(Pb, spans_all, (name,), n_toks)
                  for k, name in VAL_KEY.items()}
            asked = np.array([Mk[ask_attr[i]][i].mean()
                              for i in range(len(rows))])
            # random span mass per row (contiguous rand spans, same length rule)
            r_mass = np.zeros(len(rows))
            for i in range(len(rows)):
                cols = [j + (Pb.shape[2] - n_toks[i]) for j in rand_spans[i]]
                cols = [c for c in cols if c < Pb.shape[2]]
                if cols:
                    r_mass[i] = Pb[i][:, cols].sum(-1).mean()
            prof[b] = dict(asked=round(float(asked.mean()), 6),
                           rand=round(float(r_mass.mean()), 6),
                           contrast=round(float(np.median(asked - r_mass)), 6),
                           asked_maxhead=round(
                               float(np.max([Mk[ask_attr[i]][i].mean()
                                             for i in range(len(rows))])), 6))
            print(f'-- L{b}: asked {prof[b]["asked"]:.4f} '
                  f'rand {prof[b]["rand"]:.4f} '
                  f'contrast {prof[b]["contrast"]:+.4f}', flush=True)

        anchor_ref = 0.0838
        if not smoke and P5C_REPORT.exists():
            rep = json.loads(P5C_REPORT.read_text(encoding='utf-8'))
            anchor_ref = float(rep['pass_a'][str(ANCHOR_B)]['dom'])
        anchor_val = prof[ANCHOR_B]['asked']
        vname = verdict_from({b: prof[b]['asked'] for b in prof},
                             {b: prof[b]['rand'] for b in prof},
                             anchor_val, anchor_ref)
        body = verdict_report(vname, {str(k): v for k, v in prof.items()},
                              anchor_ref, smoke)
        body['anchor_val'] = anchor_val
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname} (anchor L{ANCHOR_B}: {anchor_val:.4f} vs '
              f'ref {anchor_ref:.4f})', flush=True)
        return body
    finally:
        model.close()
        gc.collect()


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'main'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    else:
        main()
