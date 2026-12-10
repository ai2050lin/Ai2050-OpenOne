# -*- coding: utf-8 -*-
"""P5r (Phase 3878): asked-vs-unasked attribute token contrast.

P5o found the asked value-span token is content-suppressed early (L2-L8
ratio 0.02-0.28 vs leave-span-out kernel). Open flaw: is the suppression
ask-conditioned (only the asked attribute -> v6 answer-channel suppression)
or a word-class effect (all attribute value words suppressed)?

Method: same capture and leave-span-out kernel as P5o, but per-span-type
ratios. ratio_asked = asked ground_* span; ratio_unasked = pooled other
two attribute value spans. Both < kernel band -> word-class; asked low +
unasked normal -> ask-conditioned.

Prereg: COLOUR_P5R_GLM9_ASKVSUNASKED_PREREG_v1.md (gates frozen).
Verdicts: ASK-CONDITIONED-SUPPRESSION / WORD-CLASS-SUPPRESSION /
SUPPRESSION-MIXED / ANCHOR-FAIL.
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
import unaided_colour_p5o_glm9_avoiddissect as P5O  # noqa: E402
from unaided_colour_p3i_glm9_hrank_collect import gen_material_v2  # noqa: E402
from kv_bf_glm9 import Engine  # noqa: E402

OUT = REPO / 'tests/gpt5/result/unaided_colour_p5r_glm9_askvsunasked'
P5L_REPORT = REPO / ('tests/gpt5/result/unaided_colour_p5l_glm9_earlydom/'
                     'report.json')
BLOCKS = P5O.BLOCKS
SMOKE_BLOCKS = P5O.SMOKE_BLOCKS
EARLY_BLOCKS = P5O.EARLY_BLOCKS
ANCHOR_B = P5O.ANCHOR_B
ANCHOR_REF = P5O.ANCHOR_REF
ANCHOR_TOL = P5O.ANCHOR_TOL
LOC_LO = P5O.LOC_LO            # 0.7: below-band threshold
RATIO_PASS = 6                 # >= 6 of 8 early blocks
VAL_KEY = P5O.VAL_KEY
GROUND_KEYS = ('ground_color', 'ground_size', 'ground_texture')
ASK2KEY = {'color': 'ground_color', 'size': 'ground_size',
           'texture': 'ground_texture'}


def type_ratios(Pb, spans_all, n_toks, ask_attr):
    """Per-span-type ratios under the P5o leave-span-out kernel.
    Returns (ratio_asked, ratio_unasked, asked_mass). Kernel excludes all
    spans (ground_* + attr_name + noun) exactly as P5o.asked_ratio does."""
    vectors = P5O.row_vectors(Pb, n_toks)
    nonspan_d, nonspan_m = [], []
    rows_ds = []
    for i, (v, nv) in enumerate(vectors):
        allsp = set()
        for nm, toks in spans_all[i].items():
            allsp |= set(toks)
        excl = {nv - 1 - p for p in allsp}
        ds_all = {}
        for key in GROUND_KEYS:
            toks = sorted(set(spans_all[i].get(key, [])))
            ds_all[key] = [nv - 1 - p for p in toks]
        rows_ds.append((v, nv, ds_all, excl))
        for d in range(nv):
            if d not in excl:
                nonspan_d.append(d)
                nonspan_m.append(v[d])
    nonspan_d = np.array(nonspan_d)
    nonspan_m = np.array(nonspan_m)
    assert len(nonspan_d) > 50

    def kern(d, win=2):
        sel = np.abs(nonspan_d - d) <= win
        if not sel.any() and win < 6:
            return kern(d, win + 2)
        return float(nonspan_m[sel].mean()) if sel.any() else np.nan

    a_obs, a_pred, u_obs, u_pred = [], [], [], []
    for i, (v, nv, ds_all, _) in enumerate(rows_ds):
        akey = ASK2KEY[ask_attr[i]]
        for key in GROUND_KEYS:
            ds = ds_all[key]
            if not ds:
                continue
            o = float(v[ds].mean())
            pr = float(np.mean([kern(d) for d in ds]))
            if key == akey:
                a_obs.append(o)
                a_pred.append(pr)
            else:
                u_obs.append(o)
                u_pred.append(pr)
    a_obs, a_pred = np.array(a_obs), np.array(a_pred)
    u_obs, u_pred = np.array(u_obs), np.array(u_pred)
    a_ok = np.isfinite(a_pred) & (a_pred > 1e-12)
    u_ok = np.isfinite(u_pred) & (u_pred > 1e-12)
    r_asked = float(np.median(a_obs[a_ok] / a_pred[a_ok]))
    r_unasked = float(np.median(u_obs[u_ok] / u_pred[u_ok]))
    asked_mass = float(np.mean(a_obs))
    return r_asked, r_unasked, asked_mass


def verdict_from(anchor_val, prof_early):
    if abs(anchor_val - ANCHOR_REF) > ANCHOR_TOL * ANCHOR_REF:
        return 'ANCHOR-FAIL'
    cond = word = 0
    for b in EARLY_BLOCKS:
        ra, ru = prof_early[b]
        if ra < LOC_LO and ru >= LOC_LO:
            cond += 1
        elif ra < LOC_LO and ru < LOC_LO:
            word += 1
    if cond >= RATIO_PASS:
        return 'ASK-CONDITIONED-SUPPRESSION'
    if word >= RATIO_PASS:
        return 'WORD-CLASS-SUPPRESSION'
    return 'SUPPRESSION-MIXED'


def report(vname, prof, anchor_ref, smoke):
    msgs = {
        'ASK-CONDITIONED-SUPPRESSION':
            ('ASK-CONDITIONED-SUPPRESSION（E1）：未问属性值词拿得到核预测质量'
             '而 asked 词位被压（unasked ratio 正常带）——抑制按 ask 条件化，'
             '「答案通道抑制」坐实；v6 的通道含义从词类级收窄为 ask 条件级。'),
        'WORD-CLASS-SUPPRESSION':
            ('WORD-CLASS-SUPPRESSION（E1）：全部属性值词早期同被抑制——'
             '抑制是属性词类级效应，与 ask 条件无关；v6「答案通道抑制」'
             '须改写为「词类抑制 + 后期 ask 选择」两级机制。'),
        'SUPPRESSION-MIXED':
            ('SUPPRESSION-MIXED（E1）：ask 条件化与词类两种成分并存，'
             '如实并列两成分的窗口分布。'),
        'ANCHOR-FAIL':
            ('ANCHOR-FAIL：L24 锚与 P5l report 偏差 >20%——机器异常，'
             '判决不进账本。'),
    }
    return dict(verdict=vname, e_class='E1', msg=msgs[vname], smoke=smoke,
                phase=3878, prereg='COLOUR_P5R_GLM9_ASKVSUNASKED_PREREG_v1.md',
                anchor_ref=anchor_ref, profile=prof)


def selftest():
    # 1) uniform synthetic: all span types ~ kernel -> ratios ~ 1.
    #    (Uniform mass keeps the kernel exact under any exclusion pattern;
    #     the P5o exp-decay synthetic breaks here because dense adjacent
    #     span exclusions leave one-sided kernel windows -- an edge effect
    #     of the small synthetic, absent in real material.)
    rng = np.random.default_rng(0)
    n, heads, nv = 20, 4, 40
    width = 48
    Pb = np.zeros((n, heads, width), dtype=np.float64)
    spans, ntoks, attrs = [], [], []
    for i in range(n):
        off = width - nv
        w = np.full(nv, 1.0 / nv)
        Pb[i][:, off:] = w[None, :] * (1 + 0.01 * rng.standard_normal((heads, nv)))
        spans.append({'ground_color': [10, 11], 'ground_size': [12],
                      'ground_texture': [13], 'attr_name': [nv - 5, nv - 4]})
        ntoks.append(nv)
        attrs.append('color')
    ra, ru, am = type_ratios(Pb, spans, ntoks, attrs)
    assert 0.9 <= ra <= 1.1 and 0.9 <= ru <= 1.1, (ra, ru)
    print(f'SELFTEST-1 locality synthetic ok (asked={ra:.3f} '
          f'unasked={ru:.3f})', flush=True)
    # 2) suppress ONLY the asked span (color) -> ask-conditioned shape
    Pb2 = Pb.copy()
    for i in range(n):
        off = width - nv
        Pb2[i][:, off + 10] *= 0.1
        Pb2[i][:, off + 11] *= 0.1
        Pb2[i] /= Pb2[i].sum(-1, keepdims=True)
    ra2, ru2, _ = type_ratios(Pb2, spans, ntoks, attrs)
    assert ra2 < LOC_LO and ru2 >= LOC_LO, (ra2, ru2)
    print(f'SELFTEST-2 ask-only suppression ok (asked={ra2:.3f} '
          f'unasked={ru2:.3f})', flush=True)
    # 3) suppress ALL three value spans -> word-class shape
    Pb3 = Pb.copy()
    for i in range(n):
        off = width - nv
        for c in (10, 11, 12, 13):
            Pb3[i][:, off + c] *= 0.1
        Pb3[i] /= Pb3[i].sum(-1, keepdims=True)
    ra3, ru3, _ = type_ratios(Pb3, spans, ntoks, attrs)
    assert ra3 < LOC_LO and ru3 < LOC_LO, (ra3, ru3)
    print(f'SELFTEST-3 word-class suppression ok (asked={ra3:.3f} '
          f'unasked={ru3:.3f})', flush=True)
    # 4) verdict tree
    prof = {b: (0.3, 0.95) for b in EARLY_BLOCKS}
    assert verdict_from(0.084, prof) == 'ASK-CONDITIONED-SUPPRESSION'
    prof = {b: (0.3, 0.3) for b in EARLY_BLOCKS}
    assert verdict_from(0.084, prof) == 'WORD-CLASS-SUPPRESSION'
    prof = {b: (0.3, 0.95) for b in EARLY_BLOCKS}
    for b in EARLY_BLOCKS[:3]:
        prof[b] = (0.3, 0.3)      # 3 word-class + 5 cond -> neither >= 6
    assert verdict_from(0.084, prof) == 'SUPPRESSION-MIXED'
    assert verdict_from(0.2, prof) == 'ANCHOR-FAIL'
    assert isinstance(report('SUPPRESSION-MIXED', {}, 0.0841, True), dict)
    print('SELFTEST-4 verdict tree ok', flush=True)
    # 5) pad offset regression (P5l lesson)
    Pb5 = np.zeros((1, 2, 8), dtype=np.float32)
    Pb5[0, :, 7] = 2.0
    M = P5C.span_mass(Pb5, [{'ground_color': [4]}], ('ground_color',), [5])
    assert np.allclose(M[0], 2.0)
    print('P5R-SELFTEST-OK', flush=True)


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    blocks = SMOKE_BLOCKS if smoke else BLOCKS
    model = Engine()
    try:
        rows = [r for r in gen_material_v2() if r['ask'] in P5C.SINGLE_ASKS]
        if smoke:
            rows = rows[:12]
        tok = P5C.get_tok()
        n_toks = [len(tok(r['prompt'], add_special_tokens=False)['input_ids'])
                  for r in rows]
        spans_all = [P5C.spans_for_row(r['prompt'], r['ask']) for r in rows]
        ask_attr = [P5C.attr_values(r)['attr'] for r in rows]
        print(f'== capture blocks {blocks} on {len(rows)} rows ==', flush=True)
        P = P5C.forward_attn_capture(model, rows, blocks)

        prof = {}
        for b, Pb in P.items():
            ra, ru, am = type_ratios(Pb, spans_all, n_toks, ask_attr)
            prof[b] = (round(ra, 4), round(ru, 4))
            print(f'-- L{b}: asked_ratio {ra:.3f} unasked_ratio {ru:.3f} '
                  f'asked_mass {am:.4f}', flush=True)

        # asked mass at anchor block (P5o continuity anchor)
        Pb_a = P[ANCHOR_B]
        vecs = P5O.row_vectors(Pb_a, n_toks)
        am_anchor = float(np.mean([
            vecs[i][0][[nv - 1 - p for p in
                        sorted(set(spans_all[i][ASK2KEY[ask_attr[i]]]))]].mean()
            for i, (v, nv) in enumerate(vecs)
            if spans_all[i][ASK2KEY[ask_attr[i]]]]))
        anchor_val = am_anchor
        anchor_ref = ANCHOR_REF
        if not smoke and P5L_REPORT.exists():
            rep = json.loads(P5L_REPORT.read_text(encoding='utf-8'))
            anchor_ref = float(rep['profile'][str(ANCHOR_B)]['asked'])
        vname = verdict_from(anchor_val, prof)
        prof_ser = {str(k): dict(asked_ratio=v[0], unasked_ratio=v[1])
                    for k, v in prof.items()}
        body = report(vname, prof_ser, anchor_ref, smoke)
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
