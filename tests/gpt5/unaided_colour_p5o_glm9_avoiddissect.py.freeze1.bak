# -*- coding: utf-8 -*-
"""P5o (Phase 3876): early avoidance dissection -- population distance kernel
vs content suppression, attention entropy profile L2-L16.

Resolves P5l flaws 1-2: is the early "asked span below random background" a
position/locality prior (mass concentrated near the query, asked span sits
mid-prompt) or content-based suppression of the attribute word token?

Method (no extra forwards): population distance kernel k(delta) = mean
attention mass at token-distance delta from the last query position, pooled
over rows and heads. Per row, predict asked-span mass from k at the asked
tokens' distances; ratio = observed / predicted. ratio ~ 1 -> position band
explains it; ratio << 1 -> content suppression.

Prereg: COLOUR_P5O_GLM9_AVOIDDISSECT_PREREG_v1.md (gates frozen).
Verdicts: POSITION-LOCALITY / CONTENT-AVOIDANCE / EARLY-ATTRACTION /
EARLY-AVOID-MIXED / ANCHOR-FAIL.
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

OUT = REPO / 'tests/gpt5/result/unaided_colour_p5o_glm9_avoiddissect'
P5L_REPORT = REPO / ('tests/gpt5/result/unaided_colour_p5l_glm9_earlydom/'
                     'report.json')
BLOCKS = (2, 4, 6, 8, 10, 12, 14, 16, 20, 24)
SMOKE_BLOCKS = (6, 16, 24)
EARLY_BLOCKS = (2, 4, 6, 8, 10, 12, 14, 16)
ANCHOR_B = 24
ANCHOR_REF = 0.0841          # P5l report asked mass at L24
ANCHOR_TOL = 0.20
LOC_LO, LOC_HI = 0.7, 1.5    # position-locality ratio band
RATIO_PASS = 6               # >= 6 of 8 early blocks
LOCAL_D = 8                  # locality index: mass within delta <= 8
VAL_KEY = {'color': 'ground_color', 'size': 'ground_size',
           'texture': 'ground_texture'}


def row_vectors(Pb, n_toks):
    """Per-row attention vector as a function of distance from the query.
    Returns list of (v_i, n_valid_i): v_i[d] = mean over heads of mass at
    distance d (d = width-1 - col over valid columns)."""
    out = []
    n, heads, width = Pb.shape
    for i in range(n):
        nv = int(n_toks[i])
        off = width - nv
        P = Pb[i][:, off:]                   # (heads, nv)
        v = P.mean(axis=0)[::-1]             # v[0] = query token itself
        out.append((v, nv))
    return out


def asked_ratio(Pb, spans_all, n_toks, ask_attr):
    """Leave-span-out distance kernel: k(d) = mean mass over non-span tokens
    (pooled rows x heads, moving window +/-2, fallback +/-4). ratio =
    median_i obs_i / pred_i where obs_i = asked-token mass (head mean),
    pred_i = kernel at asked distances. Also qspan ratio and raw asked mass."""
    vectors = row_vectors(Pb, n_toks)
    nonspan_d, nonspan_m = [], []
    rows_ds = []
    for i, (v, nv) in enumerate(vectors):
        allsp = set()
        for nm, toks in spans_all[i].items():
            allsp |= set(toks)
        excl = {nv - 1 - p for p in allsp}
        ds = [nv - 1 - p for p in sorted(set(spans_all[i][VAL_KEY[ask_attr[i]]]))]
        rows_ds.append((v, nv, ds, excl))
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

    obs, pred = [], []
    for v, nv, ds, _ in rows_ds:
        o = float(v[ds].mean()) if ds else np.nan
        pr = float(np.mean([kern(d) for d in ds])) if ds else np.nan
        obs.append(o)
        pred.append(pr)
    obs, pred = np.array(obs), np.array(pred)
    ok = np.isfinite(obs) & np.isfinite(pred) & (pred > 1e-12)
    ratio = float(np.median(obs[ok] / pred[ok]))
    asked_mass = float(np.nanmean(obs))
    # qspan (attr_name, near-end) vs leave-span-out kernel
    q_obs, q_pred = [], []
    for i, (v, nv, _, _) in enumerate(rows_ds):
        qt = sorted(set(spans_all[i].get('attr_name', [])))
        if qt:
            qd = [nv - 1 - p for p in qt]
            q_obs.append(float(v[qd].mean()))
            q_pred.append(float(np.mean([kern(d) for d in qd])))
    qo, qp = np.array(q_obs), np.array(q_pred)
    q_ok = np.isfinite(qo) & np.isfinite(qp) & (qp > 1e-12)
    q_ratio = float(np.median(qo[q_ok] / qp[q_ok])) if q_ok.any() else None
    q_mass = float(np.mean(qo)) if len(qo) else None
    return ratio, asked_mass, q_ratio, q_mass


def entropy_profile(Pb, n_toks):
    """Normalized entropy (per row/head over valid cols) + local mass share."""
    hs, loc = [], []
    n, heads, width = Pb.shape
    for i in range(n):
        nv = int(n_toks[i])
        P = Pb[i][:, width - nv:].astype(np.float64)
        P = np.clip(P, 1e-12, None)
        ent = -(P * np.log(P)).sum(-1) / np.log(nv)
        hs.append(ent.mean())
        Pm = P.mean(axis=0)[::-1]            # distance 0..nv-1
        loc.append(float(Pm[:LOCAL_D + 1].sum() / (Pm.sum() + 1e-12)))
    return round(float(np.mean(hs)), 4), round(float(np.mean(loc)), 4)


def verdict_from(anchor_val, ratios):
    if abs(anchor_val - ANCHOR_REF) > ANCHOR_TOL * ANCHOR_REF:
        return 'ANCHOR-FAIL'
    loc = sum(LOC_LO <= r <= LOC_HI for b, r in ratios.items()
              if b in EARLY_BLOCKS)
    avoid = sum(r < LOC_LO for b, r in ratios.items() if b in EARLY_BLOCKS)
    attr = sum(r > LOC_HI for b, r in ratios.items() if b in EARLY_BLOCKS)
    if loc >= RATIO_PASS:
        return 'POSITION-LOCALITY'
    if avoid >= RATIO_PASS:
        return 'CONTENT-AVOIDANCE'
    if attr >= RATIO_PASS:
        return 'EARLY-ATTRACTION'
    return 'EARLY-AVOID-MIXED'


def report(vname, prof, anchor_ref, smoke):
    msgs = {
        'POSITION-LOCALITY':
            ('POSITION-LOCALITY（E1）：早期 asked 词位质量 ≈ 群体距离核预测'
             '（ratio≈1）——早期回避=位置/局部性先验主导，词位「在场地但不被'
             '注视」的机制坐实为局部性核；v6 门控读出图像的时间结构成立。'),
        'CONTENT-AVOIDANCE':
            ('CONTENT-AVOIDANCE（E1）：同位置带典型质量存在而 asked 词位被'
             '内容性抑制（ratio<0.7）——回避不是纯位置先验，内容选择机制'
             '早期已介入，v6 须改写。'),
        'EARLY-ATTRACTION':
            ('EARLY-ATTRACTION（E1）：asked 词位高于群体核预测（ratio>1.5）'
             '——异常：早期已有词位吸引，与 P5l「低于背景」矛盾，先查复现。'),
        'EARLY-AVOID-MIXED':
            ('EARLY-AVOID-MIXED（E1）：位置与内容两种成分并存，如实并列。'),
        'ANCHOR-FAIL':
            ('ANCHOR-FAIL：L24 锚与 P5l report 偏差 >20%——机器异常，'
             '判决不进账本。'),
    }
    return dict(verdict=vname, e_class='E1', msg=msgs[vname], smoke=smoke,
                phase=3876, prereg='COLOUR_P5O_GLM9_AVOIDDISSECT_PREREG_v1.md',
                anchor_ref=anchor_ref, profile=prof)


def selftest():
    # 1) synthetic locality kernel: attention ~ exp decay by distance,
    #    uniform over tokens -> asked ratio ~ 1
    rng = np.random.default_rng(0)
    n, heads, nv = 20, 4, 40
    width = 48
    Pb = np.zeros((n, heads, width), dtype=np.float64)
    spans, ntoks, attrs = [], [], []
    for i in range(n):
        off = width - nv
        ds = np.arange(nv)
        w = np.exp(-(nv - 1 - ds) / 6.0)   # decay with distance from query
        w /= w.sum()
        Pb[i][:, off:] = w[None, :] * (1 + 0.01 * rng.standard_normal((heads, nv)))
        spans.append({'ground_color': [10, 11], 'attr_name': [nv - 5, nv - 4]})
        ntoks.append(nv)
        attrs.append('color')
    r, am, qr, qm = asked_ratio(Pb, spans, ntoks, attrs)
    assert 0.9 <= r <= 1.1, r
    assert qr is not None and 0.9 <= qr <= 1.1, qr
    h, loc = entropy_profile(Pb, ntoks)
    assert 0.7 < loc < 0.9, loc            # exp decay -> local mass dominates
    print(f'SELFTEST-1 locality synthetic ok (ratio={r:.3f} loc={loc:.3f})',
          flush=True)
    # 2) content suppression: asked tokens get 0.1x of their band
    Pb2 = Pb.copy()
    for i in range(n):
        off = width - nv
        Pb2[i][:, off + 10] *= 0.1
        Pb2[i][:, off + 11] *= 0.1
        Pb2[i] /= Pb2[i].sum(-1, keepdims=True)
    r2, _, _, _ = asked_ratio(Pb2, spans, ntoks, attrs)
    assert r2 < LOC_LO, r2
    print(f'SELFTEST-2 suppression synthetic ok (ratio={r2:.3f})', flush=True)
    # 3) verdict tree
    ratios = {b: 0.9 for b in EARLY_BLOCKS}
    assert verdict_from(0.084, ratios) == 'POSITION-LOCALITY'
    ratios2 = {b: 0.3 for b in EARLY_BLOCKS}
    assert verdict_from(0.084, ratios2) == 'CONTENT-AVOIDANCE'
    ratios3 = {b: 2.0 for b in EARLY_BLOCKS}
    assert verdict_from(0.084, ratios3) == 'EARLY-ATTRACTION'
    mixed = {b: (0.9 if i % 2 else 0.3) for i, b in enumerate(EARLY_BLOCKS)}
    assert verdict_from(0.084, mixed) == 'EARLY-AVOID-MIXED'
    assert verdict_from(0.2, ratios) == 'ANCHOR-FAIL'
    assert isinstance(report('POSITION-LOCALITY', {}, 0.0841, True), dict)
    print('SELFTEST-3 verdict tree ok', flush=True)
    # 4) spans machinery regression (P5l lesson: pad offset)
    Pb4 = np.zeros((1, 2, 8), dtype=np.float32)
    Pb4[0, :, 7] = 2.0
    M = P5C.span_mass(Pb4, [{'ground_color': [4]}], ('ground_color',), [5])
    assert np.allclose(M[0], 2.0)
    print('SELFTEST-4 pad offset ok', flush=True)
    print('P5O-SELFTEST-OK', flush=True)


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
            r, am, qr, qm = asked_ratio(Pb, spans_all, n_toks, ask_attr)
            h, loc = entropy_profile(Pb, n_toks)
            # unconstrained rand span (P5l continuity anchor)
            rng = np.random.default_rng(38761 + b)
            rand_spans = P5C.rand_span_machine(rows, spans_all, n_toks, rng)
            r_mass = np.zeros(len(rows))
            for i in range(len(rows)):
                cols = [j + (Pb.shape[2] - n_toks[i]) for j in rand_spans[i]]
                cols = [c for c in cols if c < Pb.shape[2]]
                if cols:
                    r_mass[i] = Pb[i][:, cols].sum(-1).mean()
            prof[b] = dict(ratio=r, asked=round(am, 6),
                           q_ratio=None if qr is None else round(qr, 4),
                           q_mass=None if qm is None else round(qm, 6),
                           rand=round(float(r_mass.mean()), 6),
                           entropy=h, local_share=loc,
                           kernel_rows=int(min(n_toks)))
            print(f'-- L{b}: ratio {r:.3f} asked {am:.4f} q_ratio '
                  f'{qr if qr is None else round(qr, 3)} rand '
                  f'{r_mass.mean():.4f} H {h:.3f} loc {loc:.3f}', flush=True)

        anchor_val = prof[ANCHOR_B]['asked']
        anchor_ref = ANCHOR_REF
        if not smoke and P5L_REPORT.exists():
            rep = json.loads(P5L_REPORT.read_text(encoding='utf-8'))
            anchor_ref = float(rep['profile'][str(ANCHOR_B)]['asked'])
        ratios = {b: prof[b]['ratio'] for b in prof}
        vname = verdict_from(anchor_val, ratios)
        body = report(vname, {str(k): v for k, v in prof.items()},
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
