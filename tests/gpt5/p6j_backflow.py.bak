# -*- coding: utf-8 -*-
"""P6j (Phase 3916): cat-slot L24-32 backflow causal test.

P6f (3910) found the cat-slot class-geometry bimodal profile (L24-32
rise r~0.90); P6b (3903) fixed that the answer position stops reading
the cat slot before L32. Is the L24-32 backflow functional (part of
answer computation) or epiphenomenal (mirror of entity-side retrieval
reconstruction)? Single-site intervention at the L24 block input on the
frozen P6c material.

Arms: NAT / REFRESH_L24 (cat span -> its own L4 state) /
REFRESH_NORM (direction kept, per-token norm rescaled to L4) /
INJ_WRONG_L24 (+= Dwrong_L4 * s_star=2.0, FALSE_SIB rows) /
PLACEBO_L24 (entity span -> its own L4 state).

Prereg: research/glm5/docs/P6J_BACKFLOW_PREREG_v1.md
Verdicts: FLOOR-WEAK / MACHINERY-FAIL / BACKFLOW-FUNCTIONAL |
BACKFLOW-EPIPHENOMENAL | CONFOUNDED-NORM
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import (  # noqa: E402
    BATCH, forward_blocks)
from p6c_isa_expanded import (  # noqa: E402
    FEWSHOT, build_rows, spans_of, cat_spans_of, answer_tokens,
    FLOOR_GATE)
from p6h_seed_replication import prepare_fixed  # noqa: E402

OUT = REPO / 'tests/gpt5/result/p6j_backflow'
N_BLOCKS = 40
CAP_LAYERS = (4, 24)
INTERV_L = 24          # intervention at the L24 block input (post-block 23)
S_STAR = 2.0           # frozen P6c scale calibration
EFFECT_GATE = 0.05
INJ_GATE = 0.10
P6C_Z = REPO / 'tests/gpt5/result/p6c_isa_expanded/native_states.npz'


def capture_states(model, prompts, spans, cat_spans):
    """One forward: cat/ent span states at CAP_LAYERS + last logits."""
    t = model.t
    n = len(prompts)
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    widths = [len(x) for x in enc]
    width = ((max(widths) + 7) // 8) * 8
    cat_s = {L: [] for L in CAP_LAYERS}
    ent_s = {L: [] for L in CAP_LAYERS}
    LG = []
    with t.no_grad():
        for st in range(0, n, BATCH):
            chunk = list(range(st, min(st + BATCH, n)))
            xb, ang, mask = prepare_fixed(
                model, [prompts[i] for i in chunk], width)
            for b in range(N_BLOCKS):
                xb = forward_blocks(model, xb, ang, mask, b, b + 1)
                if b in CAP_LAYERS:
                    for row, gi in enumerate(chunk):
                        w0 = width - widths[gi]
                        cs = [w0 + i for i in cat_spans[gi]]
                        sp = [w0 + i for i in spans[gi]]
                        cat_s[b].append(xb[row, cs].float().cpu().numpy())
                        ent_s[b].append(xb[row, sp].float().cpu().numpy())
            lg = model.model.lm_head(model.decoder.norm(xb))
            LG.append(lg[:, -1].detach().cpu().float().numpy())
            print(f'capture packet {st // BATCH + 1}/'
                  f'{(n + BATCH - 1) // BATCH}', flush=True)
    cat_s = {L: [a for batch in v for a in batch] for L, v in cat_s.items()}
    ent_s = {L: [a for batch in v for a in batch] for L, v in ent_s.items()}
    return cat_s, ent_s, np.concatenate(LG, 0), widths, width


def run_arm(model, prompts, widths, width, spans, cat_spans, arm_fn,
            arm_name):
    """forward 0..INTERV_L, apply arm_fn(chunk_rows, xb), forward rest."""
    t = model.t
    n = len(prompts)
    LG = []
    with t.no_grad():
        for st in range(0, n, BATCH):
            chunk = list(range(st, min(st + BATCH, n)))
            xb, ang, mask = prepare_fixed(
                model, [prompts[i] for i in chunk], width)
            xb = forward_blocks(model, xb, ang, mask, 0, INTERV_L)
            arm_fn(chunk, xb, widths, width, spans, cat_spans)
            xb = forward_blocks(model, xb, ang, mask, INTERV_L, N_BLOCKS)
            lg = model.model.lm_head(model.decoder.norm(xb))
            LG.append(lg[:, -1].detach().cpu().float().numpy())
            print(f'{arm_name} packet {st // BATCH + 1}/'
                  f'{(n + BATCH - 1) // BATCH}', flush=True)
    return np.concatenate(LG, 0)


def acc_of(LG, rows, yi, ni):
    two = LG[:, [yi, ni]]
    yes = two.argmax(-1) == 0
    want = np.asarray([r['ptype'].startswith('TRUE') for r in rows])
    return float(np.mean(yes == want)), yes


def verdict_from(d_refresh, d_norm, d_placebo, inj_flip):
    if d_norm >= EFFECT_GATE and abs(d_refresh) < EFFECT_GATE:
        return 'CONFOUNDED-NORM'
    if abs(d_refresh - d_norm) >= EFFECT_GATE or inj_flip >= INJ_GATE:
        return 'BACKFLOW-FUNCTIONAL'
    if max(abs(d_refresh), abs(d_norm), abs(d_placebo)) < EFFECT_GATE \
            and inj_flip < INJ_GATE:
        return 'BACKFLOW-EPIPHENOMENAL'
    return 'BACKFLOW-AMBIGUOUS'


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, ents, l1_names, group_of = build_rows(smoke)
    model = Engine()
    try:
        spans = spans_of(model, rows)
        cat_spans = cat_spans_of(model, rows)
        yi, ni = answer_tokens(model)
        prompts = [r['prompt'] for r in rows]

        print(f'== capture n={len(rows)} ==', flush=True)
        cat_s, ent_s, LG_nat, widths, width = capture_states(
            model, prompts, spans, cat_spans)
        acc_nat, _ = acc_of(LG_nat, rows, yi, ni)
        print(f'NAT acc={acc_nat:.4f}', flush=True)
        if acc_nat < FLOOR_GATE:
            body = dict(verdict='FLOOR-WEAK', phase=3916, smoke=smoke,
                        acc_nat=round(acc_nat, 4))
            (OUT / f'{"smoke_" if smoke else ""}report.json').write_text(
                json.dumps(body, ensure_ascii=False, indent=1),
                encoding='utf-8')
            print('VERDICT: FLOOR-WEAK', flush=True)
            return body

        z = np.load(P6C_Z)
        Dw = z['Dwrong_L4']
        # direction vectors are indexed by the FULL material's FALSE_SIB
        # order; align smoke rows by (entity, probed-cat) key.
        full_rows, _, _, _ = build_rows(False)
        sib_rows = [r for r in full_rows if r['ptype'] == 'FALSE_SIB']
        key_map = {(r['entity'], r['cat']): k
                   for k, r in enumerate(sib_rows)}

        def refresh_cat(chunk, xb, widths, width, spans, cat_spans):
            for row, gi in enumerate(chunk):
                w0 = width - widths[gi]
                cs = [w0 + i for i in cat_spans[gi]]
                xb[row, cs] = xb[row, cs] + 0  # dtype anchor
                ref = model.t.tensor(cat_s[4][gi], dtype=xb.dtype,
                                     device='cuda')
                xb[row, cs] = ref

        def refresh_norm(chunk, xb, widths, width, spans, cat_spans):
            for row, gi in enumerate(chunk):
                w0 = width - widths[gi]
                cs = [w0 + i for i in cat_spans[gi]]
                cur = xb[row, cs].float()
                ref = model.t.tensor(cat_s[4][gi], device='cuda')
                n_cur = cur.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                n_ref = ref.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                xb[row, cs] = (cur * (n_ref / n_cur)).to(xb.dtype)

        def placebo_ent(chunk, xb, widths, width, spans, cat_spans):
            for row, gi in enumerate(chunk):
                w0 = width - widths[gi]
                sp = [w0 + i for i in spans[gi]]
                ref = model.t.tensor(ent_s[4][gi], dtype=xb.dtype,
                                     device='cuda')
                xb[row, sp] = ref

        def inj_wrong(chunk, xb, widths, width, spans, cat_spans):
            for row, gi in enumerate(chunk):
                r = rows[gi]
                if r['ptype'] != 'FALSE_SIB':
                    continue
                k = key_map[(r['entity'], r['cat'])]
                w0 = width - widths[gi]
                cs = [w0 + i for i in cat_spans[gi]]
                dv = model.t.tensor(
                    (S_STAR * Dw[k]).astype(np.float32), dtype=xb.dtype,
                    device='cuda')
                xb[row, cs] = xb[row, cs] + dv

        accs, inj_flip = {}, None
        for name, fn in (('REFRESH_L24', refresh_cat),
                         ('REFRESH_NORM', refresh_norm),
                         ('PLACEBO_L24', placebo_ent)):
            LG = run_arm(model, prompts, widths, width, spans, cat_spans,
                         fn, name)
            accs[name], _ = acc_of(LG, rows, yi, ni)
            print(f'{name} acc={accs[name]:.4f}', flush=True)
        LG = run_arm(model, prompts, widths, width, spans, cat_spans,
                     inj_wrong, 'INJ_WRONG_L24')
        _, yes = acc_of(LG, rows, yi, ni)
        tgt_idx = [i for i, r in enumerate(rows)
                   if r['ptype'] == 'FALSE_SIB']
        inj_flip = float(np.mean([yes[i] for i in tgt_idx]))
        print(f'INJ_WRONG_L24 flip={inj_flip:.4f}', flush=True)

        d_ref = accs['REFRESH_L24'] - acc_nat
        d_norm = accs['REFRESH_NORM'] - acc_nat
        d_pla = accs['PLACEBO_L24'] - acc_nat
        v = verdict_from(d_ref, d_norm, d_pla, inj_flip)
        body = dict(verdict=v, phase=3916, smoke=smoke,
                    prereg='P6J_BACKFLOW_PREREG_v1.md',
                    acc_nat=round(acc_nat, 4), accs=accs,
                    deltas=dict(refresh=round(d_ref, 4),
                                norm=round(d_norm, 4),
                                placebo=round(d_pla, 4)),
                    inj_flip=round(inj_flip, 4),
                    gates=dict(effect=EFFECT_GATE, inj=INJ_GATE,
                               s_star=S_STAR, interv_l=INTERV_L))
        (OUT / f'{"smoke_" if smoke else ""}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1),
            encoding='utf-8')
        print(f'VERDICT: {v}', flush=True)
        return body
    finally:
        model.close()
        gc.collect()


def selftest():
    rows, ents, l1_names, group_of = build_rows()
    assert len(rows) == 1088, len(rows)
    tgt = [i for i, r in enumerate(rows) if r['ptype'] == 'FALSE_SIB']
    assert len(tgt) == 192, len(tgt)
    z = np.load(P6C_Z)
    assert z['Dwrong_L4'].shape == (192, 4096), z['Dwrong_L4'].shape
    assert z['Dwrong_L4'].dtype == np.float64
    # norm-rescale identity: per-token ||cur * (n_ref/n_cur)|| == n_ref
    rng = np.random.default_rng(0)
    cur = rng.standard_normal((3, 8))
    ref = rng.standard_normal((3, 8)) * 3.0
    n_cur = np.linalg.norm(cur, axis=-1, keepdims=True)
    n_ref = np.linalg.norm(ref, axis=-1, keepdims=True)
    out = cur * (n_ref / n_cur)
    assert np.allclose(np.linalg.norm(out, axis=-1), n_ref.ravel(),
                       atol=1e-10)
    # verdict tree
    assert verdict_from(-0.10, 0.00, 0.00, 0.00) == 'BACKFLOW-FUNCTIONAL'
    assert verdict_from(0.00, 0.00, 0.00, 0.20) == 'BACKFLOW-FUNCTIONAL'
    assert verdict_from(-0.01, 0.01, 0.02, 0.03) == \
        'BACKFLOW-EPIPHENOMENAL'
    assert verdict_from(0.00, 0.10, 0.00, 0.00) == 'CONFOUNDED-NORM'
    assert verdict_from(0.12, 0.10, 0.00, 0.00) == 'BACKFLOW-AMBIGUOUS'
    rows_s, _, _, _ = build_rows(True)
    assert len(rows_s) == 136, len(rows_s)
    # smoke FALSE_SIB rows all resolvable through the (entity, cat) map
    sib_rows_t = [r for r in rows if r['ptype'] == 'FALSE_SIB']
    km = {(r['entity'], r['cat']) for r in sib_rows_t}
    assert len(km) == len(sib_rows_t) == 192, (len(km), len(sib_rows_t))
    for r in rows_s:
        if r['ptype'] == 'FALSE_SIB':
            assert (r['entity'], r['cat']) in km, (r['entity'], r['cat'])
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    elif mode == 'main':
        main(smoke=False)
    else:
        raise SystemExit(f'unknown mode {mode}')
