# -*- coding: utf-8 -*-
"""P6b diagnostic: is the late-window cat-span patch machinery actually
writing, and does the answer position still READ the cat span at L32+?

Steps on 4 FALSE_SIB rows:
 1. capture cat-span state at L36, inject huge noise (norm = 4x state norm),
    verify post-injection state changed (machinery check);
 2. forward to end, compare final logits (top-5 + margin) vs no-injection;
 3. if states changed but logits did not -> readout channel closed
    (genuine inertness), not a patch bug.
No prereg: diagnostic only, not entered into the ledger.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import (  # noqa: E402
    BATCH, forward_blocks, prepare)
from p6a_isa_first import (  # noqa: E402
    N_BLOCKS, build_rows, spans_of, cat_spans_of, answer_tokens)


def main():
    rows, ents, l1_names = build_rows(False)
    tgt = [i for i, r in enumerate(rows) if r['ptype'] == 'FALSE_SIB'][:4]
    rows = [rows[i] for i in tgt]
    model = Engine()
    try:
        spans = spans_of(model, rows)
        cat_spans = cat_spans_of(model, rows)
        yi, ni = answer_tokens(model)
        prompts = [r['prompt'] for r in rows]
        enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
        widths = [len(x) for x in enc]
        width = ((max(widths) + 7) // 8) * 8
        W = 36
        with model.t.no_grad():
            xb, ang, mask = prepare(model, prompts)
            xb = forward_blocks(model, xb, ang, mask, 0, W + 1)
            # snapshot pre-injection cat states
            pre = []
            for row, gi in enumerate(range(len(rows))):
                w0 = width - widths[gi]
                sp = [w0 + i for i in cat_spans[gi]]
                pre.append(xb[row, sp].clone())
            # inject noise with norm = 4 x per-token state norm
            for row in range(len(rows)):
                w0 = width - widths[gi if False else row]
                sp = [w0 + i for i in cat_spans[row]]
                ref = pre[row]
                nrm = float(torch_norm(ref))
                noise = model.t.randn(ref.shape, dtype=xb.dtype,
                                      device=xb.device)
                noise = noise / max(float(torch_norm(noise)), 1e-12) * nrm * 4
                xb[row, sp] = xb[row, sp] + noise
            post = []
            for row in range(len(rows)):
                w0 = width - widths[row]
                sp = [w0 + i for i in cat_spans[row]]
                post.append(xb[row, sp].clone())
            delta = max(float((post[r] - pre[r]).norm()) for r in range(len(rows)))
            print(f'injection applied: max span delta norm = {delta:.2f} '
                  f'(state norm ~{float(torch_norm(pre[0])):.1f})', flush=True)
            xb = forward_blocks(model, xb, ang, mask, W + 1, N_BLOCKS)
            lg_p = model.model.lm_head(model.decoder.norm(xb))[:, -1].detach()
            # no-injection baseline
            xb2, ang2, mask2 = prepare(model, prompts)
            xb2 = forward_blocks(model, xb2, ang2, mask2, 0, N_BLOCKS)
            lg_0 = model.model.lm_head(model.decoder.norm(xb2))[:, -1].detach()
            for r in range(len(rows)):
                d = float((lg_p[r] - lg_0[r]).abs().max())
                kl = float((model.t.log_softmax(lg_p[r], -1)
                            * (model.t.log_softmax(lg_p[r], -1)
                               - model.t.log_softmax(lg_0[r], -1))).sum())
                tp_p = lg_p[r].topk(5).indices.tolist()
                tp_0 = lg_0[r].topk(5).indices.tolist()
                print(f'row{r}: max|dlg|={d:.4f} kl={kl:.4f} '
                      f'top5_p={[model.tok.decode([t]) for t in tp_p]} '
                      f'top5_0={[model.tok.decode([t]) for t in tp_0]} '
                      f'margin_p={float(lg_p[r, yi]-lg_p[r, ni]):.2f} '
                      f'margin_0={float(lg_0[r, yi]-lg_0[r, ni]):.2f}',
                      flush=True)
    finally:
        model.close()


def torch_norm(t):
    return t.float().norm()


if __name__ == '__main__':
    main()
