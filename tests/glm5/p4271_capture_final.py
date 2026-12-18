# -*- coding: utf-8 -*-
"""P4271 material repair: captures_A0.npz lacks the FINAL pre-norm
state (its 'h33' is the L33-ENTRY state, P66.forward_cloze returns
out_h = entry states). Minimal GPU A0 capture with a verbatim mirror
of P66.forward_cloze's A0 path, collecting hf (final pre-norm) and
A0 logits; a0 must bit-match the 12-15 value.
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(
    os.path.abspath(__file__)), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4077_gemmascale as P77          # noqa: E402

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4271_signature')
N_LAYERS = 34
A0_GPU = -1.8955500721931458


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def forward_A0_final(model, t, prompts_meta, inj_l=31):
    """P66.forward_cloze A0 path verbatim; returns (logits, hf_final)."""
    import torch
    from p3962_d2_qwen14_cross import build_batch
    out_lg, out_hf = [], []
    n = len(prompts_meta)
    with torch.no_grad():
        for st_ in range(0, n, 72):
            chunk = prompts_meta[st_:st_ + 72]
            ids, vb, pos, mask, width = build_batch(
                [pm['ids'] for pm in chunk], model.tok.pad_token_id,
                'cuda')
            cols = np.array([width - len(pm['ids']) + pm['ro']
                             for pm in chunk])
            nn = ids.shape[0]
            ro_t = torch.from_numpy(cols).to(ids.device)
            idx_t = torch.arange(nn, device=ids.device)
            xb, ang = P77.forward_to(model, ids, pos, mask, width, inj_l)
            h = xb[idx_t, ro_t].float()
            assert bool(torch.isfinite(h).all())
            xb = xb.clone()
            xb[idx_t, ro_t] = h.to(xb.dtype)
            for b in range(inj_l, N_LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.post_attention_layernorm(
                        layer.self_attn.o_proj(z))
                    hh = model.mlp_hidden(
                        layer, layer.pre_feedforward_layernorm(pp))
                    xb = pp + layer.post_feedforward_layernorm(
                        layer.mlp.down_proj(hh))
            hf = xb[idx_t, ro_t].float()
            lg = model.logits(
                hf.to(model.model.lm_head.weight.dtype)).float()
            assert np.isfinite(lg.cpu().numpy()).all()
            out_lg.append(lg.cpu().numpy())
            out_hf.append(hf.detach().cpu().numpy().astype(np.float32))
            log(f'packet rows={st_ + nn}/{n}')
    return np.concatenate(out_lg), np.concatenate(out_hf)


def run():
    import torch
    from kv_bf_gemma3 import Engine
    import p4266_reset as P66
    model = Engine()
    t = torch
    pm, ent_seq, e2g, cids = P66.build_cloze(model)
    L0, hf = forward_A0_final(model, t, pm, inj_l=31)
    from p4269_gainscan import margins_of
    _, e2g2, _ = P77.cloze_rows()
    m0, ents = margins_of(L0, pm, cids, e2g2)
    a0 = float(np.mean(m0))
    dev = abs(a0 - A0_GPU)
    log(f'a0 (this run) = {a0:.10f}  dev vs 12-15 value = {dev:.2e}')
    z = np.load(os.path.join(P66.RES, 'captures_A0.npz'))
    assert [str(x) for x in ents] == [str(x) for x in z['ents']]
    np.savez(os.path.join(RES, 'captures_final.npz'),
             hf=hf, L0=L0.astype(np.float32),
             ents=np.array([str(x) for x in ents]))
    model.close()
    json.dump({'a0': a0, 'dev_vs_1215': dev},
              open(os.path.join(RES, 'capture_meta.json'), 'w',
                   encoding='utf-8'))
    log(f'captures_final.npz saved (dev={dev:.2e})')


if __name__ == '__main__':
    os.makedirs(RES, exist_ok=True)
    run()
