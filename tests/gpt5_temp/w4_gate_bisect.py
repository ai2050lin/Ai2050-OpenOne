# -*- coding: utf-8 -*-
"""Bisect gate3 divergence: replicate gate main-forward (CPU->cuda embed) vs pad forward, layer by layer."""
import sys
sys.path[:0] = ['tests/glm5']
import torch
from kv_bf_qwen14 import Engine

PROMPT = 'Q: Is an elephant big or small?\nA: An elephant is'
NLAY = 40
e = Engine()
tok = e.tok
t = e.t
ids = tok.encode(PROMPT)
n = len(ids)

# ---- replicate gate MAIN segment ----
with t.inference_mode():
    x = t.tensor([ids], device='cuda')
    pos = t.arange(n, device='cuda')[None, :]
    xb0 = e.decoder.embed_tokens(x).cpu()
    ang = e.rope(xb0.cuda(), pos)
    mask = t.ones(1, n, dtype=t.bool, device='cuda').tril()[None, None]
    xb = xb0.cuda()
    res_main = [xb.detach().float().cpu().numpy()]
    for b in range(NLAY):
        with e.block(b) as layer:
            q, k, v = e.qkv(layer, xb, ang)
            z = e.attention(layer, q, k, v, mask)
            p = xb + layer.self_attn.o_proj(z)
            h = layer.post_attention_layernorm(p)
            a = e.mlp_hidden(layer, h)
            xb = p + layer.mlp.down_proj(a)
        res_main.append(xb.detach().float().cpu().numpy())
    lg_main = e.logits(xb.to(torch.bfloat16))[0, -1].float()
print('main top:', repr(tok.decode([int(lg_main.argmax())])), flush=True)

# ---- replicate gate PAD segment ----
e.t.cuda.empty_cache()
with t.inference_mode():
    half = n - 3
    pad_id = tok.pad_token_id or tok.eos_token_id
    b_ids = torch.full((2, n), pad_id, dtype=torch.long)
    b_ids[0, :] = t.tensor(ids)
    b_ids[1, :half] = t.tensor(ids[:half])
    att = torch.zeros(2, n, dtype=t.bool)
    att[0, :] = True
    att[1, :half] = True
    pos2 = t.arange(n, device='cuda')[None, :].expand(2, -1)
    ang2 = e.rope(e.decoder.embed_tokens(b_ids.cuda()), pos2)
    m2 = (t.ones(2, n, n, dtype=t.bool, device='cuda').tril() & att[:, None, :].cuda())[:, None, :, :]
    xb = e.decoder.embed_tokens(b_ids.cuda())
    res_pad = [xb[0].detach().float().cpu().numpy()]
    for b in range(NLAY):
        with e.block(b) as layer:
            q, k, v = e.qkv(layer, xb, ang2)
            z = e.attention(layer, q, k, v, m2)
            p = xb + layer.self_attn.o_proj(z)
            h = layer.post_attention_layernorm(p)
            a = e.mlp_hidden(layer, h)
            xb = p + layer.mlp.down_proj(a)
        res_pad.append(xb[0].detach().float().cpu().numpy())
    lg_pad = e.logits(xb)[0, -1].float()
print('pad-seg top:', repr(tok.decode([int(lg_pad.argmax())])), flush=True)

print('final logit diff:', float((lg_main - lg_pad).abs().max()), flush=True)
import numpy as np
rm = np.stack(res_main); rp = np.stack(res_pad)
for l in range(NLAY + 1):
    d = float(np.abs(rm[l] - rp[l]).max())
    if d > 0.01 or l < 2 or l == NLAY:
        print(f'layer {l}: diff {d:.4f}  main_scale {float(np.abs(rm[l]).max()):.2f}')
