# -*- coding: utf-8 -*-
"""W4 gate, engine side: run streaming engine on GPU, dump states for the official-side gate."""
import sys
sys.path[:0] = ['tests/glm5']
import numpy as np
import torch
from kv_bf_qwen14 import Engine

PROMPT = 'Q: Is an elephant big or small?\nA: An elephant is'
NLAY = 40
OUTN = 'tests/gpt5_temp/w4_gate_engine_side.npz'

e = Engine()
tok = e.tok
t = e.t
ids = tok.encode(PROMPT)
n = len(ids)
print(f'prompt tokens: {n}', flush=True)

with t.inference_mode():
    x = t.tensor([ids], device='cuda')
    pos = t.arange(n, device='cuda')[None, :]
    xb = e.decoder.embed_tokens(x).cpu()
    res = [xb.detach().float().cpu().numpy()]
    ang = e.rope(xb.cuda(), pos)
    mask = t.ones(1, 1, n, n, dtype=t.bool, device='cuda').tril()
    xb = xb.cuda()
    for b in range(NLAY):
        with e.block(b) as layer:
            q, k, v = e.qkv(layer, xb, ang)
            z = e.attention(layer, q, k, v, mask)
            p = xb + layer.self_attn.o_proj(z)
            h = layer.post_attention_layernorm(p)
            a = e.mlp_hidden(layer, h)
            xb = p + layer.mlp.down_proj(a)
        res.append(xb.detach().float().cpu().numpy())
    lg_eng = e.logits(xb.to(torch.bfloat16))[0, -1].float()
eng_top = int(lg_eng.argmax())
print('engine top token:', repr(tok.decode([eng_top])), flush=True)

# pad/no-pad dual config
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
    for b in range(NLAY):
        with e.block(b) as layer:
            q, k, v = e.qkv(layer, xb, ang2)
            z = e.attention(layer, q, k, v, m2)
            p = xb + layer.self_attn.o_proj(z)
            h = layer.post_attention_layernorm(p)
            a = e.mlp_hidden(layer, h)
            xb = p + layer.mlp.down_proj(a)
    lg_b = e.logits(xb)[0, -1].float()
pad_diff = float((lg_b - lg_eng).abs().max())
print(f'gate3 pad/no-pad max logit diff (row 0): {pad_diff:.6f}', flush=True)

np.savez_compressed(OUTN, ids=np.array(ids),
                    res=np.stack(res).astype(np.float32),
                    logits=lg_eng.detach().cpu().numpy(), pad_diff=np.float32(pad_diff))
print('engine side saved:', OUTN, flush=True)
e.close()
