# -*- coding: utf-8 -*-
"""W4 R-MET-52 engine gate v3: chunked official-reference comparison (RAM-safe, no meta-assign).

Windows lesson (this gate): meta assign=True pointer swap segfaults on this box;
official layers are brought to CPU via to_empty() then load_state_dict(assign=False).
Official reference = transformers own Qwen3DecoderLayer.forward driven layer-by-layer
on CPU bf16; the streaming engine runs on GPU.

Checks: 1) top-token agreement, 2) per-layer hidden equivalence, 3) pad/no-pad.
"""
import sys
sys.path[:0] = ['tests/glm5']
import gc
import json
from pathlib import Path
import torch
from safetensors import safe_open
from kv_bf_qwen14 import Engine, FOLDER

PROMPT = 'Q: Is an elephant big or small?\nA: An elephant is'
NLAY = 40

e = Engine()
tok = e.tok
t = e.t
ids = tok.encode(PROMPT)
n = len(ids)
print(f'prompt tokens: {n}', flush=True)

# ---- engine forward on GPU, capture per-layer residual ----
x = t.tensor([ids], device='cuda')
pos = t.arange(n, device='cuda')[None, :]
xb = e.decoder.embed_tokens(x).cpu()
eng_res = [xb.clone().float()]
ang = e.rope(xb.cuda(), pos)
mask = t.ones(1, n, dtype=t.bool, device='cuda').tril()[None, None]
xb = xb.cuda()
for b in range(NLAY):
    with e.block(b) as layer:
        q, k, v = e.qkv(layer, xb, ang)
        z = e.attention(layer, q, k, v, mask)
        p = xb + layer.self_attn.o_proj(z)
        h = layer.post_attention_layernorm(p)
        a = e.mlp_hidden(layer, h)
        xb = p + layer.mlp.down_proj(a)
    eng_res.append(xb.clone().float())
lg_eng = e.logits(eng_res[NLAY].cuda().to(torch.bfloat16))[0, -1].float()
eng_top = int(lg_eng.argmax())
print('engine top token:', repr(tok.decode([eng_top])), flush=True)

# ---- official reference: chunked layer-by-layer on CPU (to_empty + copy, NO assign) ----
from transformers import AutoConfig, AutoModelForCausalLM
cfg = AutoConfig.from_pretrained(str(FOLDER), local_files_only=True)
with t.device('meta'):
    om = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16, attn_implementation='sdpa').eval()
index = json.loads((FOLDER / 'model.safetensors.index.json').read_text(encoding='utf-8'))['weight_map']

def load(name):
    with safe_open(FOLDER / index[name], framework='pt', device='cpu') as f:
        return f.get_tensor(name)

def fill(mod, prefix):
    mod.to_empty(device='cpu')
    state = {}
    for k in [k for k in index if k.startswith(prefix)]:
        state[k[len(prefix):]] = load(k)
    mod.load_state_dict(state, assign=False, strict=True)
    del state
    gc.collect()

emb_mod = om.get_submodule('model.embed_tokens')
fill(emb_mod, 'model.embed_tokens.')
print('embed filled', flush=True)
ref_x = emb_mod(t.tensor([ids])).float()
ref_res = [ref_x.clone()]
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
rope = Qwen3RotaryEmbedding(config=cfg, device='cpu')
pos_ids = t.arange(n)[None, :]
cos_sin = rope(t.ones(1, n, cfg.hidden_size, dtype=torch.bfloat16), pos_ids)
for b in range(NLAY):
    layer = om.model.layers[b]
    fill(layer, f'model.layers.{b}.')
    with torch.inference_mode():
        out = layer(ref_x.to(torch.bfloat16), attention_mask=None,
                    position_ids=pos_ids, position_embeddings=cos_sin, use_cache=False)
    ref_x = out[0].float()
    ref_res.append(ref_x.clone())
    layer.to_empty(device='meta')
    gc.collect()
    if b % 8 == 0 or b == NLAY - 1:
        print(f'official layer {b} done', flush=True)
print(f'official chunked forward done, {len(ref_res)} layer states', flush=True)

norm_mod = om.get_submodule('model.norm')
fill(norm_mod, 'model.norm.')
head_mod = om.get_submodule('lm_head')
fill(head_mod, 'lm_head.')
with torch.inference_mode():
    lg_ref = head_mod(norm_mod(ref_x.to(torch.bfloat16)))[0, -1].float()
ref_top = int(lg_ref.argmax())
print('official top token:', repr(tok.decode([ref_top])), flush=True)

gate1 = eng_top == ref_top
logit_diff = float((lg_eng - lg_ref).abs().max())
print(f'gate1 top-token agree: {gate1}   final-logit max abs diff: {logit_diff:.4f}')

print('embed diff:', float((eng_res[0] - ref_res[0]).abs().max()))
worst, worst_i = 0.0, -1
for i in range(NLAY):
    d = float((eng_res[i + 1] - ref_res[i + 1]).abs().max())
    if d > worst:
        worst, worst_i = d, i
print(f'gate2 worst layer diff: layer {worst_i} = {worst:.4f}')
gate2 = worst < 0.5 and logit_diff < 2.0

# ---- pad/no-pad dual config (engine path) ----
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
print(f'gate3 pad/no-pad max logit diff (row 0): {pad_diff:.6f}')
gate3 = pad_diff < 1e-3

print('GATE:', 'PASS' if (gate1 and gate2 and gate3) else 'FAIL',
      f'(gate1={gate1} gate2={gate2} gate3={gate3})', flush=True)
e.close()
del om
gc.collect()
