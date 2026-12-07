# -*- coding: utf-8 -*-
"""W4 R-MET-52 engine gate for kv_bf_qwen14 vs official transformers Qwen3-14B.

RTX 5080 16GB cannot hold 27.5GB bf16 weights, so the official reference runs fully
loaded on CPU (bf16, low_cpu_mem_usage) while the streaming engine runs on GPU.
Checks:
  1. single-prompt top-token agreement (engine logits vs official logits)
  2. per-layer hidden-state equivalence (engine GPU bf16 vs official CPU bf16;
     tolerance is accumulated-bf16 scale, a structural bug such as missing QK-Norm
     produces O(1) diffs and wrong top tokens, cf. W3 rehearsal-4)
  3. pad / no-pad dual config: right-padded batch must not change non-pad logits
"""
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
print(f'prompt tokens: {n}')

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
print('engine top token:', repr(tok.decode([eng_top])))

# ---- official reference, fully loaded on CPU (bf16) ----
from transformers import AutoModelForCausalLM, AutoTokenizer
FOLDER = 'models/hf/Qwen3-14B'
tok2 = AutoTokenizer.from_pretrained(FOLDER, local_files_only=True)
m = AutoModelForCausalLM.from_pretrained(FOLDER, dtype=torch.bfloat16, local_files_only=True,
                                         low_cpu_mem_usage=True).eval()
ids2 = tok2.encode(PROMPT)
assert ids2 == ids, 'tokenizer mismatch'
with torch.inference_mode():
    out = m(t.tensor([ids2]), output_hidden_states=True)
ref = [h.clone().float() for h in out.hidden_states]  # 41 = embed + 40 layers
assert len(ref) == NLAY + 1, len(ref)
ref_top = int(out.logits[0, -1].float().argmax())
print('official top token:', repr(tok2.decode([ref_top])))

gate1 = eng_top == ref_top
lg_ref = out.logits[0, -1].float()
# CPU/GPU bf16 accumulate: logit-level diff should stay well below the gap scale
logit_diff = float((lg_eng - lg_ref).abs().max())
print(f'gate1 top-token agree: {gate1}   final-logit max abs diff: {logit_diff:.4f}')

print('embed diff:', float((eng_res[0] - ref[0]).abs().max()))
worst = 0.0
worst_i = -1
for i in range(NLAY):
    d = float((eng_res[i + 1] - ref[i + 1]).abs().max())
    if d > worst:
        worst, worst_i = d, i
print(f'gate2 worst layer diff: layer {worst_i} = {worst:.4f}')
gate2 = worst < 0.5 and logit_diff < 2.0

# ---- pad/no-pad dual config (engine path) ----
half = n - 3
b_ids = torch.full((2, n), tok.pad_token_id or tok.eos_token_id, dtype=torch.long)
b_ids[0, :] = t.tensor(ids)
b_ids[1, :half] = t.tensor(ids[:half])
att = torch.zeros(2, n, dtype=t.bool)
att[0, :] = True
att[1, :half] = True
pos2 = t.arange(n, device='cuda')[None, :].expand(2, -1)
ang2 = e.rope(e.decoder.embed_tokens(b_ids.cuda()), pos2)
# causal mask AND padding mask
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
      f'(gate1={gate1} gate2={gate2} gate3={gate3})')
e.close()
del m, ref
import gc; gc.collect()
