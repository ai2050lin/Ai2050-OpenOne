# -*- coding: utf-8 -*-
"""Compare engine per-layer residuals vs official transformers forward (locate divergence)."""
import sys
sys.path[:0] = ['tests/glm5']
import torch
from kv_bf_qwen4 import Engine

prompt = 'Q: Is an elephant big or small?\nA: An elephant is'

e = Engine()
tok = e.tok
t = e.t
ids = tok.encode(prompt)
n = len(ids)

# engine forward, capture per-layer residual
x = t.tensor([ids], device='cuda')
pos = t.arange(n, device='cuda')[None, :]
xb = e.decoder.embed_tokens(x).cpu()
eng_res = [xb.clone().float()]
ang = e.rope(xb.cuda(), pos)
mask = t.ones(1, n, dtype=t.bool, device='cuda').tril()[None, None]
xb = xb.cuda()
for b in range(36):
    with e.block(b) as layer:
        q, k, v = e.qkv(layer, xb, ang)
        z = e.attention(layer, q, k, v, mask)
        p = xb + layer.self_attn.o_proj(z)
        h = layer.post_attention_layernorm(p)
        a = e.mlp_hidden(layer, h)
        xb = p + layer.mlp.down_proj(a)
    eng_res.append(xb.clone().float())

# official forward with all hidden states
from transformers import AutoModelForCausalLM, AutoTokenizer
tok2 = AutoTokenizer.from_pretrained('models/hf/qwen3-4b', local_files_only=True)
m = AutoModelForCausalLM.from_pretrained('models/hf/qwen3-4b', dtype=torch.bfloat16, local_files_only=True).cuda().eval()
ids2 = tok2.encode(prompt)
assert ids2 == ids
with torch.inference_mode():
    out = m(t.tensor([ids2], device='cuda'), output_hidden_states=True)
ref = [h.clone().float() for h in out.hidden_states]  # 37 = embed + 36 layers
assert len(ref) == 37, len(ref)

print('embed diff:', float((eng_res[0].cuda() - ref[0]).abs().max()))
worst = 0.
for i in range(36):
    d = float((eng_res[i + 1].cuda() - ref[i + 1]).abs().max())
    worst = max(worst, d)
    if d > 0.05 or i < 2:
        print(f'layer {i}: max abs diff {d:.4f}')
print(f'worst layer diff: {worst:.4f}')
lg_eng = e.logits(eng_res[36].cuda().to(torch.bfloat16))[0].float()
lg_ref = out.logits[0, -1].float()
print('final logit argmax engine:', repr(tok.decode([int(lg_eng.argmax())])),
      ' official:', repr(tok2.decode([int(lg_ref.argmax())])),
      ' maxdiff:', float((lg_eng - lg_ref).abs().max()))
