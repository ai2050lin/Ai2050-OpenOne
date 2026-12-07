# -*- coding: utf-8 -*-
"""Decompose layer-0 divergence: compare sub-steps against official modules."""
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

from transformers import AutoModelForCausalLM, AutoTokenizer
tok2 = AutoTokenizer.from_pretrained('models/hf/qwen3-4b', local_files_only=True)
m = AutoModelForCausalLM.from_pretrained('models/hf/qwen3-4b', dtype=torch.bfloat16, local_files_only=True).cuda().eval()

x = t.tensor([ids], device='cuda')
pos = t.arange(n, device='cuda')[None, :]
eng_x = e.decoder.embed_tokens(x)
ref_x = m.model.embed_tokens(x)
print('embed diff:', float((eng_x - ref_x).abs().max()))

# ---- attention sub-steps via OFFICIAL module on same weights, engine module alongside ----
with torch.inference_mode():
    ang_ref = m.model.rotary_emb(ref_x, pos)
    Lref = m.model.layers[0]
    # official attention
    attn_ref = Lref.self_attn(ref_x, position_embeddings=ang_ref, attention_mask=None)[0]
    # engine qkv vs official manual qkv
    v_eng = e.decoder.layers[0].input_layernorm(eng_x)
    m0 = e.decoder.layers[0].self_attn
    s = (*v_eng.shape[:-1], -1, 128)
    q_eng = m0.q_norm(m0.q_proj(v_eng).view(s)).transpose(1, 2)
    k_eng = m0.k_norm(m0.k_proj(v_eng).view(s)).transpose(1, 2)
    vv_eng = m0.v_proj(v_eng).view(s).transpose(1, 2)
    print('ln diff:', float((v_eng - Lref.input_layernorm(ref_x)).abs().max()))
    q_ref = Lref.self_attn.q_norm(Lref.self_attn.q_proj(ref_x).view(s)).transpose(1, 2)
    k_ref = Lref.self_attn.k_norm(Lref.self_attn.k_proj(ref_x).view(s)).transpose(1, 2)
    v_ref = Lref.self_attn.v_proj(ref_x).view(s).transpose(1, 2)
    print('q diff (pre-rope):', float((q_eng - q_ref).abs().max()))
    ang_eng = e.rope(eng_x, pos)
    print('cos diff:', float((ang_eng[0] - ang_ref[0]).abs().max()), 'sin diff:', float((ang_eng[1] - ang_ref[1]).abs().max()))
    q_eng2, k_eng2 = e.rotate(q_eng, k_eng, *ang_eng)
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
    q_ref2, k_ref2 = apply_rotary_pos_emb(q_ref, k_ref, *ang_ref)
    print('q diff (post-rope):', float((q_eng2 - q_ref2).abs().max()))
    # attention core: engine path vs sdpa with enable_gqa
    import torch.nn.functional as F
    mask = t.ones(1, n, dtype=t.bool, device='cuda').tril()[None, None]
    core_ref = F.scaled_dot_product_attention(q_ref2, k_ref2, v_ref, attn_mask=mask, scale=128**-.5, enable_gqa=True)
    core_ref = core_ref.transpose(1, 2).reshape(1, n, -1)
    core_eng = e.attention(e.decoder.layers[0], q_eng2, k_eng2, vv_eng, mask)
    print('attention core diff:', float((core_eng - core_ref).abs().max()))
    print('core shape:', tuple(core_eng.shape), tuple(core_ref.shape))
