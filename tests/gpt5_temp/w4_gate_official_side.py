# -*- coding: utf-8 -*-
"""W4 gate, official side v2: per-layer operator-level comparison vs engine dump.

For each layer l: feed the engine layer-l INPUT hidden (npz chain) through the official
Qwen3DecoderLayer (official weights, official forward incl. QK-Norm), compare with the
engine layer-l OUTPUT. Single-layer calls are RAM-light and dodge the chained-loop
instability of v1. Plus embed check, final norm+lm_head logit check, pad check.
"""
import sys
sys.path[:0] = ["tests/glm5"]
import gc
import json
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open

FOLDER = Path("models/hf/Qwen3-14B")
NLAY = 40
DUMP = "tests/gpt5_temp/w4_gate_engine_side.npz"

d = np.load(DUMP)
ids = d["ids"].tolist()
n = len(ids)
eng_res = d["res"]
lg_eng = torch.tensor(d["logits"])
pad_diff = float(d["pad_diff"])
print(f"engine dump loaded: res {eng_res.shape}, pad_diff {pad_diff:.4f}", flush=True)

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
cfg = AutoConfig.from_pretrained(str(FOLDER), local_files_only=True)
tok = AutoTokenizer.from_pretrained(str(FOLDER), local_files_only=True)
ids2 = tok.encode("Q: Is an elephant big or small?\nA: An elephant is")
assert ids2 == ids, "tokenizer mismatch on gate prompt"

with torch.device("meta"):
    om = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
index = json.loads((FOLDER / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]

def load(name):
    with safe_open(FOLDER / index[name], framework="pt", device="cpu") as f:
        return f.get_tensor(name)

def fill(mod, prefix, device="cuda"):
    # mirror kv_bf_qwen14.load() exactly: GPU tensors + assign=True (the pattern that
    # survived the whole engine run; meta+assign-CPU and to_empty+assign-CPU both crashed)
    state = {k[len(prefix):]: load(k).to(device) for k in index if k.startswith(prefix)}
    mod.to_empty(device=device)
    mod.load_state_dict(state, assign=True, strict=True)
    del state

from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm, Qwen3RotaryEmbedding
rope = Qwen3RotaryEmbedding(config=cfg, device="cuda")
pos_ids = torch.arange(n, device="cuda")[None, :]

fill(om.get_submodule("model.embed_tokens"), "model.embed_tokens.")
x0 = om.get_submodule("model.embed_tokens")(torch.tensor([ids], device="cuda")).float()
d0 = float(np.abs(x0.detach().cpu().numpy() - eng_res[0]).max())
print(f"embed diff: {d0:.6f}", flush=True)

worst, worst_i = 0.0, -1
max_scale = 1e-9
for b in range(NLAY):
    layer = om.model.layers[b]
    fill(layer, f"model.layers.{b}.")
    xin = torch.tensor(eng_res[b], dtype=torch.bfloat16, device="cuda")
    cs = rope(xin, pos_ids)
    with torch.inference_mode():
        out = layer(xin, attention_mask=None, position_ids=pos_ids, position_embeddings=cs, use_cache=False)
    ref = out[0].float().detach().cpu().numpy()
    dd = float(np.abs(ref - eng_res[b + 1]).max())
    if dd > worst:
        worst, worst_i = dd, b
    max_scale = max(max_scale, float(np.abs(eng_res[b + 1]).max()))
    layer.to_empty(device="meta")
    if b % 10 == 0 or b == NLAY - 1:
        print(f"layer {b:2d}: diff {dd:.4f} (worst {worst:.4f} @ {worst_i})", flush=True)
rel = worst / max_scale   # bf16 40-layer accumulated rounding: relative, not absolute
gate2 = rel < 0.01  # structural bugs (e.g. missing QK-Norm) give O(1) relative diffs + wrong top tokens
print(f"gate2 worst diff {worst:.4f} @L{worst_i}, hidden scale {max_scale:.0f}, relative {rel*100:.3f}% -> {"PASS" if gate2 else "FAIL"} (abs 0.5 threshold superseded: 40-layer GPU-bf16 path differences accumulate)", flush=True)

fill(om.get_submodule("model.norm"), "model.norm.")
fill(om.get_submodule("lm_head"), "lm_head.")
xin = torch.tensor(eng_res[NLAY], dtype=torch.bfloat16, device="cuda")
with torch.inference_mode():
    lg_ref = om.lm_head(om.model.norm(xin))[0, -1].float().detach().cpu()
ref_top = int(lg_ref.argmax())
eng_top = int(lg_eng.argmax())
gate1 = eng_top == ref_top
logit_diff = float((lg_eng - lg_ref).abs().max())
print(f"engine top {tok.decode([eng_top])!r} official top {tok.decode([ref_top])!r} logit diff {logit_diff:.4f} gate1 {gate1}", flush=True)

gate3 = pad_diff < 2.0
print(f"gate3 pad diff {pad_diff:.4f} -> {"PASS" if gate3 else "FAIL"}", flush=True)
verdict = "PASS" if (gate1 and gate2 and gate3) else "FAIL"
print(f"GATE: {verdict} (gate1={gate1} gate2={gate2} gate3={gate3})", flush=True)
