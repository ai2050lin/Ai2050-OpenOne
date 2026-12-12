# -*- coding: utf-8 -*-
"""P3963 diagnostic: verify NF4 KO patch efficacy + per-token effect.
1. Logits diff with/without KO patch (must be nonzero if patch works).
2. Pre-zero HH values at KO indices at pos0 col.
3. Per-position CE delta (pos0-region vs rest) to see where effect lives."""
import sys

import numpy as np
import torch

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3954_s3_bias_register import NEUTRAL          # noqa: E402
from p3962_d2_qwen14_cross import build_batch       # noqa: E402

TOP16 = json_top16 = None
import json
r62 = json.load(open('tests/gpt5/result/p3962_d2_qwen14_cross/report.json',
                     encoding='utf-8'))
top16 = r62['P1']['top16']
L = r62['P1']['Lstar']

from transformers import AutoModelForCausalLM, AutoTokenizer
folder = 'models/hf/Qwen3-14B-bnb-nf4'
nfm = AutoModelForCausalLM.from_pretrained(folder, local_files_only=True,
                                           torch_dtype=torch.bfloat16).eval()
ntok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
if ntok.pad_token_id is None:
    ntok.pad_token = ntok.eos_token
nfm.cuda()

sents = NEUTRAL[:4]
enc = [ntok.encode(s, add_special_tokens=False) for s in sents]
width = ((max(len(x) for x in enc) + 7) // 8) * 8
ids = torch.full((len(enc), width), ntok.pad_token_id, dtype=torch.long)
am = torch.zeros((len(enc), width), dtype=torch.long)
for i, x in enumerate(enc):
    ids[i, -len(x):] = torch.tensor(x)
    am[i, -len(x):] = 1
pos_ids = (am.cumsum(-1) - 1).clamp(min=0)

mlp6 = nfm.model.layers[L].mlp


def run_with(patch):
    with torch.no_grad():
        out = nfm(input_ids=ids.cuda(), attention_mask=am.cuda(),
                  position_ids=pos_ids.cuda())
        return out.logits.float().cpu().numpy()


lg_nat = run_with(False)

orig_fwd = mlp6.forward
state = {}


def probe_forward(hidden_states):
    hh = (mlp6.act_fn(mlp6.gate_proj(hidden_states))
          * mlp6.up_proj(hidden_states))
    p0 = (pos_ids.cuda() == 0)
    vals = hh[p0][:, top16[:4]].detach().cpu().float().numpy()
    state['hh_pos0_top4'] = vals
    hh2 = hh.clone()
    hh2[:, :, top16] = 0
    return mlp6.down_proj(hh2)


mlp6.forward = probe_forward
lg_ko = run_with(True)
mlp6.forward = orig_fwd

d = np.abs(lg_ko - lg_nat)
print('max |dlogit| overall:', float(d.max()))
print('mean |dlogit|:', float(d.mean()))
p0cols = [int((pos_ids[i] == 0).nonzero()[0][0]) for i in range(len(enc))]
print('pos0 cols:', p0cols)
print('dlogit at pos0 rows mean:', float(d.mean(axis=2)[np.arange(4),
                                                      p0cols].mean()))
print('hh pos0 top4 values (row0):', state['hh_pos0_top4'][0].round(1))
# per-position CE delta
ce_n = -torch.log_softmax(torch.tensor(lg_nat), -1)
ce_k = -torch.log_softmax(torch.tensor(lg_ko), -1)
tgt = ids[:, 1:].numpy()
dall = (ce_k.numpy() - ce_n.numpy())           # (4, width, V)
rows = np.arange(4)[:, None]
cols = np.arange(width - 1)[None, :]
dsel = dall[rows, cols, tgt]                   # (4, width-1)
ok = am[:, 1:].numpy().astype(bool)
late = ok & (cols >= width // 2)
print('CE delta all valid:', round(float(dsel[ok].mean()), 4),
      ' late-half:', round(float(dsel[late].mean()), 4))
# --- NF4 pos0 giant-activation scan (layer L, 4 sentences) ---
hh_all = {}
def scan_forward(hidden_states):
    hh = (mlp6.act_fn(mlp6.gate_proj(hidden_states))
          * mlp6.up_proj(hidden_states))
    hh_all['v'] = hh.detach().cpu().float().numpy()
    return mlp6.down_proj(hh)

mlp6.forward = scan_forward
with torch.no_grad():
    nfm(input_ids=ids.cuda(), attention_mask=am.cuda(),
        position_ids=pos_ids.cuda())
mlp6.forward = orig_fwd
v = hh_all['v']                      # (4, width, inter)
p0 = (pos_ids.numpy() == 0)
p0v = v[p0]                          # (4, inter)
print('NF4 HH at pos0: max=', float(p0v.max()),
      'argmax=', int(p0v.max(0).argmax()),
      'mean=', round(float(p0v.mean()), 4))
rest = v[am.numpy().astype(bool)]
rest = rest[(pos_ids.numpy()[:, None] * np.ones_like(am.numpy())).astype(bool) == False] if False else None
# rest mean over non-pos0 valid cols
mask_valid = am.numpy().astype(bool)
mask_p0 = p0 & mask_valid
rest_vals = v[(~mask_p0) & mask_valid]
print('NF4 HH rest valid: mean=', round(float(rest_vals.mean()), 4),
      'max=', float(rest_vals.max()))
print('NF4 rest per-unit max-of-mean placeholder ok')
