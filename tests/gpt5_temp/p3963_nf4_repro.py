# -*- coding: utf-8 -*-
"""P3963 repro: main-path NF4 loss on 32 sentences, exact main sequence."""
import json
import sys

import torch

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3954_s3_bias_register import NEUTRAL          # noqa: E402

r62 = json.load(open('tests/gpt5/result/p3962_d2_qwen14_cross/report.json',
                     encoding='utf-8'))
top16q = r62['P1']['top16']
L = r62['P1']['Lstar']
neutral = NEUTRAL

from transformers import AutoModelForCausalLM, AutoTokenizer
folder = 'models/hf/Qwen3-14B-bnb-nf4'
nfm = AutoModelForCausalLM.from_pretrained(folder, local_files_only=True,
                                           torch_dtype=torch.bfloat16).eval()
ntok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
if ntok.pad_token_id is None:
    ntok.pad_token = ntok.eos_token
nfm.cuda()


def nf4_loss(ko=False):
    enc = [ntok.encode(s, add_special_tokens=False) for s in neutral]
    width = ((max(len(x) for x in enc) + 7) // 8) * 8
    ids = torch.full((len(enc), width), ntok.pad_token_id, dtype=torch.long)
    am = torch.zeros((len(enc), width), dtype=torch.long)
    for i, x in enumerate(enc):
        ids[i, -len(x):] = torch.tensor(x)
        am[i, -len(x):] = 1
    pos_ids = (am.cumsum(-1) - 1).clamp(min=0)
    with torch.no_grad():
        out = nfm(input_ids=ids.cuda(), attention_mask=am.cuda(),
                  position_ids=pos_ids.cuda())
        lg = out.logits.float()
        ce = torch.nn.functional.cross_entropy(
            lg[:, :-1].reshape(-1, lg.shape[-1]),
            ids[:, 1:].cuda().reshape(-1), reduction='none')
        ce = ce.view(len(enc), width - 1)
        ok = am[:, 1:].bool().cuda()
    return float(ce[ok].sum() / ok.sum()), lg


nat, lg_nat = nf4_loss(False)
mlp6 = nfm.model.layers[L].mlp
orig_fwd = mlp6.forward
probe = {}


def ko_forward(hidden_states, _idx=top16q):
    hh = (mlp6.act_fn(mlp6.gate_proj(hidden_states))
          * mlp6.up_proj(hidden_states))
    probe['max_hh_at_idx'] = float(hh[:, :, _idx].abs().max())
    hh[:, :, _idx] = 0
    return mlp6.down_proj(hh)


mlp6.forward = ko_forward
ko, lg_ko = nf4_loss(True)
mlp6.forward = orig_fwd
d = (lg_ko - lg_nat).abs().max()
print(f'NAT={nat:.4f} KO16={ko:.4f} d={ko - nat:+.4f}', flush=True)
print(f'patch evidence: max|hh at KO idx|={probe["max_hh_at_idx"]:.1f} '
      f'max|dlogit|={float(d):.2f}', flush=True)
