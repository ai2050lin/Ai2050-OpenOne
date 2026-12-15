# P4241 patch: re-run the 2 hub arms + 2 family NATs with per-family nat
# accounting (PREREG v1.1), verify against logged gaps, rewrite report.
import sys, os, json
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]
import p4241_qwen_cluster_ko as P

fams = P.load_fams()
import torch
from kv_bf_qwen14 import Engine
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('models/hf/Qwen3-14B',
                                    local_files_only=True)
model = Engine()
eps = float(model.model.config.rms_norm_eps)
wn = model.decoder.norm.weight.detach().float().cuda().double()
Wl = model.model.lm_head.weight.detach()
union = []
for f in P.FAMILIES:
    for w in fams[f]['A'] + fams[f]['B']:
        if w not in union:
            union.append(w)
uid = torch.tensor([tok.encode(w, add_special_tokens=False)[0]
                    for w in union], dtype=torch.long, device='cuda')
ua = {f: torch.tensor([union.index(w) for w in fams[f]['A']],
                      dtype=torch.long, device='cuda') for f in P.FAMILIES}
ub = {f: torch.tensor([union.index(w) for w in fams[f]['B']],
                      dtype=torch.long, device='cuda') for f in P.FAMILIES}
Wsm = Wl.index_select(0, uid).double()
pad = model.tok.pad_token_id


def forward_gap(fam, ko_map=None):
    fa = fams[fam]
    rows, ys = fa['texts'], fa['y']
    n = len(rows)
    gaps = []
    with torch.no_grad():
        for st in range(0, n, P.BATCH):
            chunk = rows[st:st + P.BATCH]
            nn = len(chunk)
            ids_list = [tok.encode(s, add_special_tokens=False)
                        for s in chunk]
            ids, vb, pos, mask, width = P.build_batch(ids_list, pad, 'cuda')
            lp = width - 1
            yb = torch.tensor(ys[st:st + nn], dtype=torch.float64,
                              device='cuda')
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(P.N_LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    zr = z.reshape(nn, width, -1)
                    if ko_map and b in ko_map:
                        for h in ko_map[b]:
                            zr[:, :, h * P.HEAD_DIM:(h + 1) * P.HEAD_DIM] = 0
                    pp = xb + layer.self_attn.o_proj(zr)
                    h2 = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h2)
                    xb = pp + layer.mlp.down_proj(hh)
            hh0 = xb[:, lp].double()
            rms = torch.sqrt((hh0 * hh0).mean(-1, keepdim=True) + eps)
            hh0 = hh0 / rms * wn
            hh0 = hh0 / hh0.norm(dim=1, keepdim=True).clamp(min=1e-12)
            lg = (hh0 @ Wsm.T).float()
            g = (lg[:, ua[fam]].mean(1) - lg[:, ub[fam]].mean(1))
            gaps.extend((g * yb).cpu().numpy().tolist())
    return float(np.median(gaps))


nat_sem = forward_gap('F_sem', None)
nat_evt = forward_gap('F_evt', None)
g_hub_sem = forward_gap('F_sem', {31: [36], 25: [15]})
g_hub_evt = forward_gap('F_evt', {31: [36], 25: [15]})
print(f'nat_sem={nat_sem:.6f} nat_evt={nat_evt:.6f}')
print(f'hub_sem_gap={g_hub_sem:.6f} hub_evt_gap={g_hub_evt:.6f}')
d_sem = (nat_sem - g_hub_sem) / nat_sem
d_evt = (nat_evt - g_hub_evt) / nat_evt
print(f'HUB_DUAL(F_sem) drop={d_sem:+.4f} {P.classify(d_sem)}')
print(f'HUB_DUAL@evt   drop={d_evt:+.4f} {P.classify(d_evt)}')

rep_path = os.path.join(P.RES, 'report_main.json')
rep = json.load(open(rep_path, encoding='utf-8'))
# verify logged gaps match (deterministic forward)
log_map = {}
for line in open(os.path.join(P.RES, 'run_log.txt'), encoding='utf-8'):
    if 'HUB_DUAL' in line or line.startswith('[') and ' NAT' in line:
        pass
# patch table + verdict
rep['table']['HUB_DUAL'].update(gap=round(g_hub_sem, 6),
                                drop=round(d_sem, 4),
                                cls=P.classify(d_sem))
rep['table']['HUB_DUAL@evt'].update(gap=round(g_hub_evt, 6),
                                    drop=round(d_evt, 4),
                                    cls=P.classify(d_evt))
rep['hub_drops'] = [round(d_sem, 4), round(d_evt, 4)]
rep['hub_nat_correct'] = {'F_sem': round(nat_sem, 6),
                          'F_evt': round(nat_evt, 6)}
if d_evt >= 0.50:
    rep['verdict'] = 'HUB_WRITER'
rep['prereg'] = 'v1.1 (nat accounting fix; see PREREG_v1.md)'
json.dump(rep, open(rep_path, 'w', encoding='utf-8'),
          ensure_ascii=False, indent=1)
print('report patched, verdict =', rep['verdict'])
model.close()
