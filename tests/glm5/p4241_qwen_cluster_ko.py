# P4241: qwen3-14B cluster-level KO over P4240 candidate heads (29, incl 2 hubs).
# KO semantics = P4147 verbatim: zero the head's column slice of the merged
# attention output before o_proj, at the head's own block (multi-block cluster).
# Endpoint readout = P4240 norm-lens gap machine (label-aligned word-set gap).
# PREREG: tests/glm5/result/p4241_qwen_cluster_ko/PREREG_v1.md
import sys, os, json, time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4122_clozesteer as M22
import p4121_sempol as M21
import p4129_dirfamily2 as M29
from p3962_d2_qwen14_cross import build_batch

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4241_qwen_cluster_ko')
P4240 = os.path.join(ROOT, 'tests', 'glm5', 'result',
                     'p4240_qwen_head_atlas_a', 'report_main.json')
SEED = 4241
BATCH = 24
N_LAYERS, HEADS, HEAD_DIM, HID = 40, 40, 128, 5120
G_RAND = 0.10

FAMILIES = ['F_sem', 'F_evt', 'F_syn_t', 'F_syn_n']
HUBS = [(31, 36), (25, 15)]

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def load_fams():
    t_sem, y_sem = [], []
    for a, b in M21.SEMANTIC_PAIRS:
        t_sem.append(a)
        y_sem.append(1)
        t_sem.append(b)
        y_sem.append(-1)
    t_evt, fam_evt = M22.build_texts()
    t_t, fam_t = M29.build_tense()
    t_n, fam_n = M29.build_number()
    return {
        'F_sem': {'texts': t_sem, 'y': np.array(y_sem),
                  'A': M22.POS_WORDS, 'B': M22.NEG_WORDS},
        'F_evt': {'texts': t_evt, 'y': np.where(fam_evt == 0, 1, -1),
                  'A': M22.POS_WORDS, 'B': M22.NEG_WORDS},
        'F_syn_t': {'texts': t_t, 'y': np.where(fam_t == 0, 1, -1),
                    'A': M29.PAST_W, 'B': M29.FUT_W},
        'F_syn_n': {'texts': t_n, 'y': np.where(fam_n == 0, 1, -1),
                    'A': M29.SG_W, 'B': M29.PL_W},
    }


def classify(drop):
    if drop >= 0.50:
        return 'writer'
    if drop >= 0.10:
        return 'partial'
    return 'inert'


def main():
    os.makedirs(RES, exist_ok=True)
    rep0 = json.load(open(P4240, encoding='utf-8'))
    cands = rep0['candidates']
    assert len(cands) == 29, f'P4240 ledger drifted: {len(cands)}'
    cand_of = {f: [(c['L'], c['h']) for c in cands if c['family'] == f]
               for f in FAMILIES}
    log(f'ledger loaded: ' +
        json.dumps({f: len(v) for f, v in cand_of.items()}))

    fams = load_fams()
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
    for f in FAMILIES:
        for w in fams[f]['A'] + fams[f]['B']:
            if w not in union:
                union.append(w)
    uid = torch.tensor([tok.encode(w, add_special_tokens=False)[0]
                        for w in union], dtype=torch.long, device='cuda')
    ua = {f: torch.tensor([union.index(w) for w in fams[f]['A']],
                          dtype=torch.long, device='cuda') for f in FAMILIES}
    ub = {f: torch.tensor([union.index(w) for w in fams[f]['B']],
                          dtype=torch.long, device='cuda') for f in FAMILIES}
    Wsm = Wl.index_select(0, uid).double()
    pad = model.tok.pad_token_id

    def forward_gap(fam, ko_map=None):
        """Median label-aligned gap at last pos; ko_map={L: [heads]}."""
        fa = fams[fam]
        rows, ys = fa['texts'], fa['y']
        n = len(rows)
        gaps = []
        with torch.no_grad():
            for st in range(0, n, BATCH):
                chunk = rows[st:st + BATCH]
                nn = len(chunk)
                ids_list = [tok.encode(s, add_special_tokens=False)
                            for s in chunk]
                ids, vb, pos, mask, width = build_batch(
                    ids_list, pad, 'cuda')
                lp = width - 1
                yb = torch.tensor(ys[st:st + nn], dtype=torch.float64,
                                  device='cuda')
                xb = model.decoder.embed_tokens(ids).cuda()
                ang = model.rope(xb, pos)
                for b in range(N_LAYERS):
                    with model.block(b) as layer:
                        q, k, v = model.qkv(layer, xb, ang)
                        z = model.attention(layer, q, k, v, mask)
                        zr = z.reshape(nn, width, -1)
                        if ko_map and b in ko_map:
                            for h in ko_map[b]:
                                zr[:, :, h * HEAD_DIM:(h + 1) * HEAD_DIM] = 0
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

    table, arms = {}, []
    for f in FAMILIES:
        arms.append(('NAT', f, None))
        arms.append(('NAT2', f, None))
        for (L, h) in cand_of[f]:
            arms.append((f'SG_L{L}h{h}', f, {L: [h]}))
        arms.append((f'FULL_{f}', f,
                     {L: [h] for (L, h) in cand_of[f]}))
        rng = np.random.default_rng(SEED)
        for ci in range(2):
            km = {}
            for _ in range(len(cand_of[f])):
                L = int(rng.integers(0, N_LAYERS))
                h = int(rng.integers(0, HEADS))
                km.setdefault(L, [])
                if h not in km[L]:
                    km[L].append(h)
            arms.append((f'RAND{ci}_{f}', f, km))
    arms.append(('HUB_DUAL', 'F_sem', {31: [36], 25: [15]}))
    arms.append(('HUB_DUAL@evt', 'F_evt', {31: [36], 25: [15]}))

    nat_gap = {}
    for name, f, km in arms:
        gap = forward_gap(f, km)
        if name == 'NAT':
            nat_gap['NAT'] = gap
        elif name == 'NAT2':
            nat_gap['NAT2'] = gap
        else:
            nat = nat_gap['NAT']
            drop = (nat - gap) / nat if abs(nat) > 1e-9 else float('nan')
            table[name] = dict(family=f, nat=round(nat, 6),
                               gap=round(gap, 6), drop=round(drop, 4),
                               cls=classify(drop))
            log(f'{name:14s} nat={nat:+.4f} gap={gap:+.4f} '
                f'drop={drop:+.3f} {classify(drop)}')
    log(f'NAT consistency: {nat_gap["NAT"]:.8f} vs {nat_gap["NAT2"]:.8f} '
        f'dev={abs(nat_gap["NAT"] - nat_gap["NAT2"]):.2e}')
    g_c0 = abs(nat_gap['NAT'] - nat_gap['NAT2']) < 1e-9
    rands = [v['drop'] for k, v in table.items() if k.startswith('RAND')]
    g_c2 = bool(rands) and max(abs(r) for r in rands) < G_RAND
    fulls = {f: table[f'FULL_{f}']['drop'] for f in FAMILIES}
    hubs_d = [table['HUB_DUAL']['drop'], table['HUB_DUAL@evt']['drop']]
    if any(d >= 0.50 for d in fulls.values()):
        verdict = 'CLUSTER_KO_WRITER'
    elif any(d >= 0.50 for d in hubs_d):
        verdict = 'HUB_WRITER'
    elif any(d >= 0.10 for d in list(fulls.values()) + hubs_d):
        verdict = 'CLUSTER_KO_PARTIAL'
    else:
        verdict = 'CLUSTER_KO_INERT_ALL'
    rep = dict(phase=4241, model='Qwen3-14B', ledger='p4240',
               n_candidates=29, hubs=HUBS, nat_consistency=bool(g_c0),
               nat_gap=nat_gap['NAT'], g_c2_random_clean=bool(g_c2),
               rand_drops=[round(r, 4) for r in rands],
               full_drops={f: round(d, 4) for f, d in fulls.items()},
               hub_drops=[round(d, 4) for d in hubs_d],
               table=table, verdict=verdict, log_tail=log_lines[-14:])
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    log(f'done verdict={verdict}')
    model.close()


if __name__ == '__main__':
    main()
