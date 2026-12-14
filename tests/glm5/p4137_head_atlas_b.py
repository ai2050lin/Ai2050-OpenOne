"""P4137 head-atlas Stage B: holdout reproduction + gap-z recalibration.

Prereg: tests/glm5/result/p4137_head_atlas_b/PREREG_v1.md
Inputs: head_atlas_v0.json (13 candidates), P4131 pipeline (capture recipe).
New holdout materials for all 5 families (new sentence instances, same probe
vocab). Saves per-row head gaps for offline label-permutation nulls.
Model: glm4-9b (atlas line), GPU serial discipline.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.getcwd(), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4083_lextrack as P83          # rmsnorm / make_rand_dirs / load_norm_w
import p4070_entitycirc as P70        # glm lm_head loader
import p4129_dirfamily2 as M29        # tense/number probe vocab

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4137_head_atlas_b')
ATLAS = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4134_ledger_merge',
                     'head_atlas_v0.json')
N_LAYERS = 40
HEADS = 32
HEAD_DIM = 128
BATCH = 32
N_RAND = 2000
SEED = 4137
N_PERM = 200

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


ANIMALS = [' dog', ' cat', ' horse', ' lion', ' rabbit', ' wolf', ' bear',
           ' pig', ' goat', ' cow', ' duck', ' mouse', ' rat', ' frog',
           ' panda', ' monkey', ' seal', ' spider', ' turtle', ' dolphin']
FOODS = [' apple', ' grape', ' banana', ' orange', ' berry', ' onion',
         ' carrot', ' potato', ' tomato', ' pepper', ' bean', ' pea',
         ' cucumber', ' pumpkin', ' cabbage', ' olive', ' plum', ' pear',
         ' lemon', ' mango']
ADJ_POS = [' clean', ' safe', ' quiet', ' bright', ' smooth', ' sturdy',
           ' fresh', ' tidy', ' warm', ' cheap']
ADJ_NEG = [' dirty', ' dangerous', ' noisy', ' dark', ' rough', ' fragile',
           ' stale', ' messy', ' cold', ' costly']


def build_holdout():
    """New sentence instances (P4086/P4129/P4122/P4121 frames not reused)."""
    fams = {}
    # F_cls: new frame, animal vs food nouns (20 A + 20 B rows)
    texts, ys = [], []
    places = ['the shed', 'the yard', 'the barn', 'the field']
    for i, (a, b) in enumerate(zip(ANIMALS, FOODS)):
        plc = places[i % 4]
        texts.append(f'In {plc}, the{a} was quiet.')
        ys.append(1)
        texts.append(f'In {plc}, the{b} was quiet.')
        ys.append(-1)
    fams['F_cls'] = {'texts': texts, 'y': ys, 'A': ANIMALS, 'B': FOODS}
    # F_sem: property-adjective polarity, new frame (10 pairs x 2)
    texts, ys = [], []
    for i, (a, b) in enumerate(zip(ADJ_POS, ADJ_NEG)):
        texts.append(f'The crate felt{a} near the shed.')
        ys.append(1)
        texts.append(f'The crate felt{b} near the shed.')
        ys.append(-1)
    fams['F_sem'] = {'texts': texts, 'y': ys, 'A': ADJ_POS, 'B': ADJ_NEG}
    # F_evt: event valence, new frame + new probe pair (well/badly)
    texts, ys = [], []
    nouns = [' crate', ' barrel', ' basket', ' bottle', ' bucket', ' candle',
             ' lantern', ' helmet', ' anchor', ' saddle']
    for i, n in enumerate(nouns):
        texts.append(f'She handled the{n} well.')
        ys.append(1)
        texts.append(f'She handled the{n} badly.')
        ys.append(-1)
    fams['F_evt'] = {'texts': texts, 'y': ys, 'A': [' well'],
                     'B': [' badly']}
    # F_syn_t: tense contrast, new frame (probe = P4129 vocab)
    texts, ys = [], []
    for i, n in enumerate(ANIMALS[:10] + FOODS[:10]):
        plc = ['the shed', 'the yard', 'the barn', 'the field'][i % 4]
        texts.append(f'The{n} rested in {plc}.')
        ys.append(1)
        texts.append(f'The{n} will rest in {plc}.')
        ys.append(-1)
    fams['F_syn_t'] = {'texts': texts, 'y': ys, 'A': M29.PAST_W,
                       'B': M29.FUT_W}
    # F_syn_n: number contrast, new frame
    sg = [w.strip() for w in ANIMALS[:10] + FOODS[:10]]
    plmap = {'mouse': 'mice', 'wolf': 'wolves', 'goose': 'geese'}
    texts, ys = [], []
    for i, n in enumerate(sg):
        npl = plmap.get(n, n + 's')
        plc = ['the shed', 'the yard', 'the barn', 'the field'][i % 4]
        texts.append(f'The {n} rested in {plc}.')
        ys.append(1)
        texts.append(f'The {npl} rested in {plc}.')
        ys.append(-1)
    fams['F_syn_n'] = {'texts': texts, 'y': ys, 'A': M29.SG_W,
                       'B': M29.PL_W}
    return fams


def gpu_capture_holdout(fams, tok):
    """P4131 recipe; additionally saves per-row per-head gaps per family."""
    import torch
    from kv_bf_glm9 import Engine
    from p3962_d2_qwen14_cross import build_batch
    t = torch
    model = Engine()
    pad = model.tok.pad_token_id
    union = []
    for f in fams:
        for w in fams[f]['A'] + fams[f]['B']:
            if w not in union:
                union.append(w)
    uid = t.tensor([tok.encode(w, add_special_tokens=False)[0]
                    for w in union], dtype=t.long, device='cuda')
    ua = {f: t.tensor([union.index(w) for w in fams[f]['A']],
                      dtype=t.long, device='cuda') for f in fams}
    ub = {f: t.tensor([union.index(w) for w in fams[f]['B']],
                      dtype=t.long, device='cuda') for f in fams}
    rows, ys, fam_of = [], [], []
    for f in fams:
        for txt, y in zip(fams[f]['texts'], fams[f]['y']):
            rows.append(txt)
            ys.append(y)
            fam_of.append(f)
    ys = np.array(ys)
    n = len(rows)
    R = P83.make_rand_dirs(N_RAND, SEED)
    w_np, eps = P83.load_norm_w()
    W32 = P70.load_lmhead()
    Wt = t.from_numpy(np.ascontiguousarray(W32)).cuda().double()
    wt_w = t.from_numpy(np.ascontiguousarray(w_np)).cuda().double()
    Wsm = Wt.index_select(0, uid).double()
    Rd = t.from_numpy(np.ascontiguousarray(R)).cuda().double()

    def small_logits(hh):
        rms = t.sqrt((hh * hh).mean(-1, keepdim=True) + eps)
        hh = hh / rms * wt_w
        hh = hh / hh.norm(dim=1, keepdim=True).clamp(min=1e-12)
        return hh @ Wsm.T

    z_head = {f: np.zeros((N_LAYERS, HEADS), dtype=np.float32)
              for f in fams}
    gap_rows = {f: np.zeros((N_LAYERS, len(fams[f]['texts']), HEADS),
                            dtype=np.float32) for f in fams}
    row_index = {f: [i for i in range(n) if fam_of[i] == f] for f in fams}
    done = 0
    t0 = time.time()
    with t.no_grad():
        for st in range(0, n, BATCH):
            chunk = rows[st:st + BATCH]
            nn = len(chunk)
            ids_list = [tok.encode(s, add_special_tokens=False)
                        for s in chunk]
            ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
            lp = width - 1
            assert bool(vb[:, lp].all())
            yb = t.tensor(ys[st:st + nn], dtype=t.float64, device='cuda')
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            Rn = Rd / Rd.norm(dim=1, keepdim=True)
            for b in range(N_LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    zh = z[:, lp, :, :].float()
                    Wo = layer.self_attn.o_proj.weight.float()
                    blocks = Wo.view(4096, HEADS, HEAD_DIM)
                    c = t.einsum('ohi,nhi->nho', blocks, zh)
                    pp = xb + layer.self_attn.o_proj(
                        z.reshape(nn, width, -1))
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    mo = layer.mlp.down_proj(hh)
                    xb = pp + mo
                    Rl = small_logits(Rn).float()
                    rows_c = c.reshape(nn * HEADS, 4096).double()
                    U = small_logits(rows_c).float()
                    st_row = small_logits(
                        xb[:, lp].double()).float()
                    for f in fams:
                        g = (U[:, ua[f]].mean(1) - U[:, ub[f]].mean(1))
                        g = g.reshape(nn, HEADS)
                        sel = [i for i in range(nn) if fam_of[st + i] == f]
                        if not sel:
                            continue
                        g_f = g[sel] * yb[sel][:, None]
                        gR = (Rl[:, ua[f]].mean(1)
                              - Rl[:, ub[f]].mean(1))
                        mu, sd = float(gR.mean()), float(gR.std()) + 1e-12
                        zr = ((g_f - mu) / sd).cpu().numpy()
                        z_head[f][b] = np.median(zr, axis=0)
                        for k, i_abs in enumerate(sel):
                            gap_rows[f][b, row_index[f].index(st + i_abs)] \
                                = zr[k]
            done += nn
            log(f'packet {st // BATCH + 1}/{(n + BATCH - 1) // BATCH} '
                f'done={done}/{n} elapsed={time.time() - t0:.0f}s')
    model.close()
    return z_head, gap_rows


def perm_null_from_rows(zr_rows, n_perm=N_PERM, seed=SEED):
    """zr_rows (layers, n, 32): label-flip permutation null per (layer,head).
    y labels alternate (+1,-1) by construction; flip a random half per row."""
    rng = np.random.RandomState(seed)
    L, n, H = zr_rows.shape
    flips = rng.rand(n_perm, n) < 0.5
    # y = +1 for even rows, -1 for odd (build order); flipping y flips z sign
    base_sign = np.array([1 if i % 2 == 0 else -1 for i in range(n)])
    nulls = np.zeros((n_perm, L, H), dtype=np.float32)
    for it in range(n_perm):
        s = base_sign * np.where(flips[it], -1, 1)
        nulls[it] = np.median(zr_rows * s[:, None], axis=1)
    return nulls


def run_main():
    t0 = time.time()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        str(P70.TOK_PATH), trust_remote_code=True)
    fams = build_holdout()
    n_tot = sum(len(fams[f]['texts']) for f in fams)
    log(f'holdout sentences: {n_tot} '
        + ' '.join(f'{f}={len(fams[f]["texts"])}' for f in fams))
    z_head, gap_rows = gpu_capture_holdout(fams, tok)
    log(f'capture done {time.time() - t0:.0f}s')
    for f in fams:
        np.save(os.path.join(RES, f'z_holdout_{f}.npy'), z_head[f])
        np.save(os.path.join(RES, f'gaprows_{f}.npy'), gap_rows[f])
    # candidates from atlas
    atlas = json.load(open(ATLAS, encoding='utf-8'))
    cands = []
    for s in atlas['ledger']['seeds']:
        cands.append({'cell': s['cell'], 'family': s['family'],
                      'z_stageA': s['z']})
    for cell, v in atlas['ledger']['new_candidates'].items():
        cands.append({'cell': cell,
                      'family': v['families_hit'][0],
                      'z_stageA': v['z'][v['families_hit'][0]]})
    log(f'candidates: {len(cands)}')

    # empirical null calibration (per family): q99.9 of permutation z
    calib = {}
    for f in fams:
        nulls = perm_null_from_rows(gap_rows[f])
        q999 = float(np.quantile(np.abs(nulls), 0.999))
        q95 = float(np.quantile(np.abs(nulls), 0.95))
        calib[f] = {'q999': q999, 'q95': q95}
        log(f'calib {f}: q999={q999:.3f} q95={q95:.3f}')
    # gates
    results = []
    for c in cands:
        m = c['cell']                          # 'L{L}h{h}'
        L = int(m[1:m.index('h')]) - 1         # 1-based L -> row index
        h = int(m[m.index('h') + 1:])
        f_own = c['family']
        z_own = float(z_head[f_own][L, h])
        others = {f: float(z_head[f][L, h]) for f in fams if f != f_own}
        g_b1 = bool(z_own >= 2.0)
        g_b2 = bool(g_b1 and all(abs(v) < 1.5 for v in others.values()))
        results.append({'cell': c['cell'], 'family': f_own,
                        'z_stageA': c['z_stageA'], 'z_holdout_own': z_own,
                        'z_holdout_others': others,
                        'G_B1_repro': g_b1, 'G_B2_single': g_b2})
    for r in results:
        log(f"{r['cell']} [{r['family']}] stageA={r['z_stageA']:.2f} "
            f"holdout={r['z_holdout_own']:.2f} "
            f"others={max(abs(v) for v in r['z_holdout_others'].values()):.2f} "
            f"B1={r['G_B1_repro']} B2={r['G_B2_single']}")
    n_b1 = sum(r['G_B1_repro'] for r in results)
    n_b2 = sum(r['G_B2_single'] for r in results)
    verdict = ('STAGE_B_REPRODUCED' if n_b1 == len(results)
               else 'STAGE_B_PARTIAL' if n_b1 >= len(results) * 0.7
               else 'STAGE_B_FAIL')
    report = {'phase': 4137, 'n_candidates': len(cands),
              'n_B1': n_b1, 'n_B2': n_b2, 'calibration': calib,
              'results': results, 'verdict': verdict,
              'holdout_n': n_tot, 'elapsed_s': time.time() - t0}
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as f2:
        json.dump(report, f2, ensure_ascii=False, indent=1)
    log(f'G-B1 repro: {n_b1}/{len(results)}  G-B2 single: {n_b2}/{len(results)}')
    log(f'VERDICT: {verdict}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='main',
                    choices=['main'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    run_main()
    with open(os.path.join(RES, 'run_log.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(log_lines))


if __name__ == '__main__':
    main()
