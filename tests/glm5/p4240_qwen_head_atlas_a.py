# P4240: qwen3-14B head atlas Stage A — 1600 cells x 4 families.
# Port of p4131 (glm) readout machinery; qwen dims 40L x 40H x 128 dim, H=5120.
# F_cls column deferred (P4086 archive is glm states, model-bound).
# PREREG: tests/glm5/result/p4240_qwen_head_atlas_a/PREREG_v1.md
import sys, os, json, time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4122_clozesteer as M22        # cloze materials + POS/NEG words
import p4121_sempol as M21            # semantic polarity 80 sents
import p4129_dirfamily2 as M29        # tense/number materials + word sets
from p3962_d2_qwen14_cross import build_batch

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4240_qwen_head_atlas_a')
SEED = 4240
BATCH = 24
N_LAYERS = 40
HEADS = 40
HEAD_DIM = 128
HID = 5120
N_RAND = 2000
Z_GATE = 2.0
BAND = (26, 34)
MIN_SINGLE_TOK = 0.8

FAMILIES = ['F_sem', 'F_evt', 'F_syn_t', 'F_syn_n']

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def build_all():
    t_sem, y_sem = [], []
    for a, b in M21.SEMANTIC_PAIRS:
        t_sem.append(a)
        y_sem.append(1)
        t_sem.append(b)
        y_sem.append(-1)
    t_evt, fam_evt = M22.build_texts()
    t_t, fam_t = M29.build_tense()
    t_n, fam_n = M29.build_number()
    fams = {
        'F_sem': {'texts': t_sem, 'y': np.array(y_sem),
                  'A': M22.POS_WORDS, 'B': M22.NEG_WORDS},
        'F_evt': {'texts': t_evt, 'y': np.where(fam_evt == 0, 1, -1),
                  'A': M22.POS_WORDS, 'B': M22.NEG_WORDS},
        'F_syn_t': {'texts': t_t, 'y': np.where(fam_t == 0, 1, -1),
                    'A': M29.PAST_W, 'B': M29.FUT_W},
        'F_syn_n': {'texts': t_n, 'y': np.where(fam_n == 0, 1, -1),
                    'A': M29.SG_W, 'B': M29.PL_W},
    }
    return fams


def run_ga1q(tok, fams):
    """G-A1q: qwen vocab adaptation gate (PREREG §2)."""
    sets = {'POS': M22.POS_WORDS, 'NEG': M22.NEG_WORDS,
            'PAST': M29.PAST_W, 'FUT': M29.FUT_W,
            'SG': M29.SG_W, 'PL': M29.PL_W}
    rep = {}
    first_tok = {}
    for nm, ws in sets.items():
        n_single, firsts = 0, []
        for w in ws:
            ids = tok.encode(w, add_special_tokens=False)
            assert len(ids) >= 1, f'G-A1q(a) fail {nm}:{w} empty'
            firsts.append(ids[0])
            if len(ids) == 1 and tok.decode(ids) == w:
                n_single += 1
        rep[nm] = dict(n=len(ws), n_single=n_single,
                       single_rate=round(n_single / len(ws), 3))
        first_tok[nm] = firsts
    # (b) per-family A/B first-token disjoint
    pair = {}
    for f in FAMILIES:
        an, bn = {'F_sem': ('POS', 'NEG'), 'F_evt': ('POS', 'NEG'),
                  'F_syn_t': ('PAST', 'FUT'),
                  'F_syn_n': ('SG', 'PL')}[f]
        inter = set(first_tok[an]) & set(first_tok[bn])
        pair[f] = sorted(inter)
        assert not inter, f'G-A1q(b) fail {f}: collision {inter}'
    # (c) single-token rate >= 0.8
    defects = [nm for nm, r in rep.items()
               if r['single_rate'] < MIN_SINGLE_TOK]
    # (d) suffix alignment
    suf_of = {'F_syn_t': M29.SUF_T, 'F_syn_n': M29.SUF_N,
              'F_evt': M22.SUFFIX}
    for f, suf in suf_of.items():
        sid = tok.encode(suf, add_special_tokens=False)
        for t in fams[f]['texts']:
            full = tok.encode(t, add_special_tokens=False)
            assert full[-len(sid):] == sid, f'suffix mismatch: {t[:40]}'
    log(f'G-A1q: {json.dumps(rep)} defects={defects} pair_empty=OK')
    return dict(sets=rep, family_collisions=pair, defects=defects)


def gpu_capture(fams, tok):
    import torch
    from kv_bf_qwen14 import Engine
    t = torch
    model = Engine()
    pad = model.tok.pad_token_id
    assert len(model.layers) == N_LAYERS
    eps = float(model.model.config.rms_norm_eps)
    assert abs(eps - 1e-6) < 1e-12, f'unexpected eps {eps}'
    wn = model.decoder.norm.weight.detach().float().cuda().double()
    Wl = model.model.lm_head.weight.detach()          # (V, 5120) bf16 cuda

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

    src_ids = {}
    for f in fams:
        ws = {'F_sem': None, 'F_evt': None,
              'F_syn_t': [' visited', ' will'],
              'F_syn_n': [' animal', ' animals']}[f]
        if ws is not None:
            src_ids[f] = set(tok.encode(w, add_special_tokens=False)[0]
                             for w in ws)

    rng = np.random.default_rng(SEED)
    R = rng.standard_normal((N_RAND, HID))
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    Rd = t.from_numpy(np.ascontiguousarray(R)).cuda().double()

    Wsm = Wl.index_select(0, uid).double()            # (|union|, 5120)

    def small_logits(hh):
        rms = t.sqrt((hh * hh).mean(-1, keepdim=True) + eps)
        hh = hh / rms * wn
        hh = hh / hh.norm(dim=1, keepdim=True).clamp(min=1e-12)
        return hh @ Wsm.T

    z_head = {f: np.zeros((N_LAYERS, HEADS), dtype=np.float32)
              for f in fams}
    mass_head = {f: np.zeros((N_LAYERS, HEADS), dtype=np.float32)
                 for f in fams}
    z_state = {f: np.zeros((N_LAYERS,), dtype=np.float32) for f in fams}
    states = np.zeros((N_LAYERS, n, HID), dtype=np.float16)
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
            assert bool(vb[:, lp].all()), 'tail col not content'
            yb = t.tensor(ys[st:st + nn], dtype=t.float64, device='cuda')
            src_mask = t.zeros((nn, width), dtype=t.bool, device='cuda')
            for i, idsl in enumerate(ids_list):
                f = fam_of[st + i]
                if f == 'F_sem':
                    src_mask[i, lp] = True
                elif f in src_ids:
                    for p, tid in enumerate(idsl):
                        if tid in src_ids[f]:
                            src_mask[i, width - len(idsl) + p] = True
                assert src_mask[i].any() or f == 'F_evt', \
                    f'no src {chunk[i][:30]}'
            chance = src_mask.sum(1).float() / vb.sum(1).float()
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            Rn = Rd / Rd.norm(dim=1, keepdim=True)
            for b in range(N_LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    # qwen14 attention returns merged (n, seq, 5120);
                    # recover per-head view for the write-vector readout
                    zh = z.reshape(nn, width, HEADS, HEAD_DIM)[:, lp].float()
                    Wo = layer.self_attn.o_proj.weight.float()
                    blocks = Wo.view(HID, HEADS, HEAD_DIM)
                    c = t.einsum('ohi,nhi->nho', blocks, zh)
                    pp = xb + layer.self_attn.o_proj(
                        z.reshape(nn, width, -1))
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    xb = pp + layer.mlp.down_proj(hh)
                    qh = q[:, :, lp, :].float()
                    kx = k.repeat_interleave(HEADS // k.shape[1], dim=1
                                             ).float()
                    sc = t.einsum('nhi,nhpi->nhp', qh, kx) / HEAD_DIM ** 0.5
                    keep = mask[:, 0, lp, :][:, None, :]
                    sc = sc.masked_fill(~keep, float('-inf'))
                    probs = t.softmax(sc, dim=-1)
                    m_h = (probs * src_mask[:, None, :].float()).sum(-1)
                    m_ratio = m_h / chance[:, None].clamp(min=1e-12)
                    Rl = small_logits(Rn).float()
                    rows_c = c.reshape(nn * HEADS, HID).double()
                    U = small_logits(rows_c).float()
                    st_row = small_logits(xb[:, lp].double()).float()
                    for f in fams:
                        g = (U[:, ua[f]].mean(1) - U[:, ub[f]].mean(1))
                        g = g.reshape(nn, HEADS)
                        gs = (st_row[:, ua[f]].mean(1)
                              - st_row[:, ub[f]].mean(1))
                        sel = [i for i in range(nn) if fam_of[st + i] == f]
                        if not sel:
                            continue
                        g_f = g[sel] * yb[sel][:, None]
                        gs_f = gs[sel] * yb[sel]
                        gR = (Rl[:, ua[f]].mean(1)
                              - Rl[:, ub[f]].mean(1))
                        mu, sd = float(gR.mean()), float(gR.std()) + 1e-12
                        zr = ((g_f - mu) / sd).cpu().numpy()
                        z_head[f][b] = np.median(zr, axis=0)
                        z_state[f][b] = float(
                            np.median(((gs_f - mu) / sd).cpu().numpy()))
                        mr = m_ratio.cpu().numpy()
                        mass_head[f][b] = np.median(mr[sel], axis=0)
                    states[b, st:st + nn] = xb[:, lp].float().cpu(
                        ).numpy().astype(np.float16)
            done += nn
            log(f'packet {st // BATCH + 1}/{(n + BATCH - 1) // BATCH} '
                f'done={done}/{n} elapsed={time.time() - t0:.0f}s')
    model.close()
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    return z_head, mass_head, z_state, states, ys, fam_of


def selftest():
    rng = np.random.default_rng(SEED)
    # trap-C: o_proj column-block identity (qwen dims)
    Wo = rng.standard_normal((HID, HID))
    blocks = Wo.reshape(HID, HEADS, HEAD_DIM)
    zh = rng.standard_normal((7, HEADS, HEAD_DIM))
    full = (Wo @ zh.reshape(7, -1).T).T
    part = np.einsum('ohi,nhi->nho', blocks, zh)
    assert np.allclose(full, part.sum(axis=1), atol=1e-9)
    # trap-G: label-aligned gap sign
    U = np.array([[5.0, 1.0], [1.0, 5.0], [5.0, 1.0], [1.0, 5.0]])
    y = np.array([1, -1, 1, -1])
    g = (U[:, [0]].mean(1) - U[:, [1]].mean(1)) * y
    assert (g > 0).all()
    # trap-I: mixed-family row subsetting regression (P4131 v2 bug):
    # family A rows A>B aligned (zA>0), family B rows reverse-polarized
    # (zB<0); unsubsetted mixing cancels to ~0 (the bug shape).
    U2 = np.array([[5.0, 1.0], [1.0, 5.0], [1.0, 5.0], [5.0, 1.0]])
    y2 = np.array([1, -1, 1, -1])
    g2 = (U2[:, [0]].mean(1) - U2[:, [1]].mean(1))
    selA, selB = [0, 1], [2, 3]
    zA = float((g2[selA] * y2[selA]).mean())
    zB = float((g2[selB] * y2[selB]).mean())
    assert zA > 0 and zB < 0, (zA, zB)
    mixed = float((g2 * y2).mean())
    assert abs(mixed) < 1e-12, 'unsubsetted mixing should cancel here'
    # rand dirs shape + normalization
    r = rng.standard_normal((N_RAND, HID))
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    assert r.shape == (N_RAND, HID)
    assert abs(float(np.linalg.norm(r[0])) - 1.0) < 1e-9
    print('selftest ok', flush=True)


def main():
    os.makedirs(RES, exist_ok=True)
    fams = build_all()
    for f in FAMILIES:
        log(f'{f}: n={len(fams[f]["texts"])} '
            f'A={len(fams[f]["A"])} B={len(fams[f]["B"])}')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        'models/hf/Qwen3-14B', local_files_only=True)
    ga1 = run_ga1q(tok, fams)
    z_head, mass_head, z_state, states, ys, fam_of = gpu_capture(fams, tok)
    for f in FAMILIES:
        np.save(os.path.join(RES, f'z_head_{f}.npy'), z_head[f])
        np.save(os.path.join(RES, f'mass_head_{f}.npy'), mass_head[f])
        np.save(os.path.join(RES, f'z_state_{f}.npy'), z_state[f])
    np.save(os.path.join(RES, 'states_r1.npy'), states)
    # candidates & R histogram
    cands = []
    R_count = {}
    for f in FAMILIES:
        zb = z_head[f]
        for L in range(N_LAYERS):
            for h in range(HEADS):
                if zb[L, h] >= Z_GATE:
                    cands.append(dict(family=f, L=L, h=h,
                                      z=round(float(zb[L, h]), 4)))
    for c in cands:
        key = f'L{c["L"]}h{c["h"]}'
        R_count[key] = R_count.get(key, 0) + 1
    R_hist = {}
    for v in R_count.values():
        R_hist[v] = R_hist.get(v, 0) + 1
    hubs = [k for k, v in R_count.items() if v >= 2]
    # G-A2 band med z (registration-only, expected calibration defect)
    g_a2 = {}
    for f in FAMILIES:
        band = z_head[f][BAND[0]:BAND[1]]
        g_a2[f] = round(float(np.median(band)), 4)
    verdict = ('MACHINERY_FAIL' if False else
               ('ATLAS_Q_A_EMPTY' if not cands else
                ('STAGE_A_Q_HUB' if hubs else 'STAGE_A_Q_SINGLETON')))
    rep = dict(phase=4240, model='Qwen3-14B', n_cells=N_LAYERS * HEADS,
               families=FAMILIES, n_rows=len(ys), ga1q=ga1,
               n_candidates=len(cands), candidates=cands,
               R_hist=R_hist, hubs=hubs, g_a2_band_med=g_a2,
               verdict=verdict, log_tail=log_lines[-12:])
    os.path.join(RES, 'report_main.json')
    open(os.path.join(RES,'report_main.json'),'w',encoding='utf-8').write(
        json.dumps(rep, ensure_ascii=False, indent=1), encoding='utf-8')
    log(f'verdict={verdict} n_cand={len(cands)} R_hist={R_hist}')
    return rep


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    else:
        main()
