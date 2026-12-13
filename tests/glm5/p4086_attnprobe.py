# P4086 注意力路径实体读出探针 —— 三候选 (b) 裁决
# GLM4-9B / p4024_eqsuf 360 句重放 / per-head o_proj 贡献 norm-lens z
# PREREG: tests/glm5/result/p4086_attnprobe/PREREG_v1.md
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4083_lextrack as P83          # noqa: E402  (null/z 机器, 与 P79/P83 同源)
import p4070_entitycirc as P70        # noqa: E402  (load_data/entity_vocab/lmhead)

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4086_attnprobe')
SEED = 4086
BATCH = 24
N_LAYERS = 40
HEADS = 32
HEAD_DIM = 128
N_RAND = 2000
Z_GATE = 2.0          # G-B1 效应量（P4079 口径）
MIN_CELLS = 5         # G-B1 非孤立
RATIO_GATE = 2.0      # G-B2
SIGN_RATE = 0.8       # G-B2 符号检验


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def cos(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


# ---------------- selftest ----------------

def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)

    # trap-D: rmsnorm numeric (rms = sqrt(mean(h^2)) = sqrt(12.5))
    out = P83.rmsnorm(np.array([[3.0, 4.0]]), np.array([1.0, 2.0]), 0.0)
    exp = np.array([[3.0, 4.0]]) / np.sqrt(12.5) * np.array([[1.0, 2.0]])
    assert np.allclose(out, exp), f'trap-D rmsnorm {out} vs {exp}'
    log('trap-D rmsnorm PASS')

    # trap-C: o_proj column-block decomposition identity
    Wo = rng.standard_normal((4096, 4096))
    blocks = Wo.reshape(4096, HEADS, HEAD_DIM)
    zh = rng.standard_normal((7, HEADS, HEAD_DIM))
    full = (Wo @ zh.reshape(7, -1).T).T                      # (7,4096)
    part = np.einsum('ohi,nhi->nho', blocks, zh)             # (7,32,4096)
    assert np.allclose(full, part.sum(axis=1), atol=1e-9), \
        'trap-C sum identity'
    for h in (0, 7, 31):  # per-head block indexing
        ref = (Wo[:, h * HEAD_DIM:(h + 1) * HEAD_DIM]
               @ zh[:, h, :].T).T
        assert np.allclose(ref, part[:, h, :], atol=1e-9), \
            f'trap-C head {h}'
    log('trap-C o_proj block decomposition PASS')

    # trap-B: manual softmax attention vs numpy reference (masked)
    nn, width = 3, 8
    q = rng.standard_normal((nn, HEADS, HEAD_DIM))
    k = rng.standard_normal((nn, HEADS, width, HEAD_DIM))
    mask = np.ones((nn, width), dtype=bool)
    mask[0, :3] = False
    mask[1, 5:] = False
    sc = np.einsum('nhi,nhpi->nhp', q, k) / HEAD_DIM ** 0.5
    sc = np.where(mask[:, None, :], sc, -np.inf)
    sc -= sc.max(axis=-1, keepdims=True)
    e = np.exp(sc)
    probs = e / e.sum(axis=-1, keepdims=True)
    # reference row-wise
    for n in range(nn):
        for h in range(HEADS):
            s = q[n, h] @ k[n, h].T / HEAD_DIM ** 0.5
            s[~mask[n]] = -1e30
            s = s - s.max()
            p = np.exp(s)
            p /= p.sum()
            assert np.allclose(p, probs[n, h], atol=1e-9), \
                f'trap-B probs n={n} h={h}'
    log('trap-B manual softmax attention PASS')

    # trap-A1: P83 recipe identity anchor (Q0 arms, rmsnorm + row-norm)
    st24 = np.load(P70.SRC24 / 'states_all_layers.npy', mmap_mode='r')
    m, idx, e2c, es, classes, ce = P70.load_data()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(P70.TOK_PATH),
                                        trust_remote_code=True)
    wids = P70.entity_vocab(tok, es)
    W32 = P70.load_lmhead()
    Wsets = [np.asarray(wids[e], dtype=int) for e in es]
    R = P83.make_rand_dirs(N_RAND, 4083)
    pct_null = P83.pct_null_precompute(R, W32, Wsets)
    w, eps = P83.load_norm_w()
    for L, key in ((20, 'L20_isa'), (34, 'L34_isa'), (20, 'L20_base')):
        cond = 'ISA' if key.endswith('isa') else 'BASE'
        rows = np.stack([np.asarray(
            st24[L, idx[f'Q0{cond}|{e}']], dtype=np.float64)
            for e in es])
        rows = P83.rmsnorm(rows, w, eps)
        rows /= np.linalg.norm(rows, axis=1, keepdims=True)
        U = (rows @ W32.T).astype(np.float32)
        zs = P83.z_from_U(U, Wsets, pct_null)
        med = float(np.median(zs))
        log(f'trap-A1 {key} L{L} med={med:.3f} vs {P83.Z_ANCH[key]}')
        assert abs(med - P83.Z_ANCH[key]) < P83.ANCH_TOL, \
            f'trap-A1 {key}'

    # trap-E: left-pad entity position extraction
    ids = [9, 9, 7, 42, 43, 44, 8]
    ent_ids = {42, 43, 44}
    vb = [False, False] + [True] * 5
    pos = [p for p in range(len(ids)) if vb[p] and ids[p] in ent_ids]
    assert pos == [3, 4, 5], f'trap-E pos {pos}'
    log('trap-E entity positions PASS')
    log('selftest ALL PASS')


def z_from_row(lg, ids, pct_null, i):
    po = float(np.mean([int((lg < lg[t]).sum()) for t in ids])) / lg.shape[0]
    mu, sd = pct_null[:, i].mean(), pct_null[:, i].std() + 1e-12
    return (po - mu) / sd


# ---------------- GPU capture ----------------

def load_materials():
    m, idx, e2c, es, classes, ce = P70.load_data()
    keys = sorted(m['sentences'].keys())
    sents = [m['sentences'][k] for k in keys]
    ents = [k.split('|')[1] for k in keys]
    assert len(set(ents)) == len(es)
    return keys, sents, ents, es, m


def gpu_capture(sents, ents, wids, W32, pct_null):
    """Forward replay. Returns z_attn (n,40,32), z_mlp (n,40),
    z_res (n,40), mass (n,40,32), states (40,n,4096) fp16."""
    import torch
    from kv_bf_glm9 import Engine
    from p3962_d2_qwen14_cross import build_batch
    t = torch
    model = Engine()
    n = len(sents)
    pad = model.tok.pad_token_id
    Wt = t.from_numpy(np.ascontiguousarray(W32)).cuda()          # (V,4096)
    WtT = Wt.t().contiguous()                                     # (4096,V)
    V = W32.shape[0]
    w_np, eps = P83.load_norm_w()
    wt_w = t.from_numpy(np.ascontiguousarray(w_np)).cuda().double()
    mu_t = t.from_numpy(pct_null.mean(axis=0)).cuda()
    sd_t = t.from_numpy(pct_null.std(axis=0) + 1e-12).cuda()
    es_list = sorted(wids.keys())  # pct_null columns follow sorted es order
    maxlen = max(max(len(wids[e]) for e in es_list), 1)
    cache = {}

    def wids_t_t(ids):
        key = tuple(ids)
        if key not in cache:
            cache[key] = t.tensor(ids, dtype=t.long, device='cuda')
        return cache[key]

    def project_po(rows, ent_per_row, ent_names):
        """rows: (R,4096) cuda fp32 raw residual; ent_per_row: token lists;
        ent_names: entity names per row. Returns z (R,) cuda."""
        zs = []
        for s in range(0, rows.shape[0], 2048):
            hh = rows[s:s + 2048].double()
            rms = t.sqrt((hh * hh).mean(-1, keepdim=True) + eps)
            hh = (hh / rms * wt_w).float()
            hh = hh / hh.norm(dim=1, keepdim=True).clamp(min=1e-12)
            U = hh @ WtT                                            # (r,V)
            Rr = U.shape[0]
            ent = t.full((Rr, maxlen), -1, dtype=t.long, device='cuda')
            for i, ids in enumerate(ent_per_row[s:s + 2048]):
                ent[i, :len(ids)] = wids_t_t(ids)
            valid = (ent >= 0)
            entc = ent.clamp(min=0)
            entlg = U.gather(1, entc)                             # (r,T)
            entlg = entlg.masked_fill(~valid, float('-inf'))
            cnt = (U[:, :, None] < entlg[:, None, :]).sum(1)      # (r,T)
            cnt = cnt.masked_fill(~valid, 0).float()
            po = cnt.sum(1) / valid.sum(1).clamp(min=1) / V
            ei = t.tensor([es_list.index(en)
                           for en in ent_names[s:s + 2048]],
                          dtype=t.long, device='cuda')
            zs.append((po - mu_t[ei]) / sd_t[ei])
        return t.cat(zs)

    # token-id lookup helper moved above project_po
    z_attn = np.zeros((n, N_LAYERS, HEADS), dtype=np.float32)
    z_mlp = np.zeros((n, N_LAYERS), dtype=np.float32)
    z_res = np.zeros((n, N_LAYERS), dtype=np.float32)
    mass = np.zeros((n, N_LAYERS, HEADS), dtype=np.float32)
    states = np.zeros((N_LAYERS, n, 4096), dtype=np.float16)
    done = 0
    t0 = time.time()
    with t.no_grad():
        for st in range(0, n, BATCH):
            chunk = sents[st:st + BATCH]
            nn = len(chunk)
            ids_list = [model.tok.encode(s, add_special_tokens=False)
                        for s in chunk]
            ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
            assert bool(vb[:, width - 1].all()) and bool(
                vb[:, width - 2].all()), 'tail cols not all content'
            r1 = width - 2
            # entity positions per sample (content coords)
            ent_mask = t.zeros((nn, width), dtype=t.bool, device='cuda')
            n_ent = np.zeros(nn, dtype=np.int64)
            for i, idsl in enumerate(ids_list):
                e = ents[st + i]
                et = set(wids[e])
                for p, tid in enumerate(idsl):
                    if tid in et:
                        ent_mask[i, width - len(idsl) + p] = True
                        n_ent[i] += 1
                assert n_ent[i] >= 1, f'no entity token in {chunk[i]}'
            content_len = vb.sum(1).cpu().numpy()
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(N_LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    zh = z[:, r1, :, :].float()                   # (nn,32,128) BSHD
                    Wo = layer.self_attn.o_proj.weight.float()
                    blocks = Wo.view(4096, HEADS, HEAD_DIM)
                    c = t.einsum('ohi,nhi->nho', blocks, zh)      # (nn,32,4096)
                    pp = xb + layer.self_attn.o_proj(
                        z.reshape(nn, width, -1))
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    mo = layer.mlp.down_proj(hh)
                    out = pp + mo
                    xb = out
                    # manual attention probs at r1 (source localization)
                    qh = q[:, :, r1, :].float()
                    kx = k.repeat_interleave(HEADS // k.shape[1], dim=1
                                             ).float()
                    sc = t.einsum('nhi,nhpi->nhp', qh, kx) / HEAD_DIM ** 0.5
                    keep = mask[:, 0, r1, :][:, None, :]
                    sc = sc.masked_fill(~keep, float('-inf'))
                    probs = t.softmax(sc, dim=-1)                 # (nn,32,width)
                    m_h = (probs * ent_mask[:, None, :].float()).sum(-1)
                    mass[st:st + nn, b] = m_h.float().cpu().numpy()
                    # projections
                    rows_c = c.reshape(nn * HEADS, 4096)
                    epr = [wids[ents[st + i]] for i in range(nn)
                           for _ in range(HEADS)]
                    enm = [ents[st + i] for i in range(nn)
                           for _ in range(HEADS)]
                    z_attn[st:st + nn, b] = project_po(
                        rows_c, epr, enm).reshape(nn, HEADS).cpu().numpy()
                    z_mlp[st:st + nn, b] = project_po(
                        mo[range(nn), r1].float(),
                        [wids[ents[st + i]] for i in range(nn)],
                        [ents[st + i] for i in range(nn)]
                    ).cpu().numpy()
                    z_res[st:st + nn, b] = project_po(
                        out[range(nn), r1].float(),
                        [wids[ents[st + i]] for i in range(nn)],
                        [ents[st + i] for i in range(nn)]
                    ).cpu().numpy()
                    states[b, st:st + nn] = out[
                        range(nn), r1].float().cpu().numpy().astype(
                        np.float16)
            done += nn
            log(f'packet {st // BATCH + 1}/{(n + BATCH - 1) // BATCH} '
                f'done={done}/{n} elapsed={time.time() - t0:.0f}s')
    model.close()
    return z_attn, z_mlp, z_res, mass, states


def analyze(z_attn, z_mlp, z_res, mass, ents, n_ent_pos, content_len):
    med = np.median(z_attn, axis=0)                     # (40,32)
    cells = [(L, h) for L in range(N_LAYERS) for h in range(HEADS)
             if med[L, h] >= Z_GATE]
    g_b1 = len(cells) >= MIN_CELLS
    # chance-normalized ratio per sample per cell
    chance = n_ent_pos / content_len                    # (n,)
    ratio = mass / np.maximum(chance[:, None, None], 1e-12)
    loc_info = {}
    if cells:
        rats = []
        for (L, h) in cells:
            r = ratio[:, L, h]
            rats.append((float(np.median(r)),
                         float((r > 1).mean())))
        med_ratio_cell = np.array([x[0] for x in rats])
        sign_rate_cell = np.array([x[1] for x in rats])
        g_b2 = bool(np.median(med_ratio_cell) >= RATIO_GATE and
                    np.median(sign_rate_cell) >= SIGN_RATE)
        loc_info = {'n_cells': len(cells), 'cells': [
            {'L': int(L), 'h': int(h), 'med_z': float(med[L, h]),
             'med_ratio': float(np.median(ratio[:, L, h])),
             'sign_rate': float((ratio[:, L, h] > 1).mean())}
            for (L, h) in cells]}
    else:
        g_b2 = False
    mlp_med = np.median(z_mlp, axis=0)                  # (40,)
    res_med = np.median(z_res, axis=0)
    if g_b1 and g_b2:
        verdict = 'ATTN_CARRIES_LOCALIZED'
    elif g_b1:
        verdict = 'ATTN_CARRIES_UNLOCALIZED'
    elif float(mlp_med.max()) >= Z_GATE:
        verdict = 'NONLOCAL_SYNTH'
    else:
        verdict = 'GATE_FAIL_CONTRADICTION'
    gates = {'G_B1': bool(g_b1), 'G_B2': bool(g_b2),
             'G_B3_mlp_max_med': float(mlp_med.max())}
    return verdict, gates, loc_info, med, mlp_med, res_med


def run_smoke():
    log('smoke begin (72 sentences structural)')
    keys, sents, ents, es, m = load_materials()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(P70.TOK_PATH),
                                        trust_remote_code=True)
    wids = P70.entity_vocab(tok, es)
    W32 = P70.load_lmhead()
    R = P83.make_rand_dirs(N_RAND, 4083)
    pct_null = P83.pct_null_precompute(R, W32, [wids[e] for e in es])
    z_attn, z_mlp, z_res, mass, states = gpu_capture(
        sents[:72], ents[:72], wids, W32, pct_null)
    assert z_attn.shape == (72, N_LAYERS, HEADS)
    assert np.isfinite(z_attn).all() and np.isfinite(z_res).all()
    st24 = np.load(P70.SRC24 / 'states_all_layers.npy', mmap_mode='r')
    cosL = [cos(states[b, :72], st24[b, :72]) for b in (20, 34, 38)]
    log(f'smoke A0 cos archive L20/34/38 = '
        f'{cosL[0]:.6f}/{cosL[1]:.6f}/{cosL[2]:.6f}')
    assert min(cosL) > 0.999, f'smoke archive cos {cosL}'
    log(f"smoke PASS z_res med L34={float(np.median(z_res[:, 34])):.2f} "
        f"z_attn max med={float(np.median(z_attn, axis=0).max()):.2f}")


def run_main():
    log('main begin (360 sentences GPU)')
    keys, sents, ents, es, m = load_materials()
    assert len(sents) == 360
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(P70.TOK_PATH),
                                        trust_remote_code=True)
    wids = P70.entity_vocab(tok, es)
    W32 = P70.load_lmhead()
    log('null precompute (P83 machine, CPU)...')
    t0 = time.time()
    R = P83.make_rand_dirs(N_RAND, 4083)
    pct_null = P83.pct_null_precompute(R, W32, [wids[e] for e in es])
    log(f'null done in {time.time() - t0:.0f}s')
    z_attn, z_mlp, z_res, mass, states = gpu_capture(
        sents, ents, wids, W32, pct_null)
    np.save(os.path.join(RES, 'z_attn.npy'), z_attn)
    np.save(os.path.join(RES, 'z_mlp.npy'), z_mlp)
    np.save(os.path.join(RES, 'z_res.npy'), z_res)
    np.save(os.path.join(RES, 'mass.npy'), mass)
    np.save(os.path.join(RES, 'states_all_layers.npy'), states)
    # A0 archive consistency
    st24 = np.load(P70.SRC24 / 'states_all_layers.npy', mmap_mode='r')
    cosL = {}
    for b in (20, 26, 34, 38):
        cs = [cos(states[b, i], st24[b, i]) for i in range(0, 360, 8)]
        cosL[b] = float(np.median(cs))
        log(f'A0 cos L{b} med={cosL[b]:.6f}')
        assert cosL[b] > 0.999, f'A0 archive cos fail L{b}'
    # trap-A2: GPU z path vs P83 CPU recipe on same states (L34, pooled)
    w_np, epsn = P83.load_norm_w()
    rows34 = np.stack([np.asarray(states[34, i], dtype=np.float64)
                       for i in range(360)])
    rows34 = P83.rmsnorm(rows34, w_np, epsn)
    rows34 /= np.linalg.norm(rows34, axis=1, keepdims=True)
    U34 = (rows34 @ W32.T).astype(np.float32)
    zcpu = []
    for i, k in enumerate(keys):
        e = k.split('|')[1]
        zcpu.append(z_from_row(U34[i], wids[e], pct_null, es.index(e)))
    med_cpu = float(np.median(zcpu))
    med_gpu = float(np.median(z_res[:, 34]))
    log(f'trap-A2 z_res L34 GPU={med_gpu:.3f} CPU-P83={med_cpu:.3f} '
        f'diff={abs(med_gpu - med_cpu):.3f}')
    assert abs(med_gpu - med_cpu) < 0.05, 'trap-A2 path gap'
    r79 = json.loads(open(os.path.join(
        ROOT, 'tests', 'glm5', 'result', 'p4079_llens',
        'report_main.json'), encoding='utf-8').read())
    b34 = r79['band']['34']
    anchor = (b34['z_isa'] + b34['z_base']) / 2
    log(f'trap-A2 pooled med vs P79 arm-med anchor {anchor:.3f}')
    assert abs(med_cpu - anchor) < 0.2, 'trap-A2 P79 anchor (loose)'
    # entity position stats
    ids_all = [tok.encode(s, add_special_tokens=False) for s in sents]
    n_ent = np.array([sum(1 for x in idsl if x in set(wids[ents[i]]))
                      for i, idsl in enumerate(ids_all)])
    clen = np.array([len(x) for x in ids_all])
    verdict, gates, loc_info, med, mlp_med, res_med = analyze(
        z_attn, z_mlp, z_res, mass, ents, n_ent, clen)
    report = {
        'meta': {'phase': 4086, 'model': 'glm4-9b', 'n': 360,
                 'readout': 'r1=width-2', 'z_machine': 'P83 norm-lens'},
        'a0_cos': cosL,
        'trapA2': {'gpu_med_L34': med_gpu, 'cpu_med_L34': med_cpu,
                   'p79_anchor': anchor},
        'gates': gates,
        'loc': loc_info,
        'z_res_med_profile': [round(float(x), 3) for x in res_med],
        'z_mlp_med_profile': [round(float(x), 3) for x in mlp_med],
        'z_attn_med_top10': [
            {'L': int(np.unravel_index(i, med.shape)[0]),
             'h': int(np.unravel_index(i, med.shape)[1]),
             'med_z': round(float(med.ravel()[i]), 3)}
            for i in np.argsort(-med.ravel())[:10]],
        'verdict': verdict,
    }
    json.dump(report, open(os.path.join(RES, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'G-B1={gates["G_B1"]} G-B2={gates["G_B2"]} '
        f'mlp_max={gates["G_B3_mlp_max_med"]:.2f}')
    log(f'VERDICT: {verdict}')


if __name__ == '__main__':
    os.makedirs(RES, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        run_selftest()
    elif a.stage == 'smoke':
        run_smoke()
    else:
        run_main()
