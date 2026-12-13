# P4088 浅层词法换实体 patch —— P4083 三段式因果裁决
# GLM4-9B / p4024_eqsuf 360 句 / 读出位投影搬运 patch / L38 norm-lens z flip
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4083_lextrack as P83          # noqa: E402
import p4070_entitycirc as P70        # noqa: E402

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4088_patchswap')
SEED = 4088
BATCH = 24
N_LAYERS = 40
N_RAND = 2000
ARMS = ['A0', 'patch@L5', 'patch@L9', 'patch@L17', 'patch@L26',
        'patch@L34', 'rand@L9']
PATCH_LAYERS = {'patch@L5': 5, 'patch@L9': 9, 'patch@L17': 17,
                'patch@L26': 26, 'patch@L34': 34}
FLIP_GATE = 0.5
RAND_GATE = 0.3


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap-D
    out = P83.rmsnorm(np.array([[3.0, 4.0]]), np.array([1.0, 2.0]), 0.0)
    exp = np.array([[3.0, 4.0]]) / np.sqrt(12.5) * np.array([[1.0, 2.0]])
    assert np.allclose(out, exp), f'trap-D {out}'
    log('trap-D PASS')
    # trap-B: inversion formula rmsnorm(d/w) proportional to d
    w, eps = P83.load_norm_w()
    d = rng.standard_normal(4096)
    d /= np.linalg.norm(d)
    s = d / w
    rec = P83.rmsnorm(s[None, :], w, eps)[0]
    rec /= np.linalg.norm(rec)
    assert float(rec @ d) > 0.9999, f'trap-B cos {float(rec @ d)}'
    log('trap-B inversion PASS')
    # trap-C: patch identity
    h = rng.standard_normal(6)
    si = np.array([1.0, 0, 0, 0, 0, 0])
    so = np.array([0, 0.6, 0.8, 0, 0, 0])
    hp = h - (h @ si) * si + (h @ si) * so
    assert abs(hp @ si) < 1e-12, 'trap-C in-proj not zeroed'
    assert abs(hp @ so - (h @ so + h @ si)) < 1e-12, 'trap-C out-proj'
    log('trap-C patch identity PASS')
    # trap-A: P83 recipe anchor on archive states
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
    for L, key, cond in ((34, 'L34_isa', 'ISA'), (20, 'L20_base', 'BASE')):
        rows = np.stack([np.asarray(
            st24[L, idx[f'Q0{cond}|{e}']], dtype=np.float64) for e in es])
        rows = P83.rmsnorm(rows, w, eps)
        rows /= np.linalg.norm(rows, axis=1, keepdims=True)
        U = (rows @ W32.T).astype(np.float32)
        zs = P83.z_from_U(U, Wsets, pct_null)
        med = float(np.median(zs))
        log(f'trap-A {key} med={med:.3f} vs {P83.Z_ANCH[key]}')
        assert abs(med - P83.Z_ANCH[key]) < P83.ANCH_TOL, f'trap-A {key}'
    log('selftest ALL PASS')


def load_materials():
    m, idx, e2c, es, classes, ce = P70.load_data()
    keys = sorted(m['sentences'].keys())
    sents = [m['sentences'][k] for k in keys]
    ents = [k.split('|')[1] for k in keys]
    # pair entity: next entity within same class (circular)
    pair = {}
    for c in classes:
        members = ce[c]
        for i, e in enumerate(members):
            pair[e] = members[(i + 1) % len(members)]
    assert all(pair[e] != e for e in es)
    return keys, sents, ents, es, pair


def run_main():
    log('main begin (7 arms x 360 sentences, glm4-9b)')
    keys, sents, ents, es, pair = load_materials()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(P70.TOK_PATH),
                                        trust_remote_code=True)
    wids = P70.entity_vocab(tok, es)
    W32 = P70.load_lmhead()
    Wsets = [np.asarray(wids[e], dtype=int) for e in es]
    log('null precompute...')
    t0 = time.time()
    R = P83.make_rand_dirs(N_RAND, 4083)
    pct_null = P83.pct_null_precompute(R, W32, Wsets)
    log(f'null done {time.time() - t0:.0f}s')
    # directions: u_e in lm_head input space; residual dir = (u_e/w) normed
    all_ids = np.unique(np.concatenate(Wsets))
    u_all = W32[all_ids].astype(np.float64).mean(axis=0)
    w, eps = P83.load_norm_w()
    sdir = {}
    for i, e in enumerate(es):
        u = W32[Wsets[i]].astype(np.float64).mean(axis=0) - u_all
        d = u / np.linalg.norm(u)
        s = d / w
        s /= np.linalg.norm(s)
        sdir[e] = s.astype(np.float32)
    rng = np.random.default_rng(SEED)
    rdir = rng.standard_normal(4096)
    rdir /= np.linalg.norm(rdir)
    rdir = rdir.astype(np.float32)

    import torch
    from kv_bf_glm9 import Engine
    from p3962_d2_qwen14_cross import build_batch
    model = Engine()
    n = len(sents)
    pad = model.tok.pad_token_id
    Wt = torch.from_numpy(np.ascontiguousarray(W32)).cuda()
    WtT = Wt.t().contiguous()
    V = W32.shape[0]
    mu_t = torch.from_numpy(pct_null.mean(axis=0)).cuda()
    sd_t = torch.from_numpy(pct_null.std(axis=0) + 1e-12).cuda()
    eidx = {e: i for i, e in enumerate(es)}
    w_np2, eps2 = P83.load_norm_w()
    wt_w = torch.from_numpy(np.ascontiguousarray(w_np2)).cuda().double()
    maxlen = max(max(len(wids[e]) for e in es), 1)

    def z_of_rows(states_np):
        """states (n,4096) fp16 -> z per row vs own entity set."""
        rows = torch.from_numpy(np.ascontiguousarray(
            states_np.astype(np.float32))).cuda()
        U = []
        for s in range(0, rows.shape[0], 2048):
            hh = rows[s:s + 2048].double()
            rms = torch.sqrt((hh * hh).mean(-1, keepdim=True) + eps2)
            hh = (hh / rms * wt_w).float()
            hh = hh / hh.norm(dim=1, keepdim=True).clamp(min=1e-12)
            U.append((hh @ WtT))
        U = torch.cat(U).cpu().numpy()
        po = np.zeros(U.shape[0])
        for i, e in enumerate(ents_all):
            lg = U[i]
            cnt = 0
            for t in wids[e]:
                cnt += int((lg < lg[t]).sum())
            po[i] = cnt / len(wids[e]) / V
        ei = np.array([eidx[e] for e in ents_all])
        return (po - mu_t.cpu().numpy()[ei]) / sd_t.cpu().numpy()[ei]

    ents_all = ents  # row order == sorted keys
    n_sent = len(sents)
    states_cache = {}
    for arm in ARMS:
        zcache = os.path.join(RES, f'st38_{arm.replace("@", "_")}.npy')
        if os.path.exists(zcache):
            states_cache[arm] = np.load(zcache)
            log(f'arm {arm} loaded from cache')
            continue
        t0 = time.time()
        st38 = np.zeros((n_sent, 4096), dtype=np.float16)
        done = 0
        with torch.no_grad():
            for st in range(0, n_sent, BATCH):
                chunk = sents[st:st + BATCH]
                nn = len(chunk)
                ids_list = [model.tok.encode(s, add_special_tokens=False)
                            for s in chunk]
                ids, vb, pos, mask, width = build_batch(ids_list, pad,
                                                        'cuda')
                assert bool(vb[:, width - 1].all()) and bool(
                    vb[:, width - 2].all()), 'tail cols'
                r1 = width - 2
                xb = model.decoder.embed_tokens(ids).cuda()
                ang = model.rope(xb, pos)
                for b in range(N_LAYERS):
                    with model.block(b) as layer:
                        q, k, v = model.qkv(layer, xb, ang)
                        z = model.attention(layer, q, k, v, mask)
                        pp = xb + layer.self_attn.o_proj(
                            z.reshape(nn, width, -1))
                        h = layer.post_attention_layernorm(pp)
                        hh = model.mlp_hidden(layer, h)
                        out = pp + layer.mlp.down_proj(hh)
                        if arm in PATCH_LAYERS and b == PATCH_LAYERS[arm]:
                            src = rdir if arm == 'rand@L9' else None
                            for i in range(nn):
                                idx_g = st + i
                                e_in = ents[idx_g]
                                sv = (torch.from_numpy(rdir).cuda()
                                      if arm == 'rand@L9' else
                                      torch.from_numpy(
                                          sdir[e_in]).cuda())
                                dv = (torch.zeros_like(sv)
                                      if arm == 'rand@L9' else
                                      torch.from_numpy(
                                          sdir[pair[e_in]]).cuda())
                                hv = out[i, r1].double()
                                proj = float(hv @ sv.double())
                                out[i, r1] = (hv - proj * sv.double()
                                              + proj * dv.double()
                                              ).float()
                        xb = out
                st38[st:st + nn] = out[range(nn), r1].float().cpu(
                    ).numpy().astype(np.float16)
                done += nn
        np.save(zcache, st38)
        states_cache[arm] = st38
        z = z_of_rows(st38)
        log(f'arm {arm} done {time.time() - t0:.0f}s '
            f'z med={float(np.median(z)):.3f}')
    model.close()
    # z_out wordset for pair entities: need z with pair wordset per row
    def z_of_rows_pair(states_np, wordsets, e_idx_list):
        rows = torch.from_numpy(np.ascontiguousarray(
            states_np.astype(np.float32))).cuda()
        zs = []
        for s in range(0, rows.shape[0], 2048):
            hh = rows[s:s + 2048].double()
            rms = torch.sqrt((hh * hh).mean(-1, keepdim=True) + eps2)
            hh = (hh / rms * wt_w).float()
            hh = hh / hh.norm(dim=1, keepdim=True).clamp(min=1e-12)
            U = (hh @ WtT).cpu().numpy()
            for i in range(U.shape[0]):
                gi = s + i
                ids = wordsets[gi]
                lg = U[i]
                po = np.mean([int((lg < lg[t]).sum()) for t in ids]) / V
                k = e_idx_list[gi]
                mu, sd = pct_null[:, k].mean(), pct_null[:, k].std() + 1e-12
                zs.append((po - mu) / sd)
        return np.array(zs)

    def z_of_rows_pair(states_np, wordsets, e_idx_list):
        rows = torch.from_numpy(np.ascontiguousarray(
            states_np.astype(np.float32))).cuda()
        zs = []
        for s in range(0, rows.shape[0], 2048):
            hh = rows[s:s + 2048].double()
            rms = torch.sqrt((hh * hh).mean(-1, keepdim=True) + eps2)
            hh = (hh / rms * wt_w).float()
            hh = hh / hh.norm(dim=1, keepdim=True).clamp(min=1e-12)
            U = (hh @ WtT).cpu().numpy()
            for i in range(U.shape[0]):
                gi = s + i
                ids = wordsets[gi]
                lg = U[i]
                po = np.mean([int((lg < lg[t]).sum()) for t in ids]) / V
                k = e_idx_list[gi]
                mu, sd = pct_null[:, k].mean(), pct_null[:, k].std() + 1e-12
                zs.append((po - mu) / sd)
        return np.array(zs)

    flips = {}
    z_in_med = {}
    for arm in ARMS:
        st38 = states_cache[arm]
        z_in = z_of_rows(st38)
        z_in_med[arm] = float(np.median(z_in))
        pair_ids = [wids[pair[e]] for e in ents]
        pair_k = [eidx[pair[e]] for e in ents]
        z_out = z_of_rows_pair(st38, pair_ids, pair_k)
        flips[arm] = float(np.median(z_out) - z_in_med[arm])
        log(f'flip {arm}: {flips[arm]:+.4f} (z_in med={z_in_med[arm]:.3f} '
            f'z_out med={float(np.median(z_out)):.3f})')
    g_s2 = flips['patch@L34'] >= FLIP_GATE
    g_s3 = abs(flips['rand@L9']) < RAND_GATE
    g_s1 = flips['patch@L5'] >= FLIP_GATE or flips['patch@L9'] >= FLIP_GATE
    g_s4 = flips['patch@L26'] >= FLIP_GATE or flips['patch@L34'] >= FLIP_GATE
    if not g_s2:
        verdict = 'GATE_FAIL_POSITIVE_CONTROL'
    elif g_s1 and g_s4:
        verdict = 'MIXED'
    elif g_s1:
        verdict = 'SHALLOW_CARRIES'
    elif g_s4:
        verdict = 'DEEP_SELF_SUFFICIENT'
    else:
        verdict = 'GATE_FAIL_NO_FLIP'
    report = {'meta': {'phase': 4088, 'model': 'glm4-9b',
                       'n': 360, 'arms': ARMS,
                       'readout': 'L38 r1 norm-lens z flip'},
              'gates': {'G_S2_pos': g_s2, 'G_S3_rand': g_s3,
                        'G_S1_shallow': g_s1, 'G_S4_deep': g_s4},
              'flips': flips,
              'z_in_med': z_in_med,
              'verdict': verdict}
    json.dump(report, open(os.path.join(RES, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'G-S2={g_s2} G-S3={g_s3} G-S1={g_s1} G-S4={g_s4}')
    log(f'VERDICT: {verdict}')


if __name__ == '__main__':
    os.makedirs(RES, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['selftest', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        run_selftest()
    else:
        run_main()
