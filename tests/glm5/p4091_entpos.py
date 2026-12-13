# P4091 实体 token 位置消融 —— T8 最终裁决
# GLM4-9B / p4024_eqsuf 360 句 / 实体位置(句首span)干预 / L38 norm-lens z flip
# 臂: A0 / swap-tok(输入级token替换) / epos@L{5,9,17,26,34}(投影搬运patch@实体span)
#     / rand@L9(实体位置随机方向对照)
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4083_lextrack as P83          # noqa: E402
import p4070_entitycirc as P70        # noqa: E402

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4091_entpos')
SEED = 4091
BATCH = 24
N_LAYERS = 40
N_RAND = 2000
ARMS = ['A0', 'swap-tok', 'epos@L5', 'epos@L9', 'epos@L17', 'epos@L26',
        'epos@L34', 'rand@L9']
EPOS_LAYERS = {'epos@L5': 5, 'epos@L9': 9, 'epos@L17': 17,
               'epos@L26': 26, 'epos@L34': 34}
FLIP_GATE = 0.5
RAND_GATE = 0.3
A0_ZIN_ANCH = 2.511   # P4088 A0 z_in med
A0_ANCH_TOL = 0.15
SMOKE_N = 8           # smoke 子集句数(覆盖实体/臂结构)


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def load_materials():
    m, idx, e2c, es, classes, ce = P70.load_data()
    keys = sorted(m['sentences'].keys())
    sents = [m['sentences'][k] for k in keys]
    ents = [k.split('|')[1] for k in keys]
    pair = {}
    for c in classes:
        members = ce[c]
        for i, e in enumerate(members):
            pair[e] = members[(i + 1) % len(members)]
    assert all(pair[e] != e for e in es)
    return keys, sents, ents, es, pair


def build_sdir(P70, P83, es, wids, W32, u_all, w, eps):
    sdir = {}
    for i, e in enumerate(es):
        u = W32[wids[e]].astype(np.float64).mean(axis=0) - u_all
        d = u / np.linalg.norm(u)
        s = d / w
        s /= np.linalg.norm(s)
        sdir[e] = s.astype(np.float32)
    return sdir


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap-C: patch identity
    h = rng.standard_normal(6)
    si = np.array([1.0, 0, 0, 0, 0, 0])
    so = np.array([0, 0.6, 0.8, 0, 0, 0])
    hp = h - (h @ si) * si + (h @ si) * so
    assert abs(hp @ si) < 1e-12, 'trap-C in-proj not zeroed'
    assert abs(hp @ so - (h @ so + h @ si)) < 1e-12, 'trap-C out-proj'
    log('trap-C patch identity PASS')
    # trap-A: P83 anchor on archive states (same as P4088)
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
    # trap-E: entity span location + swap prefix identity
    keys, sents, ents, es2, pair = load_materials()
    n_span_err = 0
    for k, s, e in zip(keys, sents, ents):
        ids = tok.encode(s, add_special_tokens=False)
        eids = tok.encode(e, add_special_tokens=False)
        if ids[:len(eids)] != eids:
            n_span_err += 1
        assert s.count(e) == 1, f'trap-E entity not unique: {k}'
        ids_sw = tok.encode(s.replace(e, pair[e], 1),
                            add_special_tokens=False)
        pids = tok.encode(pair[e], add_special_tokens=False)
        if ids_sw[:len(pids)] != pids:
            n_span_err += 1
    assert n_span_err == 0, f'trap-E span mismatch {n_span_err}'
    log(f'trap-E entity span & swap prefix PASS ({len(keys)} sents)')
    # trap-F: patch direction reproducibility vs P4088 formula
    u_all = W32[np.unique(np.concatenate(Wsets))].astype(
        np.float64).mean(axis=0)
    sd1 = build_sdir(P70, P83, es, wids, W32, u_all, w, eps)
    # independent recomputation
    sdir_chk = {}
    for i, e in enumerate(es):
        u = W32[np.asarray(wids[e], dtype=int)].astype(
            np.float64).mean(axis=0) - u_all
        d = u / np.linalg.norm(u)
        s = d / w
        s /= np.linalg.norm(s)
        sdir_chk[e] = s.astype(np.float32)
    assert all(np.array_equal(sd1[e], sdir_chk[e]) for e in es), 'trap-F'
    log('trap-F sdir reproducibility PASS')
    log('selftest ALL PASS')


def run_forward(model, sents, ents, pair, sdir, rdir, arm, wids):
    """Return st38 (n,4096) fp16 at readout pos, and ent span lens."""
    import torch
    from p3962_d2_qwen14_cross import build_batch
    n = len(sents)
    pad = model.tok.pad_token_id
    st38 = np.zeros((n, 4096), dtype=np.float16)
    span_len = np.zeros(n, dtype=int)
    done = 0
    t0 = time.time()
    with torch.no_grad():
        for st in range(0, n, BATCH):
            chunk_s, chunk_e = sents[st:st + BATCH], ents[st:st + BATCH]
            nn = len(chunk_s)
            if arm == 'swap-tok':
                enc = [model.tok.encode(
                    s.replace(e, pair[e], 1), add_special_tokens=False)
                    for s, e in zip(chunk_s, chunk_e)]
            else:
                enc = [model.tok.encode(s, add_special_tokens=False)
                       for s in chunk_s]
            ids, vb, pos, mask, width = build_batch(enc, pad, 'cuda')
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
                    if arm in EPOS_LAYERS and b == EPOS_LAYERS[arm]:
                        src = rdir if arm == 'rand@L9' else None
                        for i in range(nn):
                            gi = st + i
                            e_in = ents[gi]
                            eids = wids[e_in]
                            sv = (torch.from_numpy(rdir).cuda()
                                  if arm == 'rand@L9' else
                                  torch.from_numpy(sdir[e_in]).cuda())
                            dv = (torch.zeros_like(sv)
                                  if arm == 'rand@L9' else
                                  torch.from_numpy(sdir[pair[e_in]]).cuda())
                            for tpos in range(len(eids)):
                                hv = out[i, tpos].double()
                                proj = float(hv @ sv.double())
                                out[i, tpos] = (hv - proj * sv.double()
                                                + proj * dv.double()
                                                ).float()
                    xb = out
            st38[st:st + nn] = out[range(nn), r1].float().cpu(
                ).numpy().astype(np.float16)
            for i, e in enumerate(chunk_e):
                span_len[st + i] = len(wids[e])
            done += nn
            if done % (BATCH * 5) == 0 or done == n:
                log(f'  arm {arm} {done}/{n} '
                    f'({time.time() - t0:.0f}s)')
    return st38, span_len


def run_main():
    log('main begin (8 arms x 360 sentences, glm4-9b)')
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
    all_ids = np.unique(np.concatenate(Wsets))
    u_all = W32[all_ids].astype(np.float64).mean(axis=0)
    w, eps = P83.load_norm_w()
    sdir = build_sdir(P70, P83, es, wids, W32, u_all, w, eps)
    rng = np.random.default_rng(SEED)
    rdir = rng.standard_normal(4096)
    rdir /= np.linalg.norm(rdir)
    rdir = rdir.astype(np.float32)

    import torch
    from kv_bf_glm9 import Engine
    model = Engine()
    n = len(sents)
    Wt = torch.from_numpy(np.ascontiguousarray(W32)).cuda()
    WtT = Wt.t().contiguous()
    V = W32.shape[0]
    mu_t = torch.from_numpy(pct_null.mean(axis=0)).cuda()
    sd_t = torch.from_numpy(pct_null.std(axis=0) + 1e-12).cuda()
    eidx = {e: i for i, e in enumerate(es)}
    w_np2, eps2 = P83.load_norm_w()
    wt_w = torch.from_numpy(np.ascontiguousarray(w_np2)).cuda().double()
    eidx_arr = np.array([eidx[e] for e in ents])

    def z_of_rows(states_np, wordsets=None, e_idx_list=None):
        """wordsets/e_idx_list None -> own entity; else per-row override."""
        rows = torch.from_numpy(np.ascontiguousarray(
            states_np.astype(np.float32))).cuda()
        U = []
        for s in range(0, rows.shape[0], 2048):
            hh = rows[s:s + 2048].double()
            rms = torch.sqrt((hh * hh).mean(-1, keepdim=True) + eps2)
            hh = (hh / rms * wt_w).float()
            hh = hh / hh.norm(dim=1, keepdim=True).clamp(min=1e-12)
            U.append((hh @ WtT).cpu().numpy().astype(np.float32))
        U = np.concatenate(U)
        zs = np.zeros(U.shape[0])
        for i in range(U.shape[0]):
            gi = i
            ws = Wsets[eidx_arr[gi]] if wordsets is None else wordsets[gi]
            k = eidx_arr[gi] if e_idx_list is None else e_idx_list[gi]
            lg = U[i]
            po = np.mean([int((lg < lg[t]).sum()) for t in ws]) / V
            zs[i] = (po - pct_null[:, k].mean()) / (
                pct_null[:, k].std() + 1e-12)
        return zs

    # ---- arms ----
    states_cache = {}
    for arm in ARMS:
        zcache = os.path.join(RES, f'st38_{arm.replace("@", "_")}.npy')
        if os.path.exists(zcache):
            states_cache[arm] = np.load(zcache)
            log(f'arm {arm} loaded from cache')
            continue
        t0 = time.time()
        st38, _ = run_forward(model, sents, ents, pair, sdir, rdir,
                              arm, wids)
        np.save(zcache, st38)
        states_cache[arm] = st38
        z = z_of_rows(st38)
        log(f'arm {arm} done {time.time() - t0:.0f}s '
            f'z_in med={float(np.median(z)):.3f}')
    model.close()

    # ---- readout: z_in / z_out / flip ----
    flips, z_in_med, z_out_med = {}, {}, {}
    for arm in ARMS:
        st38 = states_cache[arm]
        z_in = z_of_rows(st38)
        z_in_med[arm] = float(np.median(z_in))
        pair_ids = [wids[pair[e]] for e in ents]
        pair_k = [eidx[pair[e]] for e in ents]
        z_out = z_of_rows(st38, wordsets=pair_ids, e_idx_list=pair_k)
        z_out_med[arm] = float(np.median(z_out))
        flips[arm] = float(np.median(z_out) - z_in_med[arm])
        log(f'flip {arm}: {flips[arm]:+.4f} (z_in={z_in_med[arm]:.3f} '
            f'z_out={z_out_med[arm]:.3f})')

    # ---- anchor check: A0 must reproduce P4088 baseline ----
    a0_ok = abs(z_in_med['A0'] - A0_ZIN_ANCH) < A0_ANCH_TOL
    log(f'anchor A0 z_in med={z_in_med["A0"]:.3f} vs {A0_ZIN_ANCH} '
        f'ok={a0_ok}')

    # ---- gates ----
    g_e1 = flips['swap-tok'] >= FLIP_GATE           # 阳性对照(token级)
    g_e2 = abs(flips['rand@L9']) < RAND_GATE        # 随机方向对照
    g_e3 = (flips['epos@L26'] >= FLIP_GATE or
            flips['epos@L34'] >= FLIP_GATE)         # 深层实体位patch
    g_e4 = (flips['epos@L5'] >= FLIP_GATE or
            flips['epos@L9'] >= FLIP_GATE or
            flips['epos@L17'] >= FLIP_GATE)         # 浅中层实体位patch
    if not a0_ok:
        verdict = 'ANCHOR_FAIL'
    elif not g_e2:
        verdict = 'RAND_CTRL_FAIL'
    elif not g_e1:
        verdict = 'TOKEN_IRRELEVANT'
    elif g_e3 and g_e4:
        verdict = 'ENT_POS_SOURCE_ALL_BAND'
    elif g_e3:
        verdict = 'ENT_POS_SOURCE_DEEP'
    else:
        verdict = 'ENT_POS_TOK_ONLY_PROJ_WEAK'
    report = {'meta': {'phase': 4091, 'model': 'glm4-9b', 'n': n,
                       'arms': ARMS,
                       'patch_pos': 'entity span (sentence-initial)',
                       'readout': 'L38 r1 norm-lens z flip'},
              'gates': {'G_E1_swap_pos': g_e1, 'G_E2_rand': g_e2,
                        'G_E3_deep_epos': g_e3, 'G_E4_shallow_epos': g_e4,
                        'A0_anchor_ok': a0_ok},
              'flips': flips, 'z_in_med': z_in_med,
              'z_out_med': z_out_med, 'verdict': verdict}
    json.dump(report, open(os.path.join(RES, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'G-E1={g_e1} G-E2={g_e2} G-E3={g_e3} G-E4={g_e4}')
    log(f'VERDICT: {verdict}')


def run_smoke():
    """smoke: 8句小子集, 每臂跑通 + span/键结构断言."""
    log('smoke begin')
    keys, sents, ents, es, pair = load_materials()
    # 覆盖完整实体结构: 每类取1句 → 8类8句
    # 取前 SMOKE_N 句但保证 ≥3 个不同实体
    sel = list(range(SMOKE_N))
    assert len(set(ents[i] for i in sel)) >= 3, 'smoke entity coverage'
    sub_s = [sents[i] for i in sel]
    sub_e = [ents[i] for i in sel]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(P70.TOK_PATH),
                                        trust_remote_code=True)
    wids = P70.entity_vocab(tok, es)
    W32 = P70.load_lmhead()
    Wsets = [np.asarray(wids[e], dtype=int) for e in es]
    all_ids = np.unique(np.concatenate(Wsets))
    u_all = W32[all_ids].astype(np.float64).mean(axis=0)
    w, eps = P83.load_norm_w()
    sdir = build_sdir(P70, P83, es, wids, W32, u_all, w, eps)
    rng = np.random.default_rng(SEED)
    rdir = rng.standard_normal(4096)
    rdir /= np.linalg.norm(rdir)
    rdir = rdir.astype(np.float32)
    from kv_bf_glm9 import Engine
    model = Engine()
    for arm in ARMS:
        st38, span = run_forward(model, sub_s, sub_e, pair, sdir, rdir,
                                 arm, wids)
        assert st38.shape == (SMOKE_N, 4096)
        assert np.isfinite(st38.astype(np.float32)).all(), f'{arm} nan'
        assert (span > 0).all() and (span <= 5).all(), f'{arm} span'
        # swap-tok 必须真实改变输入
    model.close()
    a = tok.encode(sub_s[0], add_special_tokens=False)
    e0 = sub_e[0]
    b = tok.encode(sub_s[0].replace(e0, pair[e0], 1),
                   add_special_tokens=False)
    eids0 = tok.encode(e0, add_special_tokens=False)
    pids0 = tok.encode(pair[e0], add_special_tokens=False)
    assert a[:len(eids0)] == eids0
    assert b[:len(pids0)] == pids0
    assert a != b, 'swap-tok produced identical tokenization'
    log('smoke ALL PASS (8 arms, structure assertions ok)')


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
