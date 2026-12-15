# P4255 T8 因果链移植 qwen/gemma —— swap-tok / rpos / epos 三链臂
# P4088(读出位投影搬运 patch) + P4091(swap-tok/实体位 patch) 装置移植到
# qwen3-14B / gemma3-4b；判「重建自足」因果链是否 GLM 特有。
# z 口径 = P4110 (rmsnorm->rowL2->own lm_head, null seed 4110)；
# G-A1 锚 = P4110 冻结 curve_z 复现。禁 P70.TOK_PATH (P4254 教训)。
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4110_vocabfix as P4110       # noqa: E402  (head loaders + z pipeline)
import p4070_entitycirc as P70       # noqa: E402  (materials + entity_vocab)

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4255_t8_port')
SEED = 4255
NULL_SEED = 4110                     # 与 P4110 null 同源 (G-A1 管线同一性)
N_RAND = 2000
BATCH = 24
# model_key -> (engine module, head loader, tok path, n_layers)
MODELS = [
    ('qwen', 'kv_bf_qwen14', P4110.load_head_qwen, P4110.TOK_QWEN, 40),
    ('gemma', 'kv_bf_gemma3', P4110.load_head_gemma, P4110.TOK_GEMMA, 34),
]
AUDIT_L = {'qwen': [26, 38, 39], 'gemma': [26, 33]}
ANCHOR_TOL = 0.05
G_M0 = 1.0
RAND_GATE = 0.1
SWAP_GATE = 0.3
RPOS_GATE = 0.5
EPOS_GATE = 0.3
MIN_SENTS = 330                      # trap-D 排除后下限
SMOKE_N = 8
SMOKE_ENT_MIN = 3


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def arms_of(n_layers):
    RL = n_layers - 2
    LR4 = RL - 4
    return ['A0', 'swap-tok',
            'rpos@L5', 'rpos@L9', 'rpos@L17', 'rpos@L26', f'rpos@L{LR4}',
            'epos@L26', f'epos@L{LR4}', 'rand@L9'], RL, LR4


def verdict_of(d):
    """d = dict of Delta values. Pure function (trap-F table test)."""
    g_e2 = abs(d['rand@L9']) < RAND_GATE
    g_e1 = d['swap-tok'] >= SWAP_GATE
    g_p1 = d[f'rpos@L{d["_LR4"]}'] >= RPOS_GATE
    g_x1 = (abs(d[f'epos@L26']) < EPOS_GATE and
            abs(d[f'epos@L{d["_LR4"]}']) < EPOS_GATE)
    gates = {'G_E2_rand': g_e2, 'G_E1_swap': g_e1, 'G_P1_rpos_deep': g_p1,
             'G_X1_epos_inert': g_x1}
    if not g_e2:
        v = 'RAND_CTRL_FAIL'
    elif not g_e1:
        v = 'SWAP_WEAK_PORT'
    elif g_p1 and g_x1:
        v = 'CHAIN_REPLICATED'
    elif g_p1:
        v = 'CHAIN_EPOS_ACTIVE'
    else:
        v = 'REBUILD_FAIL_GLM_ONLY'
    return v, gates


def build_espan(tok, es):
    """Full span token count per entity (may exceed sorted-set wids)."""
    return {e: len(tok.encode(e, add_special_tokens=False)) for e in es}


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


def build_sdir(W, nw, wids, Wsets, es):
    all_ids = np.unique(np.concatenate(Wsets))
    u_all = W[all_ids].astype(np.float64).mean(axis=0)
    sdir = {}
    for i, e in enumerate(es):
        u = W[Wsets[i]].astype(np.float64).mean(axis=0) - u_all
        d = u / np.linalg.norm(u)
        s = d / nw
        s /= np.linalg.norm(s)
        sdir[e] = s.astype(np.float32)
    return sdir


def null_cache_path(mk):
    return os.path.join(RES, f'null_{mk}.npz')


def get_null(mk, W, elists):
    p = null_cache_path(mk)
    if os.path.exists(p):
        z = np.load(p)
        return z['mu'], z['sd']
    mu, sd = P4110.null_precompute(W, elists, NULL_SEED)
    np.savez(p, mu=mu, sd=sd)
    return mu, sd


def z_rows(U, tgt_sets, k_idx, mu, sd):
    """U (n,V) f32; tgt_sets: per-row word id list; k_idx: entity index."""
    V = U.shape[1]
    n = U.shape[0]
    po = np.empty(n, dtype=np.float64)
    for i in range(n):
        lg = U[i]
        ids = tgt_sets[i]
        cnt = 0
        for t in ids:
            cnt += int(np.count_nonzero(lg < lg[t]))
        po[i] = cnt / len(ids) / V
    mu_r = mu[k_idx]
    sd_r = sd[k_idx]
    return (po - mu_r) / sd_r


def rmsn_rows(h, nw, eps):
    h = np.asarray(h, dtype=np.float64)
    rms = np.sqrt((h * h).mean(axis=-1, keepdims=True) + eps)
    hn = h / rms * nw
    hn /= np.maximum(np.linalg.norm(hn, axis=1, keepdims=True), 1e-12)
    return hn.astype(np.float32)


def forward_arm(m, sents, ents, pair, sdir, rdir, wids, arm, n_layers,
                p_layer=None, log_prefix='', espan=None):
    """One arm forward; capture r1 states all layers. (L, n, d) f32."""
    import torch
    from p3962_d2_qwen14_cross import build_batch
    t = m.t
    n = len(sents)
    d = m.decoder.embed_tokens.weight.shape[1]
    st = np.zeros((n_layers, n, d), dtype=np.float32)
    r1_of = None
    done = 0
    t0 = time.time()
    patch_at = None
    if arm.startswith('rpos@') or arm.startswith('epos@'):
        patch_at = int(arm.split('@L')[1])
    elif arm == 'rand@L9':
        patch_at = 9
    with t.no_grad():
        for st_ in range(0, n, BATCH):
            chunk_s = sents[st_:st_ + BATCH]
            chunk_e = ents[st_:st_ + BATCH]
            nn = len(chunk_s)
            if arm == 'swap-tok':
                enc = [m.tok.encode(
                    s.replace(e, pair[e], 1), add_special_tokens=False)
                    for s, e in zip(chunk_s, chunk_e)]
            else:
                enc = [m.tok.encode(s, add_special_tokens=False)
                       for s in chunk_s]
            ids, vb, pos, mask, width = build_batch(
                enc, m.tok.pad_token_id, 'cuda')
            r1 = width - 2
            assert bool(vb[:, r1].all()), 'r1 col pad hit'
            r1_of = r1
            xb = m.decoder.embed_tokens(ids).cuda()
            ang = m.rope(xb, pos)
            for b in range(n_layers):
                with m.block(b) as layer:
                    q, k, v = m.qkv(layer, xb, ang)
                    z = m.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    if hasattr(layer, 'pre_feedforward_layernorm'):
                        a = layer.post_attention_layernorm(
                            layer.self_attn.o_proj(z))
                        pp = xb + a
                        h = layer.pre_feedforward_layernorm(pp)
                        hh = m.mlp_hidden(layer, h)
                        out = pp + layer.post_feedforward_layernorm(
                            layer.mlp.down_proj(hh))
                    else:
                        pp = xb + layer.self_attn.o_proj(z)
                        h = layer.post_attention_layernorm(pp)
                        hh = m.mlp_hidden(layer, h)
                        out = pp + layer.mlp.down_proj(hh)
                if patch_at is not None and b == patch_at:
                    for i in range(nn):
                        e_in = chunk_e[i]
                        if arm.startswith('rpos@') or arm == 'rand@L9':
                            cols = [r1]
                        else:                      # epos
                            Li = len(enc[i])
                            ke = espan[e_in] if espan else len(wids[e_in])
                            cols = [width - Li + p for p in range(ke)]
                        if arm == 'rand@L9':
                            sv = torch.from_numpy(rdir).cuda()
                            dv = torch.zeros_like(sv)
                        else:
                            sv = torch.from_numpy(
                                np.ascontiguousarray(sdir[e_in])).cuda()
                            dv = torch.from_numpy(
                                np.ascontiguousarray(
                                    sdir[pair[e_in]])).cuda()
                        for c in cols:
                            hv = out[i, c].double()
                            proj = float(hv @ sv.double())
                            out[i, c] = (hv - proj * sv.double()
                                         + proj * dv.double()).float()
                xb = out
                st[b, st_:st_ + nn] = xb[
                    np.arange(nn), [r1] * nn].float().cpu().numpy()
            done += nn
            if done % (BATCH * 6) == 0 or done == n:
                log(f'  {log_prefix}arm {arm} {done}/{n} '
                    f'({time.time() - t0:.0f}s)')
    assert st.dtype == np.float32
    return st, r1_of


def analyze_model(mk, W, nw, eps, wids, es, ents, pair, n_layers, sents):
    """z curves + flips for all cached arms of one model. CPU."""
    ARMS, RL, LR4 = arms_of(n_layers)
    Wsets = [np.asarray(wids[e], dtype=int) for e in es]
    elists = [list(map(int, wids[e])) for e in es]
    mu, sd = get_null(mk, W, elists)
    eidx = {e: i for i, e in enumerate(es)}
    k_own = np.array([eidx[e] for e in ents])
    k_pair = np.array([eidx[pair[e]] for e in ents])
    tgt_own = [wids[e] for e in ents]
    tgt_pair = [wids[pair[e]] for e in ents]
    flips = {}
    z_in_med = {}
    z_out_med = {}
    curves = {}
    for arm in ARMS:
        stp = os.path.join(RES, f'st_{mk}_{arm.replace("@", "_")}.npy')
        assert os.path.exists(stp), f'missing states {stp}'
        st = np.load(stp, mmap_mode='r')
        zc_in = np.zeros(n_layers)
        zc_out = np.zeros(n_layers)
        for L in range(n_layers):
            hn = rmsn_rows(np.asarray(st[L]), nw, eps)
            U = (hn @ W.T).astype(np.float32)
            zi = z_rows(U, tgt_own, k_own, mu, sd)
            zo = z_rows(U, tgt_pair, k_pair, mu, sd)
            zc_in[L] = float(np.median(zi))
            zc_out[L] = float(np.median(zo))
            del U
        flips[arm] = float(zc_out[RL] - zc_in[RL])
        z_in_med[arm] = float(zc_in[RL])
        z_out_med[arm] = float(zc_out[RL])
        curves[arm] = {'z_in': [float(x) for x in zc_in],
                       'z_out': [float(x) for x in zc_out]}
        log(f'flip {mk} {arm}: {flips[arm]:+.4f} '
            f'(z_in={z_in_med[arm]:.3f} z_out={z_out_med[arm]:.3f})')
    return flips, z_in_med, z_out_med, curves, RL, LR4


def trap_c(mk, W, nw, eps, elists, mu, sd):
    """G-A1: recompute P4110 curve_z on frozen p4023 states."""
    st_path = P4110.ST_QWEN if mk == 'qwen' else P4110.ST_GEMMA
    import p4084_qwrite as P84
    m84, keys, idx, e2c, c2g, classes, ce, _st = P84.load_material()
    ents_all = sorted({k.split('|')[1] for k in keys})
    ent_of_sent = [ents_all.index(k.split('|')[1]) for k in keys]
    st = np.load(st_path, mmap_mode='r')
    rep = json.load(open(os.path.join(ROOT, 'tests', 'glm5', 'result',
                                      'p4110_vocabfix', 'report_main.json'),
                         encoding='utf-8'))
    spec = {'qwen': 'qwen14', 'gemma': 'gemma4'}[mk]
    devs = {}
    for L in AUDIT_L[mk]:
        hn = rmsn_rows(np.asarray(st[L]), nw, eps)
        U = (hn @ W.T).astype(np.float32)
        rk = P4110.rank_of(U)
        Pm = P4110.pct_matrix(rk, U.shape[1], elists)
        z = P4110.z_curve(rk, U.shape[1], elists, ent_of_sent, mu, sd)
        fz = rep[spec]['curve_z'][str(L)]
        devs[L] = abs(z - fz)
        log(f'trap-C {mk} L{L}: recomputed={z:.4f} frozen={fz:.4f} '
            f'dev={devs[L]:.4f}')
        del U, rk, Pm
    ok = max(devs.values()) <= ANCHOR_TOL
    return ok, devs


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap-A: synthetic z pipeline (real > null, null ~ 0)
    V, H, n_e, n_per = 512, 64, 4, 4
    Wt_ = rng.standard_normal((V, H)).astype(np.float32)
    nw_ = np.ones(H)
    elists_ = [sorted(rng.choice(V, 3, replace=False).tolist())
               for _ in range(n_e)]
    ent_dirs = [Wt_[ids].mean(axis=0)
                / np.linalg.norm(Wt_[ids].mean(axis=0)) for ids in elists_]
    n = n_e * n_per
    D = np.stack([ent_dirs[i // n_per] + rng.standard_normal(H) * 0.3
                  for i in range(n)])
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    mu_, sd_ = P4110.null_precompute(Wt_, elists_, 1)
    U_ = (rmsn_rows(D, nw_, 1e-6) @ Wt_.T).astype(np.float32)
    ent_of = list(range(n_e)) * n_per
    zr = z_rows(U_, [elists_[i] for i in ent_of], np.array(ent_of), mu_, sd_)
    Dr = rng.standard_normal((256, H))
    Dr /= np.linalg.norm(Dr, axis=1, keepdims=True)
    Ur = (rmsn_rows(Dr, nw_, 1e-6) @ Wt_.T).astype(np.float32)
    zr_null = z_rows(Ur, [elists_[i % n_e] for i in range(256)],
                     np.array([i % n_e for i in range(256)]), mu_, sd_)
    assert float(np.median(zr)) > 0.5, f'trap-A real {np.median(zr)}'
    assert abs(float(np.median(zr_null))) < 0.5, \
        f'trap-A null {np.median(zr_null)}'
    assert abs(float(np.median(zr_null))) < 3, f'trap-A null {zr_null}'
    log(f'trap-A z real={np.median(zr):.2f} null={np.median(zr_null):.2f} '
        'PASS')
    # trap-B: patch identity
    h = rng.standard_normal(6)
    si = np.array([1.0, 0, 0, 0, 0, 0])
    so = np.array([0, 0.6, 0.8, 0, 0, 0])
    hp = h - (h @ si) * si + (h @ si) * so
    assert abs(hp @ si) < 1e-12, 'trap-B in-proj not zeroed'
    assert abs(hp @ so - (h @ so + h @ si)) < 1e-12, 'trap-B out-proj'
    log('trap-B patch identity PASS')
    # trap-D: span prefix identity, both tokenizers, 360 sents
    keys, sents, ents, es, pair = load_materials()
    span_check = {}
    from transformers import AutoTokenizer
    for mk, _, _, tok_path, _nl in MODELS:
        tok = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
        bad = []
        for k, s, e in zip(keys, sents, ents):
            try:
                assert s.count(e) == 1, f'entity not unique {k}'
                enc_e = tok.encode(e, add_special_tokens=False)
                ids = tok.encode(s, add_special_tokens=False)
                assert ids[:len(enc_e)] == enc_e, f'prefix {k}'
                ids_sw = tok.encode(s.replace(e, pair[e], 1),
                                    add_special_tokens=False)
                enc_p = tok.encode(pair[e], add_special_tokens=False)
                assert ids_sw[:len(enc_p)] == enc_p, f'swap prefix {k}'
            except AssertionError:
                bad.append(k)
        span_check[mk] = {'n_bad': len(bad), 'bad_keys': bad}
        assert len(keys) - len(bad) >= MIN_SENTS, \
            f'trap-D {mk} too many exclusions {len(bad)}'
        log(f'trap-D {mk}: {len(keys) - len(bad)}/{len(keys)} valid '
            f'({len(bad)} excluded)')
    json.dump(span_check, open(os.path.join(RES, 'span_check.json'), 'w',
                               encoding='utf-8'), ensure_ascii=False, indent=1)
    # per model heavy traps: sdir recompute + null cache + G-A1 anchor
    for mk, _, head_fn, tok_path, _nl in MODELS:
        tok = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
        wids = P70.entity_vocab(tok, es)
        espan = build_espan(tok, es)
        n_mis = sum(1 for e in es if len(wids[e]) != espan[e])
        log(f'trap-D2 {mk}: {n_mis}/{len(es)} entities wids != encode len '
            '(patch extent = encode len)')
        W, nw, eps = head_fn()
        Wsets = [np.asarray(wids[e], dtype=int) for e in es]
        elists = [list(map(int, wids[e])) for e in es]
        sd1 = build_sdir(W, nw, wids, Wsets, es)
        all_ids = np.unique(np.concatenate(Wsets))
        u_all = W[all_ids].astype(np.float64).mean(axis=0)
        sdir_chk = {}
        for i, e in enumerate(es):
            u = W[np.asarray(wids[e], dtype=int)].astype(
                np.float64).mean(axis=0) - u_all
            d = u / np.linalg.norm(u)
            s = d / nw
            s /= np.linalg.norm(s)
            sdir_chk[e] = s.astype(np.float32)
        assert all(np.array_equal(sd1[e], sdir_chk[e]) for e in es), \
            f'trap-E {mk} sdir'
        log(f'trap-E {mk} sdir reproducibility PASS')
        mu, sd = get_null(mk, W, elists)
        ok, devs = trap_c(mk, W, nw, eps, elists, mu, sd)
        assert ok, f'trap-C(G-A1) {mk} anchor dev {devs}'
        log(f'trap-C(G-A1) {mk} PASS (max dev {max(devs.values()):.4f})')
        del W
        import gc
        gc.collect()
    # trap-F: verdict table test (all branches)
    LR4 = 34
    cases = [
        ({'rand@L9': 0.5, 'swap-tok': 1.0, 'rpos@L34': 1.2,
          'epos@L26': 0.0, 'epos@L34': 0.0, '_LR4': LR4},
         'RAND_CTRL_FAIL'),
        ({'rand@L9': 0.0, 'swap-tok': 0.1, 'rpos@L34': 1.2,
          'epos@L26': 0.0, 'epos@L34': 0.0, '_LR4': LR4},
         'SWAP_WEAK_PORT'),
        ({'rand@L9': 0.0, 'swap-tok': 1.0, 'rpos@L34': 1.2,
          'epos@L26': 0.0, 'epos@L34': 0.0, '_LR4': LR4},
         'CHAIN_REPLICATED'),
        ({'rand@L9': 0.0, 'swap-tok': 1.0, 'rpos@L34': 1.2,
          'epos@L26': 0.9, 'epos@L34': 0.0, '_LR4': LR4},
         'CHAIN_EPOS_ACTIVE'),
        ({'rand@L9': 0.0, 'swap-tok': 1.0, 'rpos@L34': 0.1,
          'epos@L26': 0.0, 'epos@L34': 0.0, '_LR4': LR4},
         'REBUILD_FAIL_GLM_ONLY'),
    ]
    for d, want in cases:
        v, g = verdict_of(d)
        assert v == want, f'trap-F {d} -> {v} want {want}'
    log('trap-F verdict table PASS (5 branches)')
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin')
    keys, sents, ents, es, pair = load_materials()
    sel = list(range(SMOKE_N))
    assert len(set(ents[i] for i in sel)) >= SMOKE_ENT_MIN, 'smoke coverage'
    sub_s = [sents[i] for i in sel]
    sub_e = [ents[i] for i in sel]
    span_check = json.load(open(os.path.join(RES, 'span_check.json'),
                                encoding='utf-8'))
    for mk, mod_name, head_fn, tok_path, n_layers in MODELS:
        ARMS, RL, LR4 = arms_of(n_layers)
        bad = set(span_check[mk]['bad_keys'])
        si = [i for i in sel if keys[i] not in bad]
        ss = [sents[i] for i in si]
        se = [ents[i] for i in si]
        assert len(ss) >= 3, f'smoke {mk} too few valid'
        tok = AutoTokenizer_check(tok_path)
        wids = P70.entity_vocab(tok, es)
        espan = build_espan(tok, es)
        W, nw, eps = head_fn()
        Wsets = [np.asarray(wids[e], dtype=int) for e in es]
        sdir = build_sdir(W, nw, wids, Wsets, es)
        del W
        rng = np.random.default_rng(SEED)
        rdir = rng.standard_normal(sdir[es[0]].shape[0])
        rdir /= np.linalg.norm(rdir)
        rdir = rdir.astype(np.float32)
        mod = __import__(mod_name)
        m = mod.Engine()
        try:
            for arm in ARMS:
                st, r1 = forward_arm(m, ss, se, pair, sdir, rdir, wids,
                                     arm, n_layers, None, espan=espan)
                assert st.shape[0] == n_layers and st.shape[1] == len(ss), \
                    f'{mk} {arm} shape {st.shape}'
                assert np.isfinite(st).all(), f'{mk} {arm} nan'
        finally:
            m.close()
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()
        a = tok.encode(ss[0], add_special_tokens=False)
        e0 = se[0]
        b = tok.encode(ss[0].replace(e0, pair[e0], 1),
                       add_special_tokens=False)
        assert a != b, f'{mk} swap-tok identical tokenization'
        log(f'smoke {mk} ALL PASS ({len(ss)} sents x {len(ARMS)} arms)')
    log('smoke ALL PASS')


def AutoTokenizer_check(tok_path):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)


def run_main():
    log('main begin (2 models x 10 arms x 360 sents)')
    keys, sents, ents, es, pair = load_materials()
    span_check = json.load(open(os.path.join(RES, 'span_check.json'),
                                encoding='utf-8'))
    report = {'meta': {'phase': 4255, 'n': len(keys),
                       'arms_note': 'per-model via arms_of',
                       'null_seed': NULL_SEED, 'n_rand': N_RAND,
                       'gates': {'ANCHOR_TOL': ANCHOR_TOL, 'G_M0': G_M0,
                                 'RAND_GATE': RAND_GATE,
                                 'SWAP_GATE': SWAP_GATE,
                                 'RPOS_GATE': RPOS_GATE,
                                 'EPOS_GATE': EPOS_GATE},
                       'calibration': 'P4088/P4091 glm frozen flips',
                       'span_check': span_check}}
    for mk, mod_name, head_fn, tok_path, n_layers in MODELS:
        log(f'===== model {mk} begin =====')
        ARMS, RL, LR4 = arms_of(n_layers)
        report['meta'].setdefault('arms', {})[mk] = ARMS
        report['meta'].setdefault('RL_LR4', {})[mk] = [RL, LR4]
        bad = set(span_check[mk]['bad_keys'])
        keep = [i for i, k in enumerate(keys) if k not in bad]
        mk_sents = [sents[i] for i in keep]
        mk_ents = [ents[i] for i in keep]
        log(f'{mk}: {len(mk_sents)}/{len(keys)} sents after exclusions')
        tok = AutoTokenizer_check(tok_path)
        wids = P70.entity_vocab(tok, es)
        espan = build_espan(tok, es)
        W, nw, eps = head_fn()
        Wsets = [np.asarray(wids[e], dtype=int) for e in es]
        sdir = build_sdir(W, nw, wids, Wsets, es)
        rng = np.random.default_rng(SEED)
        rdir = rng.standard_normal(sdir[es[0]].shape[0])
        rdir /= np.linalg.norm(rdir)
        rdir = rdir.astype(np.float32)
        mod = __import__(mod_name)
        m = mod.Engine()
        try:
            for arm in ARMS:
                stp = os.path.join(RES,
                                   f'st_{mk}_{arm.replace("@", "_")}.npy')
                if os.path.exists(stp):
                    log(f'arm {mk} {arm} loaded from cache')
                    continue
                st, r1 = forward_arm(m, mk_sents, mk_ents, pair, sdir,
                                     rdir, wids, arm, n_layers,
                                     log_prefix=f'{mk}:', espan=espan)
                np.save(stp, st)
                log(f'{mk} arm {arm} saved {st.shape}')
        finally:
            m.close()
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()
        # analysis (CPU) — W still needed
        flips, z_in_med, z_out_med, curves, RL_c, LR4_c = analyze_model(
            mk, W, nw, eps, wids, es, mk_ents, pair, n_layers, mk_sents)
        del W
        import gc
        gc.collect()
        d = {a: flips[a] - flips['A0'] for a in ARMS}
        d['_LR4'] = LR4
        v, gates = verdict_of(d)
        m0_ok = z_in_med['A0'] >= G_M0
        log(f'{mk} Delta: ' + ' '.join(
            f'{a}={d[a]:+.3f}' for a in ARMS if a != 'A0'))
        log(f'{mk} G-M0 A0 z_in={z_in_med["A0"]:.3f} ok={m0_ok}')
        log(f'{mk} gates: {gates}')
        if v == 'RAND_CTRL_FAIL':
            pass
        elif not m0_ok:
            v = 'MEASURABLE_FAIL'
        report[mk] = {'n_layers': n_layers, 'RL': RL, 'LR4': LR4,
                      'n_sents': len(mk_sents),
                      'flips': flips, 'delta': {a: d[a] for a in ARMS
                                                if a != '_LR4'},
                      'z_in_med': z_in_med, 'z_out_med': z_out_med,
                      'curves': curves, 'gates': gates,
                      'G_M0_ok': bool(m0_ok), 'verdict': v}
        log(f'{mk} VERDICT: {v}')
    vs = {mk: report[mk]['verdict'] for mk, _, _, _, _ in MODELS}
    if any(x in ('ANCHOR_FAIL', 'RAND_CTRL_FAIL') for x in vs.values()):
        t8 = 'PORT_ANCHOR_OR_CTRL_FAIL'
    elif all(v == 'CHAIN_REPLICATED' for v in vs.values()):
        t8 = 'T8_CHAIN_GENERALIZES'
    elif any(v == 'REBUILD_FAIL_GLM_ONLY' for v in vs.values()):
        t8 = 'T8_REBUILD_GLM_SPECIFIC'
    else:
        t8 = 'T8_PARTIAL_MIXED'
    report['summary'] = {'per_model': vs, 't8': t8}
    json.dump(report, open(os.path.join(RES, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'SUMMARY {vs} -> {t8}')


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
