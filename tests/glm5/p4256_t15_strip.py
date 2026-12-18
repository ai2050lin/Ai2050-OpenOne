# P4256 T15 词法剥离重测 —— 留出模板 CV + 新剥离模板 T4/T5
# 可证伪条件: 换写作模板族后 acc 仍 1.0 且 e64/top8 显著集中 -> 低维收窄。
# Stage A 零 GPU: 冻结态 T1/T2/T3 留出模板 CV + top8 正经置换。
# Stage B GPU: 新模板 T4/T5 (框架词面与 T1-T3 不相交) 捕获 + fresh probe。
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4084_qwrite as P84            # noqa: E402  (p4020 材料)
import p4111_t15xmodel as P4111       # noqa: E402  (ridge 机器)
import p4108_gcarr as P8108           # noqa: E402  (LAM, energy_topk)

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4256_t15_strip')
SEED = 4256
ANCHOR_SEED = 4111                    # P4111 y_perms 种子 (锚复现)
N_PERM_CV = 50
N_PERM_E = 200
GATE_ACC = 0.15
GATE_P = 0.01
GATE_NHIT = 3
TOP8_GATE = 0.5
DEEP = {'glm9': list(range(26, 39)),
        'qwen14': list(range(26, 39)),
        'gemma4': list(range(24, 34))}
N_LAYERS = {'glm9': 40, 'qwen14': 40, 'gemma4': 34}
MODELS = [('glm9', 'p4020_cone_src/states_all_layers.npy',
           os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf')),
          ('qwen14', 'p4023_xmodel_frame/states_qwen14.npy',
           os.path.join(ROOT, 'models', 'hf', 'Qwen3-14B')),
          ('gemma4', 'p4023_xmodel_frame/states_gemma4.npy',
           os.path.join(ROOT, 'models', 'hf', 'gemma-3-4b-it'))]
ENGINE_OF = {'glm9': 'kv_bf_glm9', 'qwen14': 'kv_bf_qwen14',
             'gemma4': 'kv_bf_gemma3'}
TEMPLATES = ('T1', 'T2', 'T3')
NEW_TPL = ('T4', 'T5')
AUDIT_L = ('28', '30', '34', '38')
BATCH = 24
N_ENT = 36
ANCHOR_TOL = 0.01


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def st_path_of(rel):
    return os.path.join(ROOT, 'tests', 'glm5', 'result', rel)


def new_sentences():
    """T4/T5 ISA/BASE 36 ents x 2 tpl x 2 cond. Returns keys, sents."""
    m, keys, idx, e2c, c2g, classes, ce, _st = P84.load_material()
    ents = sorted(e2c)
    out_keys, sents = [], []
    for t in NEW_TPL:
        for e in ents:
            c, g = e2c[e], c2g[e]
            if t == 'T4':
                isa = f'{e}，{g}中的一员。'
                base = f'{e}，{c}中的一员。'
            else:
                isa = f'人们把{e}归入{g}。'
                base = f'人们把{e}归入{c}。'
            for cond, s in (('ISA', isa), ('BASE', base)):
                out_keys.append(f'{t}{cond}|{e}|{g if cond == "ISA" else c}')
                sents.append(s)
                assert s.count(e) == 1, f'entity not unique: {s}'
                for bad in ('是一种', '属于', '的一种'):
                    assert bad not in s, f'frame leak {bad}: {s}'
    for k in keys:
        s = m['sentences'][k]
        for bad in ('一员', '归入', '人们'):
            assert bad not in s, f'old frame leak {bad}: {s}'
    assert len(out_keys) == N_ENT * 4
    return out_keys, sents


def fit_w(Xtr, y, lam=P8108.LAM):
    """Dual ridge w + train mean. Xc = X - mu."""
    mu = Xtr.mean(axis=0, keepdims=True)
    Xc = Xtr - mu
    K = Xc @ Xc.T + lam * np.eye(Xtr.shape[0])
    alpha = np.linalg.solve(K, y)
    return Xc.T @ alpha, mu


def ridge_transfer(Xtr, ytr, Xte, yte, y_perms_tr, lam=P8108.LAM):
    """Train dual ridge on (Xtr,ytr); test acc on Xte (centered by train
    mean). Null: permuted-train-label refits. Returns (acc_real, [null])."""
    w, mu = fit_w(Xtr, ytr, lam)
    acc_real = float((np.sign((Xte - mu) @ w) == yte).mean())
    accs = []
    for yp in y_perms_tr:
        wk, _ = fit_w(Xtr, yp, lam)
        accs.append(float((np.sign((Xte - mu) @ wk) == yte).mean()))
    return acc_real, accs


def energy_perm(X, y, y_perms, lam=P8108.LAM):
    """Full-data probe w: top8/e64 energy + perm refit null (p for top8)."""
    w = P4111.ridge_dual_w(X, y, lam)
    e8 = P8108.energy_topk(w, 8)
    e64 = P8108.energy_topk(w, 64)
    null8 = np.empty(len(y_perms))
    null64 = np.empty(len(y_perms))
    for i, yp in enumerate(y_perms):
        wk = P4111.ridge_dual_w(X, yp, lam)
        null8[i] = P8108.energy_topk(wk, 8)
        null64[i] = P8108.energy_topk(wk, 64)
    mu8, sd8 = float(null8.mean()), float(null8.std() + 1e-12)
    return {'top8': float(e8), 'top8_null_med': float(np.median(null8)),
            'top8_z': (e8 - mu8) / sd8,
            'top8_p': float((null8 >= e8).mean()),
            'e64': float(e64), 'e64_null50': float(np.median(null64))}


def layer_battery(X, y, tpl_of, deep, L, logpfx):
    """One layer: held-out-template transfer CV (templates present) +
    pooled 5-fold CV + energy perm. Returns rec dict."""
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    y_perms = [rng.permutation(y) for _ in range(N_PERM_E)]
    holds = sorted(set(tpl_of))
    rot = {}
    for hold in holds:
        te = np.array([i for i in range(n) if tpl_of[i] == hold])
        tr = np.setdiff1d(np.arange(n), te)
        y_perms_tr = [rng.permutation(y[tr]) for _ in range(N_PERM_CV)]
        rot[hold] = (tr, te, y_perms_tr)
    folds = [np.arange(f, n, P4111.N_FOLD) for f in range(P4111.N_FOLD)]
    y_perms_cv = [rng.permutation(y) for _ in range(N_PERM_CV)]
    rec = {'deep': bool(L in deep)}
    hits = []
    for hold in holds:
        tr, te, ypt = rot[hold]
        ar, an = ridge_transfer(X[tr], y[tr], X[te], y[te], ypt)
        an = np.asarray(an)
        mu, sd = an.mean(), an.std() + 1e-12
        p = float((an >= ar).mean())
        hits.append({'hold': hold, 'acc': round(ar, 4),
                     'null': round(float(mu), 4), 'p': round(p, 4),
                     'hit': bool(ar - mu >= GATE_ACC and p < GATE_P)})
    rec['rot'] = hits
    accs = P4111.ridge_dual_cv(X, [y] + y_perms_cv, folds)
    mu_p = float(np.mean(accs[1:]))
    p_p = float((np.asarray(accs[1:]) >= accs[0]).mean())
    rec['pooled'] = {'acc': round(float(accs[0]), 4),
                     'null': round(mu_p, 4), 'p': round(p_p, 4),
                     'hit': bool(accs[0] - mu_p >= GATE_ACC
                                 and p_p < GATE_P)}
    ep = energy_perm(X, y, y_perms)
    rec['top8'] = round(ep['top8'], 4)
    rec['top8_p'] = round(ep['top8_p'], 4)
    rec['e64'] = round(ep['e64'], 4)
    rec['e64_null50'] = round(ep['e64_null50'], 4)
    if L in deep:
        log(f'  {logpfx} L{L}: rot={rec["rot"]} pooled={rec["pooled"]} '
            f'top8={ep["top8"]:.3f}(p={ep["top8_p"]:.3f}) '
            f'e64={ep["e64"]:.3f}/{ep["e64_null50"]:.3f}')
    return rec


def pooled_baseline(st, keys84, L_list):
    """P4111 pooled caliber replication (seed 4111, 50 perms, 5-fold)."""
    cond = np.where(P8108.cond_from_keys(keys84), 1.0, -1.0)
    n = len(keys84)
    folds = [np.arange(f, n, P4111.N_FOLD) for f in range(P4111.N_FOLD)]
    rng = np.random.default_rng(ANCHOR_SEED)
    y_perms = [rng.permutation(cond) for _ in range(P4111.N_PERM)]
    out = {}
    for L in L_list:
        X = np.asarray(st[L], dtype=np.float64)
        accs = P4111.ridge_dual_cv(X, [cond] + y_perms, folds)
        w = P4111.ridge_dual_w(X, cond)
        out[L] = {'acc': float(accs[0]),
                  'null_acc': float(accs[1:].mean()),
                  'e64': P8108.energy_topk(w, 64)}
        del X
    return out


def anchor_check(model_key, curve_a, st, keys84):
    """G-A1: pooled baseline replicate vs P4111 (qwen/glm) or P4112
    topk (gemma)."""
    if model_key in ('qwen14', 'glm9'):
        rep = json.load(open(os.path.join(
            ROOT, 'tests', 'glm5', 'result', 'p4111_t15xmodel',
            'report_main.json'), encoding='utf-8'))
        fr = rep[model_key]['curve']
        pb = pooled_baseline(st, keys84, [int(L) for L in AUDIT_L])
        devs = {}
        for L in AUDIT_L:
            devs[L] = max(abs(pb[int(L)]['acc'] - fr[L]['acc']),
                          abs(pb[int(L)]['e64'] - fr[L]['e64_real']))
        max_dev = max(devs.values())
        log(f'G-A1 {model_key} pooled devs='
            f'{ {k: round(v, 4) for k, v in devs.items()} }')
        return max_dev <= ANCHOR_TOL, float(max_dev)
    rep = json.load(open(os.path.join(
        ROOT, 'tests', 'glm5', 'result', 'p4112_t15refine',
        'report_main.json'), encoding='utf-8'))
    fr = rep['gemma4']['topk']['26']
    dev = abs(curve_a[26]['top8'] - fr['8'])
    log(f'G-A1 gemma4 L26 top8 recomputed={curve_a[26]["top8"]:.4f} '
        f'frozen={fr["8"]:.4f} dev={dev:.4f}')
    return dev <= ANCHOR_TOL, float(dev)


def capture_new(mk, sents):
    """Stage B: full-layer r1 states for new-template sentences."""
    import torch
    from p3962_d2_qwen14_cross import build_batch
    mod = __import__(ENGINE_OF[mk])
    m = mod.Engine()
    try:
        t = m.t
        n_layers = N_LAYERS[mk]
        n = len(sents)
        d = m.decoder.embed_tokens.weight.shape[1]
        states = np.zeros((n_layers, n, d), dtype=np.float32)
        with t.no_grad():
            for st_ in range(0, n, BATCH):
                chunk = sents[st_:st_ + BATCH]
                nn = len(chunk)
                enc = [m.tok.encode(s, add_special_tokens=False)
                       for s in chunk]
                ids, vb, pos, mask, width = build_batch(
                    enc, m.tok.pad_token_id, 'cuda')
                r1 = width - 2
                assert int(vb[:, r1].sum()) == nn, 'r1 pad hit'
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
                            xb = pp + layer.post_feedforward_layernorm(
                                layer.mlp.down_proj(hh))
                        else:
                            pp = xb + layer.self_attn.o_proj(z)
                            h = layer.post_attention_layernorm(pp)
                            hh = m.mlp_hidden(layer, h)
                            xb = pp + layer.mlp.down_proj(hh)
                    states[b, st_:st_ + nn] = xb[
                        np.arange(nn), [r1] * nn].float().cpu().numpy()
                log(f'  {mk} packet {st_ // BATCH + 1}/'
                    f'{(n + BATCH - 1) // BATCH}')
        assert states.dtype == np.float32
        return states
    finally:
        m.close()
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()


def summarize(curve, deep):
    """Aggregate gates from a per-layer battery. rot aggregation is
    PER-HOLD (per template): n deep layers hit for each held-out tpl."""
    holds = sorted({h['hold'] for L in deep for h in curve[L]['rot']})
    hold_hits = {hold: sum(1 for L in deep
                           for h in curve[L]['rot']
                           if h['hold'] == hold and h['hit'])
                 for hold in holds}
    rot_pass = [hold_hits[h] >= GATE_NHIT for h in holds]
    deep_recs = [curve[L] for L in deep]
    top8_max = max(r['top8'] for r in deep_recs)
    p_at_max = [r['top8_p'] for r in deep_recs if r['top8'] == top8_max][0]
    n_pool_hits = sum(1 for r in deep_recs if r['pooled']['hit'])
    hits = [r for r in deep_recs if any(h['hit'] for h in r['rot'])]
    n_distrib = sum(1 for r in hits if r['e64'] < r['e64_null50'])
    return {'hold_hits': hold_hits, 'n_rot_pass': int(sum(rot_pass)),
            'top8_max': top8_max, 'top8_p_at_max': p_at_max,
            'n_pool_hits': n_pool_hits, 'n_hit_layers': len(hits),
            'n_distrib': n_distrib}


def verdict_of(ag, strict):
    """ag: {mk: aggregate with stage A + B keys}. Pure (trap-F)."""
    if not strict:
        return 'ANCHOR_FAIL', {}
    c1 = any((a.get('top8_max', 0) >= TOP8_GATE and
              a.get('top8_p_at_max', 1) < GATE_P) or
             (a.get('top8_max_b', 0) >= TOP8_GATE and
              a.get('top8_p_at_max_b', 1) < GATE_P)
             for a in ag.values())
    if c1:
        return 'T15_NARROWED_LOWDIM', {'G_C1': True}
    l1 = all(a.get('n_rot_pass', 0) >= 2 and
             a.get('n_hit_b', 0) >= GATE_NHIT for a in ag.values())
    if l1:
        return 'T15_SURVIVES_STRIP', {'G_L1': True}
    return 'STRIP_PARTIAL', {'G_L1': False}


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap-A: ridge_transfer sanity
    H, n1, n2 = 64, 20, 20
    dirv = rng.standard_normal(H)
    Xtr = np.concatenate([dirv + rng.standard_normal((n1, H)) * 0.3,
                          -dirv + rng.standard_normal((n1, H)) * 0.3])
    ytr = np.concatenate([np.ones(n1), -np.ones(n1)])
    Xte = np.concatenate([dirv + rng.standard_normal((n2, H)) * 0.3,
                          -dirv + rng.standard_normal((n2, H)) * 0.3])
    yte = np.concatenate([np.ones(n2), -np.ones(n2)])
    ypt = [rng.permutation(ytr) for _ in range(5)]
    ar, an = ridge_transfer(Xtr, ytr, Xte, yte, ypt)
    assert ar == 1.0, f'trap-A real {ar}'
    assert abs(np.mean(an) - 0.5) < 0.25, f'trap-A null {np.mean(an)}'
    log(f'trap-A ridge_transfer real={ar} null={np.mean(an):.2f} PASS')
    # trap-B: energy machinery
    w2 = np.zeros(10)
    w2[0] = 3.0
    w2[1] = w2[2] = 1.0
    w2[3:] = 0.01
    e2 = P8108.energy_topk(w2, 2)
    assert 0.85 < e2 < 0.95, f'trap-B e2={e2}'
    log('trap-B energy_topk PASS')
    # trap-C: new material structure + frame disjointness
    nk, ns = new_sentences()
    assert len(nk) == 144 and len(set(nk)) == 144
    assert sum(1 for k in nk if k.split('|')[0][2:] == 'ISA') == 72
    log(f'trap-C new material 144 keys PASS ({nk[0]}: {ns[0]})')
    # trap-D: archived states integrity
    m84, keys84, idx, e2c, c2g, classes, ce, _st = P84.load_material()
    assert len(keys84) == 216
    tpl84_test = [k.split('|')[0][:2] for k in keys84]
    cond84_test = np.where(P8108.cond_from_keys(keys84), 1.0, -1.0)
    for mk, rel, _td in MODELS:
        a = np.load(st_path_of(rel), mmap_mode='r')
        assert np.isfinite(np.asarray(a[0])).all(), f'trap-D {mk}'
    # trap-F: layer_battery two real layers must differ (row-loop regression
    # guard: P4256 首跑事故 layer_battery 内残留行循环致全层同值)
    stg = np.load(st_path_of('p4020_cone_src/states_all_layers.npy'),
                  mmap_mode='r')
    r26 = layer_battery(np.asarray(stg[26], dtype=np.float64), cond84_test,
                        tpl84_test, DEEP['glm9'], 26, 'trap-F')
    r31 = layer_battery(np.asarray(stg[31], dtype=np.float64), cond84_test,
                        tpl84_test, DEEP['glm9'], 31, 'trap-F')
    assert isinstance(r26, dict) and 'pooled' in r26
    assert r26['e64'] != r31['e64'], 'trap-F identical across layers'
    log(f'trap-F layers differ (e64 {r26["e64"]} vs {r31["e64"]}) PASS')
    # trap-E: verdict branch table
    ok_case = {'m': {'n_rot_pass': 3, 'top8_max': 0.05,
                     'top8_p_at_max': 0.5, 'n_hit_b': 5,
                     'top8_max_b': 0.05, 'top8_p_at_max_b': 0.5}}
    v, _ = verdict_of(ok_case, True)
    assert v == 'T15_SURVIVES_STRIP', f'trap-E survives {v}'
    c1_case = {'m': {'n_rot_pass': 3, 'top8_max': 0.05,
                     'top8_p_at_max': 0.5, 'n_hit_b': 5,
                     'top8_max_b': 0.6, 'top8_p_at_max_b': 0.0}}
    v, _ = verdict_of(c1_case, True)
    assert v == 'T15_NARROWED_LOWDIM', f'trap-E c1 {v}'
    partial_case = {'m': {'n_rot_pass': 0, 'top8_max': 0.05,
                          'top8_p_at_max': 0.5, 'n_hit_b': 0,
                          'top8_max_b': 0.05, 'top8_p_at_max_b': 0.5}}
    v, _ = verdict_of(partial_case, True)
    assert v == 'STRIP_PARTIAL', f'trap-E partial {v}'
    v, _ = verdict_of(ok_case, False)
    assert v == 'ANCHOR_FAIL', f'trap-E anchor {v}'
    log('trap-E verdict table PASS (4 branches)')
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin')
    _nk, ns = new_sentences()
    sub = ns[:4] + ns[-4:]          # ISA+BASE 混合 8 句
    for mk, _rel, _td in MODELS:
        st = capture_new(mk, sub)
        assert st.shape[0] == N_LAYERS[mk] and st.shape[1] == len(sub)
        assert np.isfinite(st).all(), f'{mk} nan'
        log(f'smoke {mk} capture PASS {st.shape}')
    log('smoke ALL PASS')


def top1_removal_battery(st, keys84, deep, mk):
    """G-R1 (PREREG v1.1): project out full-data probe direction, refit
    pooled CV, acc_drop per deep layer."""
    cond = np.where(P8108.cond_from_keys(keys84), 1.0, -1.0)
    n = len(keys84)
    folds = [np.arange(f, n, P4111.N_FOLD) for f in range(P4111.N_FOLD)]
    rng = np.random.default_rng(SEED)
    y_perms = [rng.permutation(cond) for _ in range(N_PERM_CV)]
    out = {}
    for L in deep:
        X = np.asarray(st[L], dtype=np.float64)
        accs0 = P4111.ridge_dual_cv(X, [cond] + y_perms, folds)
        w = P4111.ridge_dual_w(X, cond)
        wv = w / (np.linalg.norm(w) + 1e-12)
        Xp = X - np.outer(X @ wv, wv)
        accs1 = P4111.ridge_dual_cv(Xp, [cond] + y_perms, folds)
        drop = float(accs0[0] - accs1[0])
        out[L] = {'acc_before': round(float(accs0[0]), 4),
                  'acc_after': round(float(accs1[0]), 4),
                  'drop': round(drop, 4)}
        del X, Xp
        log(f'  R1:{mk} L{L}: acc {accs0[0]:.3f} -> {accs1[0]:.3f} '
            f'drop={drop:.3f}')
    return out


def run_main():
    log('main begin (stage A zero-GPU + stage B GPU)')
    m84, keys84, idx, e2c, c2g, classes, ce, _st = P84.load_material()
    tpl_of = [k.split('|')[0][:2] for k in keys84]
    cond84 = np.where(P8108.cond_from_keys(keys84), 1.0, -1.0)
    report = {'meta': {'phase': 4256, 'n_old': len(keys84), 'n_new': 144,
                       'n_perm_cv': N_PERM_CV, 'n_perm_e': N_PERM_E,
                       'anchor_seed': ANCHOR_SEED,
                       'gates': {'GATE_ACC': GATE_ACC, 'GATE_P': GATE_P,
                                 'GATE_NHIT': GATE_NHIT,
                                 'TOP8_GATE': TOP8_GATE}}}
    ag = {}
    strict = True
    for mk, rel, _td in MODELS:
        st = np.load(st_path_of(rel), mmap_mode='r')
        nl, ns_, d = st.shape
        assert ns_ == len(keys84)
        cap = os.path.join(RES, f'curve_a_{mk}.json')
        if os.path.exists(cap):
            curve_a = {int(k): v for k, v in json.load(
                open(cap, encoding='utf-8')).items()}
            log(f'[{mk}] stage A loaded from cache')
        else:
            t0 = time.time()
            curve_a = {}
            for L in range(nl):
                X = np.asarray(st[L], dtype=np.float64)
                curve_a[L] = layer_battery(X, cond84, tpl_of, DEEP[mk], L,
                                           f'A:{mk}')
                del X
            log(f'[{mk}] stage A battery done {time.time() - t0:.0f}s')
            json.dump({str(L): curve_a[L] for L in range(nl)},
                      open(cap, 'w', encoding='utf-8'),
                      ensure_ascii=False, indent=1)
        ok, dev = anchor_check(mk, curve_a, st, keys84)
        strict = strict and ok
        log(f'G-A1 {mk} ok={ok}')
        ag_a = summarize(curve_a, DEEP[mk])
        report[mk] = {'G_A1_ok': bool(ok), 'anchor_dev': float(dev),
                      'stage_a': {'aggregate': ag_a,
                                  'curve': {str(L): curve_a[L]
                                            for L in DEEP[mk]}}}
        ag[mk] = dict(ag_a)
        log(f'{mk} stage A aggregate: {ag_a}')
    # stage B
    nk, ns = new_sentences()
    json.dump({'keys': nk, 'sents': ns},
              open(os.path.join(RES, 'new_material.json'), 'w',
                   encoding='utf-8'), ensure_ascii=False, indent=1)
    cond_new = np.array([1.0 if k.split('|')[0][2:] == 'ISA' else -1.0
                         for k in nk])
    tpl_new = [k.split('|')[0][:2] for k in nk]
    for mk, _rel, _td in MODELS:
        stp = os.path.join(RES, f'st_new_{mk}.npy')
        if os.path.exists(stp):
            log(f'{mk} new states cached')
        else:
            np.save(stp, capture_new(mk, ns))
        st = np.load(stp)
        curve_b = {}
        for L in range(st.shape[0]):
            X = np.asarray(st[L], dtype=np.float64)
            curve_b[L] = layer_battery(X, cond_new, tpl_new, DEEP[mk], L,
                                       f'B:{mk}')
            del X
        ag_b = summarize(curve_b, DEEP[mk])
        report[mk]['stage_b'] = {'aggregate': ag_b,
                                 'curve': {str(L): curve_b[L]
                                           for L in DEEP[mk]}}
        ag[mk]['n_hit_b'] = ag_b['n_pool_hits']
        ag[mk]['top8_max_b'] = ag_b['top8_max']
        ag[mk]['top8_p_at_max_b'] = ag_b['top8_p_at_max']
        ag[mk]['n_distrib_b'] = ag_b['n_distrib']
        log(f'{mk} stage B aggregate: {ag_b}')
    # G-R1: top-1 probe direction removal (PREREG v1.1, second branch)
    r1 = {}
    for mk, rel, _td in MODELS:
        st = np.load(st_path_of(rel), mmap_mode='r')
        r1[mk] = top1_removal_battery(st, keys84, DEEP[mk], mk)
        del st
        n_drop = sum(1 for L in r1[mk]
                     if r1[mk][L]['drop'] >= GATE_ACC)
        g_r1 = n_drop >= GATE_NHIT
        report[mk]['G_R1'] = {'n_drop_layers': n_drop, 'pass': bool(g_r1),
                              'layers': {str(L): r1[mk][L]
                                         for L in DEEP[mk]}}
        log(f'G-R1 {mk}: drop_layers={n_drop} pass={g_r1}')
    verdict, gates = verdict_of(ag, strict)
    gd1 = {mk: bool(ag[mk].get('n_hit_b', 0) > 0 and
                    ag[mk].get('n_distrib_b', 0) >= ag[mk]['n_hit_b'] / 2)
           for mk in ag}
    g_r1_any = any(report[mk]['G_R1']['pass'] for mk, _, _td in MODELS)
    report['summary'] = {'gates': gates, 'G_D1_distrib': gd1,
                         'G_R1_notdistributed': bool(g_r1_any),
                         'verdict': verdict}
    json.dump(report, open(os.path.join(RES, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'G-D1={gd1}')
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
