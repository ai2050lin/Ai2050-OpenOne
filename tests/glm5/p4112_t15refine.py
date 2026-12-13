# P4112 T15 内部结构细化: 有效维度谱 + gemma 类级/实体特异份额分解
# 背景: P4110 发现 gemma 深带 negz(标签置换负控) med=2.18 —— 其实体词法
# 富集可能主要是类级 boost; P4111 发现三模型 e64 分布式但有梯度
# (gemma≈null / qwen 1.3x / glm 1.15x)。本 phase 两问:
#   A) 有效维度谱: ridge 探针 w 的能量参与率 PR=(Σe)^2/Σe^2 与
#      top-k 累积能量 (k=1/8/64/256), 对比标签置换 null —— T15
#      "分布式子空间"的有效维数定量化。
#   B) 类内 perm: 句-实体标签置换限制在同类内进行 (保持类结构),
#      own vs 同类他实体词读出。若信号消失 -> 类级主导
#      (CLASS_LEVEL_DOMINANT); 保留 -> 实体特异 (ENTITY_SPECIFIC)。
# 纯 CPU 缓存: qwen14/gemma4=p4023, glm9=p4020 (r1 位, 216 句)。
# 门 (预注册): G-S1 gemma 深带 (L24-33) 类内 perm 命中 (p<0.01 & medΔ>0)
#      >= 3 层 -> ENTITY_SPECIFIC_SURVIVES; 否则 CLASS_LEVEL_DOMINANT。
#      G-S2 记录门: 三模型深带 PR_real / PR_null 比值谱 (无门, 登记)。
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5')]

import p4084_qwrite as P84            # noqa: E402  (材料)
import p4070_entitycirc as P70        # noqa: E402  (词表工具)
import p4111_t15xmodel as P1111       # noqa: E402  (ridge_dual_w/cls_rows)

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4112_t15refine')
N_PERM = 200
GATE_P = 0.01
GATE_NHIT = 3
SEED = 4112
MODELS = [('qwen14', 'p4023_xmodel_frame/states_qwen14.npy',
           os.path.join(ROOT, 'models', 'hf', 'Qwen3-14B'), range(26, 39)),
          ('gemma4', 'p4023_xmodel_frame/states_gemma4.npy',
           os.path.join(ROOT, 'models', 'hf', 'gemma-3-4b-it'),
           range(24, 34)),
          ('glm9', 'p4020_cone_src/states_all_layers.npy',
           os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf'),
           range(26, 39))]
KS = (1, 8, 64, 256)


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def rmsnorm(h, w, eps):
    h = np.asarray(h, dtype=np.float64)
    rms = np.sqrt((h * h).mean(axis=-1, keepdims=True) + eps)
    return h / rms * w


def load_head(tok_dir):
    """按模型目录读 lm_head (tied 则 embed_tokens) + final norm + eps."""
    import glob
    from safetensors import safe_open
    cfg = json.load(open(os.path.join(tok_dir, 'config.json'),
                         encoding='utf-8'))
    tc = cfg.get('text_config', cfg)
    eps = float(tc.get('rms_norm_eps', 1e-6))
    tied = tc.get('tie_word_embeddings', None)
    W = nw = None
    for f in sorted(glob.glob(os.path.join(tok_dir, '*.safetensors'))):
        with safe_open(f, framework='pt') as sf:
            keys = sf.keys()
            if W is None:
                if 'lm_head.weight' in keys and not tied:
                    W = sf.get_tensor('lm_head.weight').float().numpy()
                elif 'language_model.model.embed_tokens.weight' in keys:
                    W = sf.get_tensor(
                        'language_model.model.embed_tokens.weight'
                    ).float().numpy()
                elif tied and 'model.embed_tokens.weight' in keys:
                    W = sf.get_tensor(
                        'model.embed_tokens.weight').float().numpy()
            for nk in ('model.norm.weight',
                       'language_model.model.norm.weight'):
                if nw is None and nk in keys:
                    nw = sf.get_tensor(nk).float().numpy()
    assert W is not None and nw is not None, tok_dir
    return W, nw, eps


def rank_of(U):
    n, V = U.shape
    ordm = np.argsort(U, axis=1)
    rk = np.empty(U.shape, dtype=np.int32)
    np.put_along_axis(rk, ordm, np.arange(V, dtype=np.int32)[None, :],
                      axis=1)
    return rk


def within_class_perm(P, ent_of_sent, cls_of_sent, n_perm=N_PERM,
                      seed=SEED):
    """类内置换: 每类块内置换实体标签 (保持类大小); own vs 同类他实体."""
    rng = np.random.default_rng(seed)
    n, n_e = P.shape
    ent_of_sent = np.asarray(ent_of_sent)
    own = P[np.arange(n), ent_of_sent]
    omask = np.ones((n, n_e), dtype=bool)
    omask[np.arange(n), ent_of_sent] = False
    # 同类掩码下的 other median
    other_med = np.full(n, np.nan)
    for c in set(cls_of_sent):
        rows = [i for i in range(n) if cls_of_sent[i] == c]
        o = np.where(omask[rows], P[rows], np.nan)
        other_med[rows] = np.nanmedian(o, axis=1)
    d_obs = own - other_med
    med_obs = float(np.median(d_obs))
    meds = np.zeros(n_perm)
    for b in range(n_perm):
        perm = np.array(ent_of_sent)
        for c in set(cls_of_sent):
            rows = [i for i in range(n) if cls_of_sent[i] == c]
            perm[rows] = rng.permutation(ent_of_sent[rows])
        om = np.ones((n, n_e), dtype=bool)
        om[np.arange(n), perm] = False
        om_r = np.full(n, np.nan)
        for c in set(cls_of_sent):
            rows = [i for i in range(n) if cls_of_sent[i] == c]
            o = np.where(om[rows], P[rows], np.nan)
            om_r[rows] = np.nanmedian(o, axis=1)
        meds[b] = np.median(P[np.arange(n), perm] - om_r)
    mu, sd = meds.mean(), meds.std() + 1e-12
    p_two = float(np.mean(np.abs(meds - mu) >= abs(med_obs - mu)))
    return {'med_delta': med_obs, 'perm_z': float((med_obs - mu) / sd),
            'p': p_two, 'null_med': float(mu)}


def pr_of(w):
    e = np.abs(w) ** 2
    return float(e.sum() ** 2 / (e * e).sum() + 1e-30)


def topk_energy(w, k):
    aw = np.sort(np.abs(w))[::-1]
    return float((aw[:k] ** 2).sum() / (aw ** 2).sum() + 1e-30)


def run_model(name, st_rel, tok_dir, deep, m, keys, ent_of_sent):
    st = np.load(os.path.join(ROOT, 'tests', 'glm5', 'result', st_rel),
                 mmap_mode='r')
    nl, n, d = st.shape
    assert n == 216
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
    ents = sorted({k.split('|')[1] for k in keys})
    wids = P70.entity_vocab(tok, ents)
    elists = [wids[e] for e in ents]
    W, nw, eps = load_head(tok_dir)
    Vh = W.shape[0]
    assert d == W.shape[1]
    e2c = {p['e']: p['c'] for p in m['pairs']}
    cls_of_sent = [e2c[k.split('|')[1]] for k in keys]
    # trap 断言: 类内置换标签不跨类 (每句 perm 后仍同类)
    rng0 = np.random.default_rng(0)
    perm = np.array(ent_of_sent)
    for c in set(cls_of_sent):
        rows = [i for i in range(n) if cls_of_sent[i] == c]
        perm[rows] = rng0.permutation(np.asarray(ent_of_sent)[rows])
    assert all(cls_of_sent[i] == e2c[ents[perm[i]]] for i in range(n)), \
        'class leak'
    log(f'[{name}] states {st.shape} head V={Vh}')

    part = {'pr': {}, 'topk': {}, 'within_perm': {}, 'negz_global': {}}
    deep_hits = []
    t0 = time.time()
    for L in range(nl):
        h = np.asarray(st[L], dtype=np.float64)
        hn = rmsnorm(h, nw, eps)
        hn /= np.maximum(np.linalg.norm(hn, axis=1, keepdims=True), 1e-12)
        rk = rank_of((hn.astype(np.float32) @ W.T).astype(np.float32))
        P = np.zeros((n, len(elists)))
        for e, ids in enumerate(elists):
            P[:, e] = rk[:, ids].mean(axis=1) / Vh
        del rk
        r = within_class_perm(P, ent_of_sent, cls_of_sent, seed=SEED + L)
        part['within_perm'][L] = r
        hit = r['p'] < GATE_P and r['med_delta'] > 0
        if L in deep and hit:
            deep_hits.append(L)
        if L in deep:
            # 有效维度谱用原始状态 (与 P4111 口径一致), 非归一化 hn
            w = P1111.ridge_dual_w(np.asarray(st[L], dtype=np.float64),
                                   np.where(P8111_y(keys), 1.0, -1.0))
            pr = pr_of(w)
            tk = {k: topk_energy(w, k) for k in KS}
            # null PR: 5 个置换标签
            rng = np.random.default_rng(SEED + 9000 + L)
            y = np.where(P8111_y(keys), 1.0, -1.0)
            prs = [pr_of(P1111.ridge_dual_w(hn, rng.permutation(y)))
                   for _ in range(5)]
            part['pr'][L] = {'real': pr, 'null_med': float(np.median(prs))}
            part['topk'][L] = tk
        log(f'[{name}] L{L}: wc_perm p={r["p"]:.4f} '
            f'medΔ={r["med_delta"]:.5f}'
            + (f' pr={part["pr"][L]["real"]:.0f}/'
               f'{part["pr"][L]["null_med"]:.0f}' if L in deep else '')
            + f' [{time.time() - t0:.0f}s]')
    g_s1 = len(deep_hits) >= GATE_NHIT
    verdict = ('ENTITY_SPECIFIC_SURVIVES' if g_s1
               else 'CLASS_LEVEL_DOMINANT')
    prs_deep = {L: part['pr'][L] for L in deep}
    log(f'[{name}] G-S1 deep wc hits={len(deep_hits)} pass={g_s1} | '
        f'VERDICT: {verdict}')
    return {'model': name, 'deep': list(deep),
            'within_perm': {str(L): part['within_perm'][L]
                            for L in range(nl)},
            'pr': {str(L): prs_deep[L] for L in deep},
            'topk': {str(L): part['topk'][L] for L in deep},
            'deep_hits': deep_hits,
            'gates': {'G_S1_entity_specific': bool(g_s1)},
            'verdict': verdict}


_YCACHE = {}


def P8111_y(keys):
    if 'y' not in _YCACHE:
        import p4108_gcarr as P8108
        _YCACHE['y'] = np.where(P8108.cond_from_keys(keys), 1.0, -1.0)
    return _YCACHE['y']


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap-A: 合成「类级 boost + 实体特异」分解 —
    # 只有实体特异分量时类内 perm 显著; 只有类级分量时类内 perm 不显著
    n_e, n_cls, n_per = 6, 2, 12   # 6 实体 2 类, 每实体 12 句
    V, H = 512, 64
    W32 = rng.standard_normal((V, H)).astype(np.float32)
    ents = list(range(n_e))
    cls_of = [i % n_cls for i in ents]
    elists = [sorted(rng.choice(V, 3, replace=False).tolist())
              for _ in ents]
    dirs = [W32[ids].mean(axis=0) for ids in elists]
    dirs = [d / np.linalg.norm(d) for d in dirs]
    n = n_e * n_per
    ent_of = np.array([ents[(i // n_per) % n_e] for i in range(n)])
    cls_sent = np.array([cls_of[e] for e in ent_of])
    cls_sent = np.array([cls_of[e] for e in ent_of])
    # 场景1: 纯类级 boost (状态=同类实体方向均值+噪声, own 不多占) —
    # 类内 own vs 同类他实体应无差 -> 类内 perm 不显著
    D_class = np.stack(
        [sum(dirs[e2] for e2 in ents if cls_of[e2] == cls_sent[i]) / n_cls
         + rng.standard_normal(H) * 0.3
         for i in range(n)])
    D_class += rng.standard_normal((n, H)) * 0.3
    rk = rank_of((D_class @ W32.T).astype(np.float32))
    P = np.zeros((n, n_e))
    for e, ids in enumerate(elists):
        P[:, e] = rk[:, ids].mean(axis=1) / V
    r1 = within_class_perm(P, ent_of, cls_sent, n_perm=100, seed=1)
    assert r1['p'] > 0.05, f'trap-A class-only {r1}'
    # 场景2: 加实体特异方向 -> 类内 perm 显著
    D_ent = D_class + np.stack([dirs[e] * 1.5 for e in ent_of])
    rk2 = rank_of((D_ent @ W32.T).astype(np.float32))
    P2 = np.zeros((n, n_e))
    for e, ids in enumerate(elists):
        P2[:, e] = rk2[:, ids].mean(axis=1) / V
    r2 = within_class_perm(P2, ent_of, cls_sent, n_perm=100, seed=2)
    assert r2['p'] <= 0.05 and r2['med_delta'] > 0, f'trap-A ent {r2}'
    log(f"trap-A class-only p={r1['p']:.2f} / entity p={r2['p']:.3f} PASS")
    # trap-B: 材料完整 + 类结构 (12 类 x 3 实体, 每实体 6 句, 每类 18 句)
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()
    assert len(keys) == 216 and len(classes) == 12
    ent_of = [sorted({k.split('|')[1] for k in keys})
              .index(k.split('|')[1]) for k in keys]
    cls_of_sent = [e2c[k.split('|')[1]] for k in keys]
    for c in classes:
        rows = [i for i in range(216) if cls_of_sent[i] == c]
        assert len(rows) == 18, (c, len(rows))
    # trap-C: 缓存身份
    for rel, shp in (('p4023_xmodel_frame/states_qwen14.npy',
                      (40, 216, 5120)),
                     ('p4023_xmodel_frame/states_gemma4.npy',
                      (34, 216, 2560)),
                     ('p4020_cone_src/states_all_layers.npy',
                      (40, 216, 4096))):
        a = np.load(os.path.join(ROOT, 'tests', 'glm5', 'result', rel),
                    mmap_mode='r')
        assert a.shape == shp, (rel, a.shape)
    log('trap-B/C material+cache PASS')
    # trap-D: pr/topk 机器
    w = np.zeros(10)
    w[0] = 2.0
    w[1:] = 0.1
    assert pr_of(w) < 3 and topk_energy(w, 1) > 0.95
    log('trap-D pr/topk PASS')
    log('selftest ALL PASS')


def run_main():
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()
    ents_all = sorted({k.split('|')[1] for k in keys})
    ent_of_sent = [ents_all.index(k.split('|')[1]) for k in keys]
    rep = {'meta': {'phase': 4112, 'n': len(keys), 'n_perm': N_PERM,
                    'gate_p': GATE_P, 'gate_nhit': GATE_NHIT,
                    'material': 'p4020_cone_src (sha 8e1a1e92736cef8b)',
                    'q_a': '类内置换分解 gemma negz 异常 (P4110)',
                    'q_b': 'T15 有效维度谱定量 (P4111 后续)'}}
    for name, rel, tok, deep in MODELS:
        log(f'===== {name} begin =====')
        rep[name] = run_model(name, rel, tok, list(deep), m, keys,
                              ent_of_sent)
    rep['summary'] = {k: {'verdict': rep[k]['verdict'],
                          'deep_hits': rep[k]['deep_hits']}
                      for k, _, _, _ in MODELS}
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    log('report written')
    for k, _, _, _ in MODELS:
        log(f'SUMMARY {k}: {rep[k]["verdict"]} '
            f'hits={len(rep[k]["deep_hits"])}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='main',
                    choices=['selftest', 'main'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    if a.stage == 'selftest':
        run_selftest()
    else:
        run_main()
