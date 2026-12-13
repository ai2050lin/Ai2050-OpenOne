# P4110 跨词表污染审计与修复 (entity vocab tokenizer mismatch)
# 背景 (2026-12-13 07:3x 发现): P4099/P4105/P4106/P4107 (qwen/gemma 相)
# 全部用 P70.TOK_PATH = glm4-9b-chat-hf 分词器构建实体词表, 再用
# qwen/gemma 的 lm_head 读出 —— GLM ids 在 qwen/gemma 词表里指向无关
# token (如「二胡」GLM=[98511,99910] vs QWEN=[40820,100693])。
# 词表错误 => own-vs-other 读出必然 null => P4105 QWEN_ABSENT /
# P4106 GEMMA_ABSENT / P4107 qwen T7 ABSENT_RELATIVE 全部疑似伪迹。
#
# 本 phase (纯 CPU, 复用冻结缓存, 不跑 GPU):
#   1. 审计: 量化污染 (ids 差异 100% + 污染口径 z 曲线抽样复算 ≈ null)
#   2. 修复复测: 三模型 (qwen3-14b / gemma-3-4b-it / glm4-9b) 各自
#      正确分词器 + 各自 lm_head, 在 p4023/p4020 冻结缓存 (r1 位,
#      全层, 216 句, materials sha 8e1a1e92736cef8b) 上重算
#      (a) 实体词法 z 曲线 (P4105/P4106 口径, 随机方向 null)
#      (b) T7 态通道配对置换检验 (P4107 口径, 相对门)
#   3. 判决门 (预注册):
#      G-L1 lextrack: 深带 z med >= 1.5 -> LEX_PRESENT
#      G-P1 perm: 深带 (p<0.01 & medΔ>0) 层数 >= 3 -> READABLE_RELATIVE
#      缓存来源: qwen/gemma = p4023_xmodel_frame, GLM = p4020_cone_src
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5')]

import p4084_qwrite as P84           # noqa: E402  (材料: p4020 冻结)
import p4070_entitycirc as P70       # noqa: E402  (GLM head/词表工具)

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4110_vocabfix')
ST_QWEN = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4023_xmodel_frame',
                       'states_qwen14.npy')
ST_GEMMA = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4023_xmodel_frame',
                        'states_gemma4.npy')
ST_GLM = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4020_cone_src',
                      'states_all_layers.npy')
TOK_GLM = os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf')
TOK_QWEN = os.path.join(ROOT, 'models', 'hf', 'Qwen3-14B')
TOK_GEMMA = os.path.join(ROOT, 'models', 'hf', 'gemma-3-4b-it')
LM_GLM = os.path.join(ROOT, 'models', 'hf', 'glm4-9b-chat-hf',
                      'model-00004-of-00004.safetensors')
LM_QWEN_DIR = os.path.join(ROOT, 'models', 'hf', 'Qwen3-14B')
LM_GEMMA_DIR = os.path.join(ROOT, 'models', 'hf', 'gemma-3-4b-it')
N_PERM = 200
N_RAND = 2000
GATE_Z = 1.5
GATE_P = 0.01
GATE_NHIT = 3
SEED = 4110
MODELS = ['qwen14', 'gemma4', 'glm9']
DEEP = {'qwen14': list(range(26, 39)),          # 40 层
        'glm9': list(range(26, 39)),            # 40 层
        'gemma4': list(range(24, 34))}          # 34 层
AUDIT_LAYERS = {'qwen14': [26, 30, 34, 37, 39],
                'gemma4': [26, 29, 33]}


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def rmsnorm(h, w, eps):
    h = np.asarray(h, dtype=np.float64)
    rms = np.sqrt((h * h).mean(axis=-1, keepdims=True) + eps)
    return h / rms * w


def rank_of(U):
    """U: (n,V) -> rank matrix int32, 升序 (投影大 -> rank 大)."""
    n, V = U.shape
    ordm = np.argsort(U, axis=1)
    rk = np.empty(U.shape, dtype=np.int32)
    np.put_along_axis(rk, ordm, np.arange(V, dtype=np.int32)[None, :],
                      axis=1)
    return rk


def pct_matrix(rk, V, elists):
    n = rk.shape[0]
    P = np.zeros((n, len(elists)))
    for e, ids in enumerate(elists):
        P[:, e] = rk[:, ids].mean(axis=1) / V
    return P


def paired_perm_test(P, ent_of_sent, n_perm=N_PERM, seed=SEED):
    """Δ_i = P[i,own] - med_{e!=own} P[i,e] (>0: own 更强);
    句-实体标签置换 null (P4107 协议)."""
    rng = np.random.default_rng(seed)
    n, n_e = P.shape
    ent_of_sent = np.asarray(ent_of_sent)
    own = P[np.arange(n), ent_of_sent]
    omask = np.ones((n, n_e), dtype=bool)
    omask[np.arange(n), ent_of_sent] = False
    other_med = np.nanmedian(np.where(omask, P, np.nan), axis=1)
    d_obs = own - other_med
    med_obs = float(np.median(d_obs))
    meds = np.zeros(n_perm)
    for b in range(n_perm):
        perm = rng.permutation(ent_of_sent)
        om = np.ones((n, n_e), dtype=bool)
        om[np.arange(n), perm] = False
        omed = np.nanmedian(np.where(om, P, np.nan), axis=1)
        meds[b] = np.median(P[np.arange(n), perm] - omed)
    mu, sd = meds.mean(), meds.std() + 1e-12
    pz = (med_obs - mu) / sd
    p_two = float(np.mean(np.abs(meds - mu) >= abs(med_obs - mu)))
    return {'med_delta': med_obs, 'perm_z': float(pz), 'p': p_two,
            'null_med': float(mu)}


def z_curve(rk, V, elists, ent_of_sent, mu_null, sd_null):
    """P4105 口径: 每实体 z=(po-mu)/sd 的中位数, 再对实体取中位.
    po = 句对自有实体词集的平均 rank pct. rk: (n,V) 升序 rank."""
    n = rk.shape[0]
    ents = sorted(set(ent_of_sent))
    zs = []
    for e in ents:
        rows = [i for i in range(n) if ent_of_sent[i] == e]
        po = rk[np.ix_(rows, elists[e])].mean(axis=1) / V
        zz = (po - mu_null[e]) / sd_null[e]
        zs.append(float(np.median(zz)))
    return float(np.median(zs))


def load_head_qwen():
    """qwen3-14b: untied lm_head + model.norm (fp32 CPU)."""
    import glob
    from safetensors import safe_open
    W = None
    for f in sorted(glob.glob(os.path.join(LM_QWEN_DIR, '*.safetensors'))):
        with safe_open(f, framework='pt') as sf:
            if 'lm_head.weight' in sf.keys():
                W = sf.get_tensor('lm_head.weight').float().numpy()
                break
    assert W is not None, 'qwen lm_head not found'
    nw = None
    for f in sorted(glob.glob(os.path.join(LM_QWEN_DIR, '*.safetensors'))):
        with safe_open(f, framework='pt') as sf:
            if 'model.norm.weight' in sf.keys():
                nw = sf.get_tensor('model.norm.weight').float().numpy()
                break
    assert nw is not None
    cfg = json.load(open(os.path.join(LM_QWEN_DIR, 'config.json'),
                         encoding='utf-8'))
    return W, nw, float(cfg['rms_norm_eps'])


def load_head_gemma():
    """gemma-3-4b-it: tied lm_head = embed_tokens + model.norm."""
    from safetensors import safe_open
    f2 = os.path.join(LM_GEMMA_DIR, 'model-00001-of-00002.safetensors')
    with safe_open(f2, framework='pt') as sf:
        W = sf.get_tensor(
            'language_model.model.embed_tokens.weight').float().numpy()
    f1 = os.path.join(LM_GEMMA_DIR, 'model-00002-of-00002.safetensors')
    with safe_open(f1, framework='pt') as sf:
        nw = sf.get_tensor(
            'language_model.model.norm.weight').float().numpy()
    return W, nw, 1e-6


def load_head_glm():
    W = P70.load_lmhead()
    nw = None
    from safetensors import safe_open
    with safe_open(LM_GLM, framework='pt') as sf:
        nw = sf.get_tensor('model.norm.weight').float().numpy()
    cfg = json.load(open(os.path.join(TOK_GLM, 'config.json'),
                         encoding='utf-8'))
    return W, nw, float(cfg['rms_norm_eps'])


def load_cfg(spec):
    """spec: model key -> (states_path, tok_path, head_loader)."""
    tokmap = {'qwen14': TOK_QWEN, 'gemma4': TOK_GEMMA, 'glm9': TOK_GLM}
    stmap = {'qwen14': ST_QWEN, 'gemma4': ST_GEMMA, 'glm9': ST_GLM}
    hmap = {'qwen14': load_head_qwen, 'gemma4': load_head_gemma,
            'glm9': load_head_glm}
    return stmap[spec], tokmap[spec], hmap[spec]


def null_precompute(W, elists, seed):
    """随机方向 null: 每实体词集 pct 的 (mu, sd), N_RAND 方向."""
    rng = np.random.default_rng(seed)
    V, H = W.shape
    R = rng.standard_normal((N_RAND, H))
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    U = (R.astype(np.float32) @ W.T).astype(np.float32)
    rk = rank_of(U)
    P = pct_matrix(rk, V, elists)
    return P.mean(axis=0), P.std(axis=0) + 1e-12


def run_model(spec, m, keys, ent_of_sent, audit=False):
    """完整一模型: 正确词表 z 曲线 + perm 曲线 (+ 污染审计抽样)."""
    st_path, tok_path, head_fn = load_cfg(spec)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
    ents = sorted({k.split('|')[1] for k in keys})
    wids = P70.entity_vocab(tok, ents)
    elists = [wids[e] for e in ents]
    ent_idx = {e: i for i, e in enumerate(ents)}
    V = int(tok.vocab_size) if hasattr(tok, 'vocab_size') else None
    W, nw, eps = head_fn()
    Vh = W.shape[0]
    if V is not None:
        assert max(max(ids) for ids in elists) < Vh, 'id overflow'
    log(f'[{spec}] head V={Vh} H={W.shape[1]} norm_w_mean='
        f'{nw.mean():.4f} eps={eps}')

    # 审计: 与 GLM ids 的差异率
    tok_glm = AutoTokenizer.from_pretrained(TOK_GLM, trust_remote_code=True)
    wids_glm = P70.entity_vocab(tok_glm, ents)
    diff = [wids[e] != wids_glm[e] for e in ents]
    log(f'[{spec}] audit: GLM-id 差异 {sum(diff)}/{len(ents)} 实体')
    if spec != 'glm9':
        dec = [(e, tok.decode(wids_glm[e][:3])) for e in ents[:4]]
        log(f'[{spec}] audit: GLM ids 在本模型词表解码={dec}')

    st = np.load(st_path, mmap_mode='r')
    n_layers, n, d = st.shape
    assert n == len(keys) == 216, (n, len(keys))
    assert d == W.shape[1], (d, W.shape[1])
    log(f'[{spec}] states {st.shape} from {os.path.basename(st_path)}')

    mu_null, sd_null = null_precompute(W, elists, SEED)
    log(f'[{spec}] null done (N_RAND={N_RAND})')

    curve_z, curve_perm, audit_z = {}, {}, {}
    rng_lab = np.random.default_rng(SEED + 7)
    for L in range(n_layers):
        h = np.asarray(st[L], dtype=np.float64)
        hn = rmsnorm(h, nw, eps)
        hn /= np.maximum(np.linalg.norm(hn, axis=1, keepdims=True), 1e-12)
        U = (hn.astype(np.float32) @ W.T).astype(np.float32)
        rk = rank_of(U)
        del U
        P = pct_matrix(rk, Vh, elists)
        if audit and L in AUDIT_LAYERS.get(spec, ()):
            # 污染口径: 用 GLM ids 当本模型词表 (复用同一 rank 矩阵)
            elists_bad = [[i for i in wids_glm[e] if i < Vh]
                          for e in ents]
            audit_z[L] = z_curve(rk, Vh, elists_bad, ent_of_sent,
                                 mu_null, sd_null)
        curve_z[L] = z_curve(rk, Vh, elists, ent_of_sent, mu_null,
                             sd_null)
        r = paired_perm_test(P, ent_of_sent, seed=SEED + L)
        curve_perm[L] = r
        # 负控: 标签置换一次的 z (应 ~0)
        lab_perm = list(ent_of_sent)
        rng_lab.shuffle(lab_perm)
        curve_perm[L]['z_negctl'] = z_curve(rk, Vh, elists, lab_perm,
                                            mu_null, sd_null)
        del rk
        del P
        log(f'[{spec}] L{L}: z med={curve_z[L]:.3f} '
            f'perm p={r["p"]:.4f} medΔ={r["med_delta"]:.5f} '
            f'negz={curve_perm[L]["z_negctl"]:.3f}'
            + (f' auditz={audit_z[L]:.3f}' if L in audit_z else ''))

    deep = DEEP[spec]
    deep_z = float(np.median([curve_z[L] for L in deep]))
    deep_hits = [L for L in deep if curve_perm[L]['p'] < GATE_P
                 and curve_perm[L]['med_delta'] > 0]
    g_l1 = deep_z >= GATE_Z
    g_p1 = len(deep_hits) >= GATE_NHIT
    peak = max((curve_z[L], L) for L in range(n_layers))
    verdict = ('LEX_PRESENT_PERM_PRESENT' if (g_l1 and g_p1)
               else 'LEX_PRESENT_PERM_ABSENT' if g_l1
               else 'LEX_ABSENT_PERM_PRESENT' if g_p1
               else 'ABSENT_BOTH')
    log(f'[{spec}] G-L1 deep z med={deep_z:.3f} (gate {GATE_Z}) '
        f'pass={g_l1} | G-P1 deep hits={len(deep_hits)} '
        f'(gate >= {GATE_NHIT}) pass={g_p1} | peak z={peak[0]:.3f}'
        f'@L{peak[1]} | VERDICT: {verdict}')
    return {'model': spec, 'n_layers': n_layers,
            'curve_z': {str(L): curve_z[L] for L in range(n_layers)},
            'curve_perm': {str(L): curve_perm[L]
                           for L in range(n_layers)},
            'audit_z_glmids': {str(L): audit_z[L] for L in audit_z},
            'gates': {'G_L1_lextrack': bool(g_l1),
                      'G_P1_perm': bool(g_p1)},
            'deep_z_med': deep_z, 'deep_perm_hits': deep_hits,
            'peak': {'z': peak[0], 'L': peak[1]},
            'verdict': verdict}


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap-A: 合成 own 方向恢复 + 置换负控 (P4107 教训: 区分度断言)
    V, H, n_e, n_per = 512, 64, 4, 4
    W32 = rng.standard_normal((V, H)).astype(np.float32)
    elists = [sorted(rng.choice(V, 3, replace=False).tolist())
              for _ in range(n_e)]
    ent_dirs = [W32[ids].mean(axis=0)
                / np.linalg.norm(W32[ids].mean(axis=0))
                for ids in elists]
    n = n_e * n_per
    D = np.stack([ent_dirs[i // n_per] + rng.standard_normal(H) * 0.3
                  for i in range(n)])
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    rk = rank_of((D @ W32.T).astype(np.float32))
    P = pct_matrix(rk, V, elists)
    ent_of = np.repeat(np.arange(n_e), n_per)
    r = paired_perm_test(P, ent_of, n_perm=100, seed=1)
    assert r['med_delta'] > 0 and r['p'] <= 0.05, f'trap-A real {r}'
    Dr = rng.standard_normal((n, H))
    Dr /= np.linalg.norm(Dr, axis=1, keepdims=True)
    rk2 = rank_of((Dr @ W32.T).astype(np.float32))
    P2 = pct_matrix(rk2, V, elists)
    r2 = paired_perm_test(P2, ent_of, n_perm=100, seed=2)
    assert r2['p'] > 0.05, f'trap-A null {r2}'
    mu, sd = P2.mean(axis=0), P2.std(axis=0) + 1e-12
    z_null = z_curve(rk2, V, elists, ent_of, mu, sd)
    assert abs(z_null) < 3, f'trap-A z null {z_null}'
    log(f"trap-A perm real p={r['p']} null p={r2['p']} "
        f"z_null={z_null:.2f} PASS")
    # trap-B: rank 查表恒等
    i0, t0 = 3, elists[0][1]
    assert int((rk[i0] < rk[i0][t0]).sum()) == int(rk[i0][t0]), 'trap-B'
    # trap-C: 材料完整 + 缓存身份
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()
    assert len(keys) == 216
    ents = sorted({k.split('|')[1] for k in keys})
    assert len(ents) == 36
    for f, shp in ((ST_QWEN, (40, 216, 5120)), (ST_GEMMA, (34, 216, 2560)),
                   (ST_GLM, (40, 216, 4096))):
        a = np.load(f, mmap_mode='r')
        assert a.shape == shp, (f, a.shape)
        assert np.isfinite(np.asarray(a[0])).all()
    # trap-D: 三分词器对实体词 ids 互不相同 (污染证据固化)
    from transformers import AutoTokenizer
    tgs = {s: AutoTokenizer.from_pretrained(
        t, trust_remote_code=True)
        for s, t in (('glm', TOK_GLM), ('qwen', TOK_QWEN),
                     ('gemma', TOK_GEMMA))}
    w = {s: P70.entity_vocab(t, ents) for s, t in tgs.items()}
    for e in ents:
        assert w['qwen'][e] != w['glm'][e], f'trap-D qwen {e}'
        assert w['gemma'][e] != w['glm'][e], f'trap-D gemma {e}'
    log('trap-D: qwen/gemma 与 GLM 实体 ids 全 36 实体互不相同 PASS')
    log('selftest ALL PASS')


def run_main():
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()
    ents_all = sorted({k.split('|')[1] for k in keys})
    ent_of_sent = [ents_all.index(k.split('|')[1]) for k in keys]
    rep = {'meta': {'phase': 4110, 'n': len(keys), 'n_perm': N_PERM,
                    'n_rand': N_RAND, 'gate_z': GATE_Z, 'gate_p': GATE_P,
                    'gate_nhit': GATE_NHIT,
                    'material': 'p4020_cone_src (sha 8e1a1e92736cef8b)',
                    'states': {'qwen14': 'p4023/states_qwen14.npy',
                               'gemma4': 'p4023/states_gemma4.npy',
                               'glm9': 'p4020/states_all_layers.npy'},
                    'recipe': 'rmsnorm->rowL2->lm_head (各模型自身头)'}}
    for spec in MODELS:
        log(f'===== model {spec} begin =====')
        rep[spec] = run_model(spec, m, keys, ent_of_sent, audit=True)
    # 汇总判决
    summ = {}
    for spec in MODELS:
        summ[spec] = {'verdict': rep[spec]['verdict'],
                      'deep_z_med': rep[spec]['deep_z_med'],
                      'deep_perm_hits': rep[spec]['deep_perm_hits'],
                      'peak': rep[spec]['peak']}
    rep['summary'] = summ
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    log('report written')
    for spec in MODELS:
        log(f'SUMMARY {spec}: {summ[spec]["verdict"]} '
            f'deep_z={summ[spec]["deep_z_med"]:.3f} '
            f'hits={len(summ[spec]["deep_perm_hits"])} '
            f'peak={summ[spec]["peak"]["z"]:.3f}'
            f'@L{summ[spec]["peak"]["L"]}')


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
