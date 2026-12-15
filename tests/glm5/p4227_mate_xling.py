#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""P4227 MATE_STRUCT_XLING — cross-linguistic universality of mate-delta
other-row structure.

Question: is the mate-delta (op) other-row structure w.r.t. the 7 PARENTS
readout rows (small, structured projection onto non-gold category rows;
P4218 swap seed) a model-internal encoding of family membership, or a
Chinese-cloze surface artifact?

Design: build op_en from ENGLISH ISA/BASE sentences (same LOEO mate protocol),
inject into CHINESE cloze (P4222 protocol verbatim), compare structure with
frozen op_zh. zh anchor arms re-run in-session for comparability.
Gates preregistered in result/p4227_mate_xling/PREREG_v1.md (constants fixed
after smoke magnitude recon, documented).
"""
import os
import sys
import json
import time
import argparse
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(BASE, 'gpt5'), HERE]
SRC = os.path.join(BASE, 'glm5', 'result', 'p4222_complement_intervention')
OUT = os.path.join(HERE, 'result', 'p4227_mate_xling')

SMOKE = '--smoke' in sys.argv
CAPTURE = '--capture' in sys.argv
MODEL = 'glm' if '--model glm' in ' '.join(sys.argv) else 'qwen'
LOGF = os.path.join(OUT, f'smoke_log_{MODEL}.txt' if SMOKE else
                    f'run_log_{MODEL}.txt')

N_LAYERS = 40
INJECT_L = 34
LAYERS = list(range(34, 40))
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
MODELS = {
    'qwen': {'dir': os.path.join(os.path.dirname(BASE), 'models', 'hf',
                                 'Qwen3-14B'),
             'engine': 'kv_bf_qwen14', 'eps': 1e-06, 'batch': 48},
    'glm': {'dir': os.path.join(os.path.dirname(BASE), 'models', 'hf',
                                'glm4-9b-chat-hf'),
            'engine': 'kv_bf_glm9', 'eps': 1.5625e-07, 'batch': 72},
}
MAT20 = os.path.join(BASE, 'glm5', 'result', 'p4020_cone_src',
                     'materials.json')

# --- English translation tables (hand-authored, coverage-asserted) --------
PARENT_EN = {'服装': 'clothing', '家电': 'home appliances',
             '乐器': 'musical instruments', '水果': 'fruit',
             '鱼类': 'fish', '食品': 'food', '饮料': 'beverages'}
SUBCAT_EN = {'上衣': 'tops', '裤子': 'pants', '裙子': 'skirts',
             '帽子': 'hats', '厨房电器': 'kitchen appliances',
             '清洁电器': 'cleaning appliances', '影音电器': 'audio appliances',
             '制冷电器': 'refrigeration appliances',
             '弦乐器': 'string instruments', '管乐器': 'wind instruments',
             '键盘乐器': 'keyboard instruments',
             '打击乐器': 'percussion instruments'}
ENT_EN = {
    '夹克': 'jackets', '卫衣': 'hoodies', '马甲': 'vests',
    '旗袍': 'cheongsams', '半身裙': 'skirts', '鱼尾裙': 'mermaid skirts',
    '哈伦裤': 'harem pants', '工装裤': 'cargo pants',
    '直筒裤': 'straight-leg pants', '渔夫帽': 'bucket hats',
    '贝雷帽': 'berets', '遮阳帽': 'sun hats',
    '冷柜': 'freezers', '制冰机': 'ice makers', '酒柜': 'wine coolers',
    '料理机': 'food processors', '破壁机': 'blenders',
    '空气炸锅': 'air fryers', '洗地机': 'floor washers',
    '蒸汽拖把': 'steam mops', '除螨仪': 'mite removers',
    '功放': 'amplifiers', '耳机': 'headphones', '麦克风': 'microphones',
    '二胡': 'erhus', '尤克里里': 'ukuleles', '琵琶': 'pipas',
    '三角铁': 'triangles', '定音鼓': 'timpani', '沙锤': 'maracas',
    '双簧管': 'oboes', '圆号': 'french horns', '长号': 'trombones',
    '口风琴': 'melodicas', '电钢琴': 'digital pianos',
    '羽管键琴': 'harpsichords',
}


def log(msg):
    os.makedirs(OUT, exist_ok=True)
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def entity_map():
    m20 = json.loads(open(MAT20, encoding='utf-8').read())
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    e2c = {p['e']: p['c'] for p in m20['pairs']}
    es = sorted(e2g)
    if SMOKE:
        keep_c = {'上衣', '裤子', '弦乐器', '管乐器'}
        es = [e for e in es if e2c[e] in keep_c]
    return e2g, e2c, es


def rmsn(h, eps):
    return h / np.sqrt((h ** 2).mean(-1, keepdims=True) + eps)


def max6_of(proj, gold_j):
    n = proj.shape[0]
    gi = np.arange(n)
    om = np.ones((n, 7), bool)
    om[gi, gold_j] = False
    return proj[om].reshape(n, 6).max(1), proj[gi, gold_j]


def paired_sep(a, b):
    d = a - b
    if np.abs(d).max() == 0:
        return float(np.median(d)), 1.0
    return float(np.median(d)), float(stats.wilcoxon(d).pvalue)


def build_decomp(U):
    G = U @ U.T
    Ginv = np.linalg.inv(G)
    return (lambda v: Ginv @ (U @ v)), (lambda c: U.T @ c)


def load_two(md):
    from safetensors.torch import safe_open
    idx = json.load(open(md + '/model.safetensors.index.json',
                         encoding='utf-8'))['weight_map']
    with safe_open(os.path.join(md, idx['lm_head.weight']),
                   framework='pt') as f:
        W = f.get_tensor('lm_head.weight').float().numpy().astype(np.float64)
        g = f.get_tensor('model.norm.weight').float().numpy().astype(
            np.float64)
    return W, g


def selftest():
    res = {}
    rng = np.random.default_rng(4227)
    # s1: translation coverage — every entity/subcat/parent has EN
    e2g, e2c, es = entity_map()
    miss = [e for e in es if e not in ENT_EN]
    assert not miss, f's1 missing entity translations {miss}'
    for c in set(e2c[e] for e in es):
        assert c in SUBCAT_EN, f's1 missing subcat {c}'
    for g in set(e2g[e] for e in es):
        assert g in PARENT_EN, f's1 missing parent {g}'
    res['s1'] = len(es)
    # s2: complement decomposition identity
    U = rng.standard_normal((7, 64))
    coords, sub = build_decomp(U)
    v = rng.standard_normal((5, 64)) * 3
    c_all = np.array([coords(vi) for vi in v])
    comp = v - np.array([sub(ci) for ci in c_all])
    dev = float(np.abs(np.array([coords(vi) for vi in comp])).max())
    assert dev < 1e-10, f's2 comp {dev}'
    res['s2'] = dev
    # s3: other-profile cos recovers identical profiles
    p1 = rng.standard_normal((6,)) * 5
    r, p = stats.pearsonr(p1, p1)
    assert r > 0.999
    # s4: renorm identity — v_nm = v/|v|*target preserves direction
    vv = rng.standard_normal(32) * 4
    tgt = 7.3
    vn = vv / np.linalg.norm(vv) * tgt
    assert abs(np.linalg.norm(vn) - tgt) < 1e-10
    assert abs(float(vn @ vv / (np.linalg.norm(vn) * np.linalg.norm(vv)))
               - 1.0) < 1e-12
    res['s4'] = 0.0
    # s5: paired_sep zero branch
    _, p0 = paired_sep(np.zeros(6), np.zeros(6))
    assert p0 == 1.0
    res['s5'] = p0
    log('SELFTEST OK ' + json.dumps({k: v for k, v in res.items()},
                                    default=str))
    return res


def make_engine(mkey):
    cfg = MODELS[mkey]
    eng_mod = __import__(cfg['engine'])
    Engine = eng_mod.Engine
    from p3962_d2_qwen14_cross import build_batch   # noqa: E402
    model = Engine()
    return model, cfg, build_batch


def last_states(model, cfg, build_batch, sentences):
    """Full forward, last-position final-layer states (P4222 ops protocol)."""
    t = model.t
    pad = model.tok.pad_token_id
    outs = []
    with t.no_grad():
        for st in range(0, len(sentences), cfg['batch']):
            chunk = sentences[st:st + cfg['batch']]
            ids_list = [model.tok.encode(s, add_special_tokens=False)
                        for s in chunk]
            ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
            r = width - 2
            nn = ids.shape[0]
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(N_LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    xb = pp + layer.mlp.down_proj(hh)
            outs.append(xb[range(nn), r].float().detach().cpu().numpy())
    return np.concatenate(outs, 0)


def forward_capture(model, cfg, build_batch, ids, pos, mask, width,
                    add_vecs=None, dose=1.0):
    t = model.t
    nn = ids.shape[0]
    r = width - 2
    xb = model.decoder.embed_tokens(ids).cuda()
    ang = model.rope(xb, pos)
    for b in range(INJECT_L):
        with model.block(b) as layer:
            q, k, v = model.qkv(layer, xb, ang)
            z = model.attention(layer, q, k, v, mask)
            z = z.reshape(nn, width, -1)
            pp = xb + layer.self_attn.o_proj(z)
            h = layer.post_attention_layernorm(pp)
            hh = model.mlp_hidden(layer, h)
            xb = pp + layer.mlp.down_proj(hh)
    if add_vecs is not None:
        vt = t.from_numpy(np.ascontiguousarray(
            np.asarray(add_vecs, dtype=np.float32))).to(xb.device)
        xb[range(nn), r] += (dose * vt).to(xb.dtype)
    caps = {}
    for b in range(INJECT_L, N_LAYERS):
        with model.block(b) as layer:
            q, k, v = model.qkv(layer, xb, ang)
            z = model.attention(layer, q, k, v, mask)
            z = z.reshape(nn, width, -1)
            pp = xb + layer.self_attn.o_proj(z)
            h = layer.post_attention_layernorm(pp)
            hh = model.mlp_hidden(layer, h)
            xb = pp + layer.mlp.down_proj(hh)
            caps[f'h{b}'] = xb[range(nn), r].float().detach().cpu().numpy()
    lg = model.logits(xb[:, r]).float().detach().cpu().numpy()
    assert np.isfinite(lg).all(), 'logits not finite'
    return caps, lg


def run_pass(model, cfg, build_batch, sentences, add_vecs=None, dose=1.0):
    t = model.t
    pad = model.tok.pad_token_id
    caps = {f'h{l}': [] for l in LAYERS}
    lgs = []
    with t.no_grad():
        for st in range(0, len(sentences), cfg['batch']):
            chunk = sentences[st:st + cfg['batch']]
            ids_list = [model.tok.encode(s, add_special_tokens=False)
                        for s in chunk]
            ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
            c, lg = forward_capture(model, cfg, build_batch, ids, pos, mask,
                                    width, add_vecs=add_vecs if add_vecs
                                    is None else
                                    add_vecs[st:st + len(chunk)], dose=dose)
            for l in LAYERS:
                caps[f'h{l}'].append(c[f'h{l}'])
            lgs.append(lg)
    return ({l: np.concatenate(v, 0) for l, v in caps.items()},
            np.concatenate(lgs, 0))


def capture():
    mkey = MODEL
    cfg = MODELS[mkey]
    os.makedirs(OUT, exist_ok=True)
    e2g, e2c, es = entity_map()
    model, cfg2, build_batch = make_engine(mkey)
    cfg['batch'] = cfg2['batch']
    tok = model.tok
    cand_ids = [tok.encode(g, add_special_tokens=False)[0] for g in PARENTS]
    assert len(set(cand_ids)) == 7
    log(f'[{mkey}] entities={len(es)} width={model.width}')

    # ---- op construction: zh anchor block FIRST (P4222 verbatim order:
    # entity-major ISA,BASE -> identical batch composition for G-A1),
    # then EN block ---------------------------------------------------------
    sents, keys = [], []
    for e in es:
        sents.append(f'{e}是一种{e2g[e]}。')
        keys.append(('ISA_ZH', e, 0))
        sents.append(f'{e}是一种{e2c[e]}。')
        keys.append(('BASE_ZH', e, 0))
    for e in es:
        mates = [x for x in es if e2c[x] == e2c[e] and x != e]
        assert len(mates) >= 2, f'{e} mates<2'
        for mi, mate in enumerate(mates[:2]):
            sents.append(f'A {ENT_EN[mate]} is a kind of '
                         f'{PARENT_EN[e2g[e]]}.')
            keys.append(('ISA_EN', e, mi))
            sents.append(f'A {ENT_EN[mate]} is a kind of '
                         f'{SUBCAT_EN[e2c[e]]}.')
            keys.append(('BASE_EN', e, mi))
    log(f'[{mkey}] op sentences: zh={sum(1 for k in keys if k[0].endswith("_ZH"))}'
        f' en={sum(1 for k in keys if k[0].endswith("_EN"))}')
    # separate forwards: zh block must reproduce P4222 batch composition
    # exactly (bf16 batch-composition sensitivity, P4124 lesson)
    zh_idx = [i for i, k in enumerate(keys) if k[0].endswith('_ZH')]
    en_idx = [i for i, k in enumerate(keys) if k[0].endswith('_EN')]
    Dzh = last_states(model, cfg, build_batch, [sents[i] for i in zh_idx])
    Den = last_states(model, cfg, build_batch, [sents[i] for i in en_idx])
    D = {}
    for j, i in enumerate(zh_idx):
        D[keys[i]] = Dzh[j]
    for j, i in enumerate(en_idx):
        D[keys[i]] = Den[j]

    def mate_pair(e):
        return [x for x in es if e2c[x] == e2c[e] and x != e][:2]

    op_en = np.stack([
        (D[('ISA_EN', mates[0], 0)] - D[('BASE_EN', mates[0], 0)]
         + D[('ISA_EN', mates[1], 1)] - D[('BASE_EN', mates[1], 1)]) / 2
        for e in es
        for mates in [[x for x in es if e2c[x] == e2c[e] and x != e][:2]]]
    ).astype(np.float64)
    op_zh_new = np.stack([(D[('ISA_ZH', m, 0)] - D[('BASE_ZH', m, 0)]
                           + D[('ISA_ZH', m2, 0)] - D[('BASE_ZH', m2, 0)]) / 2
                          for e in es
                          for m, m2 in [mate_pair(e)]]).astype(np.float64)
    # anchor vs P4222 frozen zh ops (row-mapped: smoke subset vs frozen 36)
    vz = np.load(os.path.join(SRC, f'{mkey}_vectors.npz'))
    zs = np.load(os.path.join(SRC, f'{mkey}_states.npz'), allow_pickle=True)
    es_frozen = [str(x) for x in zs['es']]
    row_ix = np.array([es_frozen.index(e) for e in es])
    ops_zh = vz['ops'].astype(np.float64)[row_ix]
    a1 = float(np.abs(op_zh_new - ops_zh).max())
    rel1 = a1 / float(np.abs(ops_zh).max())
    log(f'[{mkey}] G-A1 zh-op anchor: max={a1:.3e} rel={rel1:.3e}')
    rand_zh = vz['rand_v'].astype(np.float64)[row_ix]
    gold_j = np.array([PARENTS.index(e2g[e]) for e in es])

    # rand_en: median-norm matched (P4222 policy)
    rng = np.random.default_rng(4227 + (1 if mkey == 'glm' else 0))
    med_norm_en = float(np.median(np.linalg.norm(op_en, axis=1)))
    rand_en = np.stack([
        (lambda v: v / np.linalg.norm(v) * med_norm_en)(
            rng.standard_normal(op_en.shape[1])) for _ in es])
    # norm-matched en: op_en renormed per-entity to ||op_zh||
    n_zh = np.linalg.norm(ops_zh, axis=1, keepdims=True)
    n_en = np.linalg.norm(op_en, axis=1, keepdims=True)
    op_en_nm = op_en / n_en * n_zh

    W, g = load_two(cfg['dir'])
    U = g[None, :] * W[cand_ids]
    coords, sub = build_decomp(U)

    arm_vec = {'same_en': op_en, 'rand_en': rand_en,
               'same_en_nm': op_en_nm, 'same_zh': ops_zh, 'rand_zh': rand_zh}
    plan = [('same_en', 2.0), ('rand_en', 2.0), ('same_en_nm', 2.0),
            ('same_zh', 2.0), ('rand_zh', 2.0)]
    if SMOKE:
        plan = plan[:3] + [('same_zh', 2.0), ('rand_zh', 2.0)]

    cloze = [f'{e}是一种{g_}' for e in es for g_ in PARENTS]
    gold_rows = np.array([i * 7 + PARENTS.index(e2g[e])
                          for i, e in enumerate(es)])

    def cloth(vec_mat):
        return np.concatenate([np.tile(vec_mat[i], (7, 1))
                               for i in range(len(es))], axis=0)

    store = {'gold_rows': gold_rows, 'es': np.array(es, dtype=object),
             'layers': np.array(LAYERS)}
    vec_store = {'op_en': op_en, 'op_en_nm': op_en_nm, 'op_zh': ops_zh,
                 'rand_en': rand_en, 'rand_zh': rand_zh, 'gold_j': gold_j,
                 'a1_max': np.array(a1), 'a1_rel': np.array(rel1)}
    lg_store = {}
    h_base, lg_base = run_pass(model, cfg, build_batch, cloze)
    for l in LAYERS:
        store[f'h{l}_base'] = h_base[f'h{l}'].astype(np.float32)
    lg_store['base'] = lg_base[gold_rows][:, cand_ids].astype(np.float64)
    _, lg_zero = run_pass(model, cfg, build_batch, cloze)
    g_r0 = float(np.abs(lg_zero[gold_rows][:, cand_ids] -
                        lg_store['base']).max())
    log(f'[{mkey}] G-R0: max|lg0-lgbase|={g_r0:.2e} pass={g_r0 <= 1e-4}')
    for k, (arm, d) in enumerate(plan):
        caps, lg = run_pass(model, cfg, build_batch, cloze,
                            add_vecs=cloth(arm_vec[arm]), dose=d)
        for l in LAYERS:
            store[f'h{l}_{arm}_{d}'] = caps[f'h{l}'].astype(np.float32)
        lg_store[f'{arm}_{d}'] = lg[gold_rows][:, cand_ids].astype(
            np.float64)
        log(f'[{mkey}] arm {k + 1}/{len(plan)}: {arm}_{d} done')
    for kk, v in lg_store.items():
        store[f'lg_{kk}'] = v
    np.savez_compressed(os.path.join(OUT, f'{mkey}_states.npz'), **store)
    np.savez_compressed(os.path.join(OUT, f'{mkey}_vectors.npz'), **vec_store)
    log(f'[{mkey}] capture saved')
    return {'g_r0': g_r0, 'r0_pass': bool(g_r0 <= 1e-4),
            'a1_max': a1, 'a1_rel': rel1}


def analyze():
    report = {'phase': 4227, 'smoke': SMOKE, 'anchors': {}, 'gates': {},
              'verdict': {}, 'secondary': {}, 'descriptive': {}}
    # frozen gate constants (PREREG v1; smoke-recon informed)
    from p4227_gates import GATES  # noqa: F401
    mkey = MODEL
    cfg = MODELS[mkey]
    W, g = load_two(cfg['dir'])
    cand_ids = None
    from transformers import AutoTokenizer
    tq = AutoTokenizer.from_pretrained(cfg['dir'], local_files_only=True,
                                       trust_remote_code=True)
    cand_ids = np.array([tq.encode(g_, add_special_tokens=False)[0]
                         for g_ in PARENTS])
    U = g[None, :] * W[cand_ids]
    coords, sub = build_decomp(U)

    z = np.load(os.path.join(OUT, f'{mkey}_states.npz'), allow_pickle=True)
    vz = np.load(os.path.join(OUT, f'{mkey}_vectors.npz'))
    es = [str(x) for x in z['es']]
    gold_rows = z['gold_rows'].astype(int)
    gold_j = vz['gold_j'].astype(int)
    n = len(es)
    eps = cfg['eps']

    # structure: decompose op_en vs op_zh
    op_en = vz['op_en'].astype(np.float64)
    op_zh = vz['op_zh'].astype(np.float64)
    c_en = np.array([coords(vi) for vi in op_en])
    c_zh = np.array([coords(vi) for vi in op_zh])
    om_all = np.ones((n, 7), bool)
    om_all[np.arange(n), gold_j] = False
    prof_en = c_en[om_all].reshape(n, 6)
    prof_zh = c_zh[om_all].reshape(n, 6)
    # per-entity cosine of other-profiles (skip near-zero profiles)
    cos_list = []
    for i in range(n):
        na = np.linalg.norm(prof_en[i])
        nb = np.linalg.norm(prof_zh[i])
        cos_list.append(float(prof_en[i] @ prof_zh[i] / (na * nb))
                        if na > 1e-9 and nb > 1e-9 else 0.0)
    cos_arr = np.array(cos_list)
    med_cos = float(np.median(cos_arr))
    nz = cos_arr[np.abs(cos_arr) > 0]
    if len(nz) > 2 and np.abs(nz).max() > 0:
        p_cos = float(stats.wilcoxon(cos_arr).pvalue)
    else:
        p_cos = 1.0
    # gold coords + norm fractions
    gold_en = c_en[np.arange(n), gold_j]
    gold_zh = c_zh[np.arange(n), gold_j]
    r_gold = float(stats.spearmanr(gold_en, gold_zh).statistic) \
        if np.std(gold_en) > 0 and np.std(gold_zh) > 0 else 0.0
    frac_en = np.linalg.norm(prof_en, axis=1) / np.linalg.norm(op_en, axis=1)
    frac_zh = np.linalg.norm(prof_zh, axis=1) / np.linalg.norm(op_zh, axis=1)
    r_frac = float(stats.spearmanr(frac_en, frac_zh).statistic)
    report['descriptive'].update({
        'other_cos_med': med_cos, 'other_cos_p': p_cos,
        'other_cos_arr': cos_arr.tolist(),
        'rho_gold_coords': r_gold, 'rho_other_frac': r_frac,
        'frac_en_med': float(np.median(frac_en)),
        'frac_zh_med': float(np.median(frac_zh)),
        'norm_ratio_med': float(np.median(
            np.linalg.norm(op_en, axis=1) / np.linalg.norm(op_zh, axis=1)))})

    # random control: cos(prof_zh, random 6-dim profiles matched in scale)
    rng = np.random.default_rng(4227)
    rand_cos = []
    scale = np.linalg.norm(prof_zh, axis=1)
    for _ in range(200):
        rp = rng.standard_normal((n, 6))
        rp = rp / np.linalg.norm(rp, axis=1, keepdims=True) * \
            scale[:, None]
        rc = [float(prof_zh[i] @ rp[i] /
                    (np.linalg.norm(prof_zh[i]) * np.linalg.norm(rp[i])
                     + 1e-12)) for i in range(n)]
        rand_cos.append(float(np.median(rc)))
    rand_cos = np.array(rand_cos)
    z_x1 = (med_cos - rand_cos.mean()) / (rand_cos.std() + 1e-12)
    report['descriptive']['rand_cos_med_mean'] = float(rand_cos.mean())
    report['descriptive']['rand_cos_med_std'] = float(rand_cos.std())
    report['gates']['g_x1'] = {'med_cos': med_cos, 'p': p_cos, 'z': z_x1,
                               'pass': bool(med_cos >= GATES['G_X1'] and
                                            p_cos < 0.01 and z_x1 >= 2.0)}

    # behavioral arms (paired max6 profiles)
    hb = {l: z[f'h{l}_base'].astype(np.float64) for l in LAYERS}

    def prof(arm, l):
        ha = z[f'h{l}_{arm}_2.0'].astype(np.float64)
        dr = rmsn(ha, eps) - rmsn(hb[l], eps)
        proj = dr @ U.T
        m6, gld = max6_of(proj[gold_rows], gold_j)
        return m6, gld

    seps = {}
    for l in (34, 39):
        s6_en, _ = prof('same_en', l)
        r6_en, _ = prof('rand_en', l)
        s6_zh, _ = prof('same_zh', l)
        r6_zh, _ = prof('rand_zh', l)
        seps[l] = {
            'en': paired_sep(s6_en, r6_en),
            'zh': paired_sep(s6_zh, r6_zh)}
    report['descriptive']['seps'] = {str(l): {k: list(v) for k, v in
                                              vv.items()}
                                     for l, vv in seps.items()}
    zh_ref = -1.56034  # P4218/P4222 frozen paired sep L39 (qwen)
    if mkey == 'glm':
        zh_ref = None  # glm zh anchor from in-session sep_zh
    sep_en39 = seps[39]['en'][0]
    zh39 = seps[39]['zh'][0]
    ref = zh_ref if zh_ref is not None else zh39
    ratio = sep_en39 / ref if abs(ref) > 1e-9 else 0.0
    report['gates']['g_x2'] = {'sep_en_L39': sep_en39, 'sep_zh_L39': zh39,
                               'ratio': ratio,
                               'pass': bool(sep_en39 < 0 and
                                            abs(ratio) >= GATES['G_X2'])}
    # norm-matched arm
    s6_nm34, _ = prof('same_en_nm', 34)
    s6_nm39, _ = prof('same_en_nm', 39)
    r6_en39, _ = prof('rand_en', 39)
    sep_nm39 = float(np.median(s6_nm39 - r6_en39))
    report['secondary']['sep_nm_L39'] = sep_nm39
    # L34 en
    report['secondary']['sep_en_L34'] = seps[34]['en'][0]
    report['secondary']['sep_zh_L34'] = seps[34]['zh'][0]

    # verdict
    if report['gates']['g_x1']['pass'] and report['gates']['g_x2']['pass']:
        verdict = 'MEMBERSHIP_UNIVERSAL'
    elif report['gates']['g_x1']['pass'] and \
            not report['gates']['g_x2']['pass']:
        verdict = 'STRUCT_UNIVERSAL_BEHAVIOR_DIVergent'.upper()
        verdict = 'STRUCT_UNIVERSAL_BEHAVIOR_DIVERGENT'
    elif report['gates']['g_x2']['pass'] and \
            not report['gates']['g_x1']['pass']:
        verdict = 'BEHAVIOR_UNIVERSAL_STRUCT_DIVERGENT'
    else:
        verdict = 'NOT_UNIVERSAL'
    report['verdict'] = {'name': verdict,
                         'g_x1': report['gates']['g_x1']['pass'],
                         'g_x2': report['gates']['g_x2']['pass']}

    rname = (f'report_smoke_{mkey}.json' if SMOKE else
             f'report_main_{mkey}.json')
    json.dump(report, open(os.path.join(OUT, rname), 'w', encoding='utf-8'),
              indent=1, default=float)
    log('GATES ' + json.dumps({k: v.get('pass') if isinstance(v, dict) else v
                               for k, v in report['gates'].items()},
                              default=str))
    log('VERDICT ' + verdict)
    log('G-X1 med_cos=%.3f p=%.2g z=%.2f | G-X2 sep_en=%.3f sep_zh=%.3f '
        'ratio=%.2f' % (med_cos, p_cos, z_x1, sep_en39, zh39, ratio))
    return report


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--capture', action='store_true')
    ap.add_argument('--model', default='qwen', choices=['qwen', 'glm'])
    args = ap.parse_args()
    if args.selftest:
        selftest()
    elif args.capture:
        capture()
    else:
        analyze()
