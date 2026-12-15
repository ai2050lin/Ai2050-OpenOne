# -*- coding: utf-8 -*-
"""P4245 - HIERARCHY_COMPRESSION execution (P4242 project, user priority).

Three-level semantic hierarchy geometry on glm9 + qwen14:
  Q1 compression  : domain axis in span of its subclass axes (V vs in-domain
                    label-shuffle null, 400 perms, seed 4245).
  Q2 nesting      : within-domain Spearman rho(lambda_dom, lambda_owncls).
  Q3 angle spectrum: |cos| of 18 axes vs tree distance (perm p, 2000).
  Q4 separation   : phys axis (solid-liquid) & abstract domain axis vs
                    concrete class axes (matched-size random-group null);
                    grammar reuse: |cos(sensex, subject)| within concrete
                    same-domain pair range.
Frames (Chinese, PREREG v1.1): X是一种C。/ X是一种D。/ C包括X。/ X是一个词。
Primary layer = last residual (L39), all layers captured f32 (secondary,
no gates). Protocol: 采集 -> npz -> verdict (offline) -> report.
Verdict: HIER_{Q1}_{Q2}_{Q3}[_SEP][_REUSE]. See PREREG_v1.md.
stages: selftest (CPU) / main (GPU).
"""
import argparse
import importlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [HERE, os.path.join(ROOT, 'tests', 'gpt5')]

RES = os.path.join(HERE, 'result', 'p4245_hierarchy_compress')
os.makedirs(RES, exist_ok=True)
SEED = 4245
N_PERM = 400
N_PERM_Q3 = 2000
LAYERS = 40
CHUNK = 48
MODELS = [('glm', 'kv_bf_glm9'), ('qwen', 'kv_bf_qwen14')]

HIER = {
    '食物': {'classes': {
        '水果': ['苹果', '香蕉', '橘子', '葡萄', '西瓜', '桃子', '梨', '草莓'],
        '肉类': ['牛肉', '猪肉', '羊肉', '鸡肉', '鸭肉', '火腿', '培根', '香肠'],
        '蔬菜': ['白菜', '萝卜', '菠菜', '茄子', '黄瓜', '土豆', '番茄', '洋葱']}},
    '植物': {'classes': {
        '花卉': ['玫瑰', '菊花', '兰花', '牡丹', '荷花', '桂花', '梅花', '茉莉'],
        '乔木': ['松树', '杨树', '柳树', '柏树', '槐树', '樟树', '桦树', '银杏']}},
    '动物': {'classes': {
        '哺乳动物': ['老虎', '狮子', '大象', '猴子', '熊猫', '老鼠', '狼', '兔子'],
        '鸟类': ['麻雀', '燕子', '老鹰', '天鹅', '鸽子', '鹦鹉', '孔雀', '猫头鹰'],
        '鱼类': ['鲤鱼', '鲫鱼', '鲨鱼', '金鱼', '带鱼', '鳗鱼', '三文鱼', '金枪鱼']}},
    '人工物': {'classes': {
        '家具': ['桌子', '椅子', '沙发', '柜子', '床', '书架', '凳子', '衣柜'],
        '交通工具': ['汽车', '火车', '飞机', '轮船', '自行车', '地铁', '摩托车', '公交车'],
        '乐器': ['钢琴', '小提琴', '吉他', '笛子', '鼓', '二胡', '琵琶', '萨克斯']}},
    '抽象概念': {'classes': {
        '情感': ['快乐', '愤怒', '悲伤', '恐惧', '嫉妒', '骄傲', '焦虑', '羞耻'],
        '学科': ['数学', '物理', '化学', '历史', '哲学', '经济学', '医学', '法学']}},
}
CTRL = {
    '固体物': ['石头', '铁块', '冰块', '木头', '砖头', '玻璃'],
    '液体物': ['水', '牛奶', '油', '果汁', '血液', '雨水'],
}

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def save_lines():
    with open(os.path.join(RES, 'main_console.log'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(log_lines))


def entities_of(d, c=None):
    if c is None:
        out = []
        for cc, lst in HIER[d]['classes'].items():
            out += lst
        return out
    return list(HIER[d]['classes'][c])


def all_axes_nodes(H, domains):
    nodes = [('dom', d) for d in domains]
    for d in domains:
        for c in H[d]['classes']:
            nodes.append(('cls', d, c))
    return nodes


def tree_distance(a, b):
    """a/b: ('dom', D) or ('cls', D, C). Frozen distances:
    dom-owncls=1, dom-dom=2, cls-cls same dom=2, dom-foreign cls=3,
    cls-cls cross dom=4."""
    ka = a[0]
    kb = b[0]
    if ka == 'dom' and kb == 'dom':
        return 1 if a[1] == b[1] else 2
    if ka == 'cls' and kb == 'cls':
        if a[1] == b[1] and a[2] == b[2]:
            return 0
        if a[1] == b[1]:
            return 2
        return 4
    dom, cls = (a, b) if ka == 'dom' else (b, a)
    return 1 if dom[1] == cls[1] else 3


def spearman(x, y):
    rx = np.argsort(np.argsort(np.asarray(x, float))).astype(np.float64)
    ry = np.argsort(np.argsort(np.asarray(y, float))).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum()) + 1e-12
    return float((rx * ry).sum() / den)


def cosine(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def proj_frac(mu, axes):
    """V = ||P_span(axes) mu||^2 / ||mu||^2 via SVD orthonormal basis."""
    A = np.stack(axes, 0)
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    B = Vt[:int((S > 1e-8).sum())]
    p = B.T @ (B @ mu)
    return float((p ** 2).sum() / ((mu ** 2).sum() + 1e-12))


def unit(v):
    n = np.linalg.norm(v) + 1e-12
    return v / n


# ---------------------------------------------------------------- selftest
def selftest():
    # 1. material integrity
    ents = []
    for d, dd in HIER.items():
        assert len(dd['classes']) >= 2, d
        for c, lst in dd['classes'].items():
            assert len(lst) >= 6, (d, c)
            ents += lst
            assert c not in lst and d not in lst
    assert len(ents) == len(set(ents)), 'duplicate entity across classes'
    assert len(ents) >= 100
    for side, lst in CTRL.items():
        assert len(lst) >= 4
        assert not (set(lst) & set(ents))
    assert not (set(CTRL['固体物']) & set(CTRL['液体物']))
    # 2. tree distance frozen values
    assert tree_distance(('dom', '食物'), ('cls', '食物', '水果')) == 1
    assert tree_distance(('dom', '食物'), ('cls', '植物', '花卉')) == 3
    assert tree_distance(('dom', '食物'), ('dom', '动物')) == 2
    assert tree_distance(('cls', '食物', '水果'), ('cls', '食物', '肉类')) == 2
    assert tree_distance(('cls', '食物', '水果'), ('cls', '动物', '鱼类')) == 4
    # 3. stats on synthetic vectors
    rng = np.random.default_rng(0)
    H = 64
    a1, a2 = rng.normal(size=H), rng.normal(size=H)
    mu_c = a1 + 0.3 * rng.normal(size=H)
    mu_compressed = 2.0 * a1 + 3.0 * a2 + 0.01 * rng.normal(size=H)
    assert proj_frac(mu_compressed, [a1, a2]) > 0.999
    mu_orth = rng.normal(size=H)
    assert proj_frac(mu_orth, [a1, a2]) < 0.2
    x = np.arange(8.0)
    assert abs(spearman(x, x * 2 + 1) - 1.0) < 1e-9
    assert abs(spearman(x, -x) + 1.0) < 1e-9
    # 4. q1/q3 pipeline end-to-end on synthetic states
    st = synth_states(rng, H)
    rep = verdict_from_states(st, st['hier'], layer=-1, quiet=True)
    for k in ('q1', 'q2', 'q3', 'q4a', 'q4b'):
        assert k in rep
    assert isinstance(rep['q3']['rho'], float)
    assert rep['q1_verdict'] in ('COMPRESSIBLE', 'INDEPENDENT_ENCODING',
                                 'MIXED')
    assert 'verdict' in rep and rep['verdict'].startswith('HIER_')
    # 5. json serialization of numpy bool
    v = bool(rep['q3_pass'])
    json.dumps({'a': v})
    log('selftest OK')
    return True


def synth_states(rng, H):
    """Minimal fake state bundle for pipeline test (H-dim, 2 doms x 2 cls)."""
    fake = {
        '食物': {'classes': {'水果': ['e1', 'e2'], '肉类': ['e3', 'e4']}},
        '植物': {'classes': {'花卉': ['e5', 'e6'], '乔木': ['e7', 'e8']}},
    }
    leaf, base, dom = {}, {}, {}
    for d, dd in fake.items():
        for c, lst in dd['classes'].items():
            for e in lst:
                leaf[e] = rng.normal(size=H) * 10
                base[e] = rng.normal(size=H)
                dom[e] = rng.normal(size=H) * 5
    ctrl = {'固体物': {w: rng.normal(size=H) for w in CTRL['固体物']},
            '液体物': {w: rng.normal(size=H) for w in CTRL['液体物']}}
    return {'hier': fake, 'leaf': leaf, 'base': base, 'dom': dom,
            'ctrl': ctrl}


# ------------------------------------------------------------------ capture
def build_sentences():
    """Returns rows: list of (kind, key, sent). kind in leaf/dom/super/base.
    leaf/dom/base keyed by entity; super keyed by (class, entity)."""
    rows = []
    for d, dd in HIER.items():
        for c, lst in dd['classes'].items():
            for e in lst:
                rows.append(('leaf', e, f'{e}是一种{c}。'))
                rows.append(('dom', e, f'{e}是一种{d}。'))
                rows.append(('super', (c, e), f'{c}包括{e}。'))
                rows.append(('base', e, f'{e}是一个词。'))
    for side, lst in CTRL.items():
        for w in lst:
            rows.append(('ctrl', (side, w), f'{w}是一个词。'))
    return rows


def material_check(tok, rows):
    """G-M1 v1.1: decode roundtrip hard assert; token lengths recorded."""
    lens = {}
    words = []
    for d, dd in HIER.items():
        words.append(d)
        for c, lst in dd['classes'].items():
            words.append(c)
            words += lst
    for side, lst in CTRL.items():
        words.append(side)
        words += lst
    for w in words:
        enc = tok.encode(w, add_special_tokens=False)
        rt = tok.decode(enc)
        assert rt == w, f'roundtrip fail: {w!r} -> {rt!r}'
        lens[w] = len(enc)
    for _, _, s in rows:
        enc = tok.encode(s, add_special_tokens=False)
        assert tok.decode(enc) == s, f'sentence roundtrip fail: {s!r}'
    return lens


def batch_prep(model, seqs):
    t = model.t
    encs = [model.tok.encode(s, add_special_tokens=False) for s in seqs]
    mx = max(len(x) for x in encs)
    width = ((mx + 7) // 8) * 8
    assert mx < width
    n = len(encs)
    ids = t.full((n, width), model.tok.pad_token_id, dtype=t.long,
                 device='cuda')
    vb = t.zeros((n, width), dtype=t.bool, device='cuda')
    for i, x in enumerate(encs):
        ids[i, -len(x):] = t.tensor(x, device='cuda')
        vb[i, -len(x):] = True
    pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
    mask = vb[:, None, None, :] & t.ones(
        width, width, dtype=t.bool, device='cuda').tril()
    return ids, vb, pos, mask


def capture_states(model, rows, tag):
    """All-layer last-column residual states, f32. 采集->npz first."""
    t = model.t
    n = len(rows)
    out = np.zeros((LAYERS, n, model.decoder.embed_tokens.weight.shape[1]),
                   dtype=np.float32)
    sents = [r[2] for r in rows]
    done = 0
    for st in range(0, n, CHUNK):
        seqs = sents[st:st + CHUNK]
        ids, vb, pos, mask = batch_prep(model, seqs)
        assert bool(vb[:, -1].all())
        acc = []
        with t.no_grad():
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(xb.shape[0], xb.shape[1], -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    xb = pp + layer.mlp.down_proj(hh)
                acc.append(xb[:, -1, :].float().cpu().numpy())
        out[:, st:st + len(seqs), :] = np.stack(acc, 0)
        done += len(seqs)
        log(f'{tag} capture {done}/{n}')
    return out


def ga0_anchor(model):
    """G-A0: in-process determinism, 8 sentences x2 runs, dev must be 0."""
    rows = build_sentences()[:8]
    s1 = capture_states(model, rows, 'ga0_r1')[:, :8, :]
    s2 = capture_states(model, rows, 'ga0_r2')[:, :8, :]
    dev = float(np.abs(s1 - s2).max())
    assert dev == 0.0, f'G-A0 fail dev={dev}'
    return dev


def run_model(tag, mod_name):
    mod = importlib.import_module(mod_name)
    m = mod.Engine()
    rows = build_sentences()
    lens = material_check(m.tok, rows)
    log(f'{tag} material OK, max word tokens={max(lens.values())}')
    dev = ga0_anchor(m)
    log(f'{tag} G-A0 dev={dev}')
    states = capture_states(m, rows, tag)
    assert np.isfinite(states).all()
    npz_path = os.path.join(RES, f'states_{tag}.npz')
    np.savez_compressed(npz_path, states=states)
    kinds = np.array([r[0] for r in rows])
    keys_leaf = [r[1] for r in rows if r[0] == 'leaf']
    keys_dom = [r[1] for r in rows if r[0] == 'dom']
    keys_super = [r[1] for r in rows if r[0] == 'super']
    keys_base = [r[1] for r in rows if r[0] == 'base']
    keys_ctrl = [r[1] for r in rows if r[0] == 'ctrl']
    meta = dict(kinds=list(kinds), keys_leaf=keys_leaf, keys_dom=keys_dom,
                keys_super=[list(k) for k in keys_super],
                keys_base=keys_base,
                keys_ctrl=[list(k) for k in keys_ctrl],
                token_lens=lens, ga0_dev=dev)
    with open(os.path.join(RES, f'meta_{tag}.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    log(f'{tag} npz saved {states.shape}')
    del m, states
    import torch as _t
    _t.cuda.empty_cache()
    return meta


def load_model_bundle(tag):
    """Load npz + meta into per-word state dicts at a given layer."""
    z = np.load(os.path.join(RES, f'states_{tag}.npz'))
    with open(os.path.join(RES, f'meta_{tag}.json'), encoding='utf-8') as fh:
        meta = json.load(fh)
    st = z['states']
    return st, meta


def slice_states(st, meta, layer):
    """Bundle of per-word vectors at given layer index."""
    kinds = meta['kinds']
    idx = {k: [i for i, kk in enumerate(kinds) if kk == k]
           for k in ('leaf', 'dom', 'super', 'base', 'ctrl')}
    leaf = {e: st[layer, i] for i, e in zip(idx['leaf'], meta['keys_leaf'])}
    dom = {d: st[layer, i] for i, d in zip(idx['dom'], meta['keys_dom'])}
    base = {e: st[layer, i] for i, e in zip(idx['base'], meta['keys_base'])}
    ctrl = {}
    for i, (side, w) in zip(idx['ctrl'], meta['keys_ctrl']):
        ctrl.setdefault(side, {})[w] = st[layer, i]
    return {'leaf': leaf, 'dom': dom, 'base': base, 'ctrl': ctrl}


# ------------------------------------------------------------------ verdict
def verdict_from_states(bundle, hier, layer=-1, quiet=False,
                        seed=SEED, n_perm=N_PERM, n_perm_q3=N_PERM_Q3):
    """Pure-offline verdict. bundle: leaf/dom/base/ctrl dicts (+ctrl).
    hier: the hierarchy actually used (None = full HIER, for synthetic)."""
    H = hier if hier is not None else HIER
    leaf, base, dom, ctrl = (bundle['leaf'], bundle['base'],
                             bundle['dom'], bundle['ctrl'])
    # class & domain axes
    cls_axis, dom_axis, cls_ents = {}, {}, {}
    for d, dd in H.items():
        ents_d = []
        for c, lst in dd['classes'].items():
            e_l = np.stack([leaf[e] - base[e] for e in lst], 0)
            e_b = np.stack([base[e] for e in lst], 0)
            cls_axis[c] = e_l.mean(0) - e_b.mean(0)
            cls_ents[c] = lst
            ents_d += lst
        dom_axis[d] = (np.stack([dom[e] - base[e] for e in ents_d], 0)
                       .mean(0))
    out = {}

    # ---- Q1 compression
    q1 = {}
    rng = np.random.default_rng(seed)
    for d, dd in H.items():
        classes = list(dd['classes'].keys())
        ents_d = entities_of_h(H, d)
        mu_d = dom_axis[d]
        ax_real = [cls_axis[c] for c in classes]
        v_real = proj_frac(mu_d, ax_real)
        sizes = [len(H[d]['classes'][c]) for c in classes]
        v_null = []
        for _ in range(n_perm):
            perm = rng.permutation(len(ents_d))
            ax_n, off = [], 0
            for s in sizes:
                grp = [ents_d[i] for i in perm[off:off + s]]
                off += s
                g = np.stack([leaf[e] - base[e] for e in grp], 0)
                b = np.stack([base[e] for e in grp], 0)
                ax_n.append(g.mean(0) - b.mean(0))
            v_null.append(proj_frac(mu_d, ax_n))
        v_null = np.array(v_null)
        q1[d] = dict(v=v_real, null95=float(np.quantile(v_null, 0.95)),
                     pass_=bool(v_real > np.quantile(v_null, 0.95)))
    npass = sum(1 for v in q1.values() if v['pass_'])
    nd = len(q1)
    out['q1'] = {d: {k: (bool(x) if k == 'pass_' else float(x))
                     for k, x in v.items()} for d, v in q1.items()}
    out['q1_n_pass'] = int(npass)
    out['q1_n_dom'] = int(nd)
    q1v = ('COMPRESSIBLE' if npass >= max(4, nd - 1)
           else 'INDEPENDENT_ENCODING' if npass <= 1 else 'MIXED')

    # ---- Q2 nesting
    q2 = {}
    rng2 = np.random.default_rng(seed + 1)
    for d, dd in H.items():
        lam_d, lam_c = [], []
        for c, lst in dd['classes'].items():
            mu_c_u = unit(cls_axis[c])
            for e in lst:
                ex = leaf[e] - base[e]
                lam_d.append(float(ex @ unit(dom_axis[d])))
                lam_c.append(float(ex @ mu_c_u))
        n_e = len(lam_d)
        rho_real = spearman(lam_d, lam_c)
        r_null = []
        for _ in range(n_perm):
            r_null.append(spearman(lam_d, rng2.permutation(lam_c)))
        r_null = np.array(r_null)
        q2[d] = dict(rho=rho_real, null95=float(np.quantile(r_null, 0.95)),
                     pass_=bool(rho_real > np.quantile(r_null, 0.95)),
                     n=int(n_e))
    npass2 = sum(1 for v in q2.values() if v['pass_'])
    out['q2'] = {d: {k: (bool(x) if k == 'pass_' else
                         (int(x) if k == 'n' else float(x)))
                     for k, x in v.items()} for d, v in q2.items()}
    out['q2_n_pass'] = int(npass2)
    q2v = ('NESTED' if npass2 >= max(4, len(q2) - 1)
           else 'FLAT' if npass2 <= 1 else 'MIXED')

    # ---- Q3 angle spectrum
    nodes = all_axes_nodes(H, list(H.keys()))
    axes_map = {}
    for nd_ in nodes:
        axes_map[nd_] = dom_axis[nd_[1]] if nd_[0] == 'dom' else cls_axis[nd_[2]]
    pairs = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            pairs.append((nodes[i], nodes[j],
                          abs(cosine(axes_map[nodes[i]], axes_map[nodes[j]])),
                          tree_distance(nodes[i], nodes[j])))
    cs = np.array([p[2] for p in pairs])
    ds = np.array([p[3] for p in pairs], float)
    rho3 = spearman(cs, ds)
    rng3 = np.random.default_rng(seed + 2)
    n_le = 0
    for _ in range(n_perm_q3):
        if spearman(cs, rng3.permutation(ds)) <= rho3:
            n_le += 1
    p3 = (n_le + 1) / (n_perm_q3 + 1)
    q3_pass = bool(rho3 < 0 and p3 < 0.01)
    out['q3'] = dict(rho=float(rho3), p=float(p3), n_pairs=int(len(pairs)))
    out['q3_groups'] = group_means(pairs)
    out['q3_pass'] = q3_pass
    q3v = 'DISTANCE_MONOTONE' if q3_pass else 'NO_MONOTONICITY'

    # ---- Q4a separation
    solid = ctrl['固体物']
    liquid = ctrl['液体物']
    mu_phys = (np.stack([solid[w] for w in solid], 0).mean(0)
               - np.stack([liquid[w] for w in liquid], 0).mean(0))
    concrete = [d for d in H if d != '抽象概念']
    conc_classes = [c for d in concrete for c in H[d]['classes']]
    pool = entities_of_h(H, None, concrete)
    conc_axes = [cls_axis[c] for c in conc_classes]
    rng4 = np.random.default_rng(seed + 3)
    n_sz = len(CTRL['固体物'])
    nulls = []
    pool_base = np.stack([base[e] for e in pool], 0)
    pool_mean = pool_base.mean(0)
    for _ in range(n_perm):
        ii = rng4.permutation(len(pool))[:n_sz]
        ax = pool_base[ii].mean(0) - pool_mean
        nulls.append(max(abs(cosine(ax, a)) for a in conc_axes))
    null95 = float(np.quantile(nulls, 0.95))
    real_phys = max(abs(cosine(mu_phys, a)) for a in conc_axes)
    sep_flags = {'phys': bool(real_phys <= null95)}
    if '抽象概念' in H and H is HIER:
        abs_ents = entities_of_h(H, '抽象概念')
        mu_abs = dom_axis['抽象概念']
        nulls2 = []
        for _ in range(n_perm):
            ii = rng4.permutation(len(pool))[:len(abs_ents)]
            ax = pool_base[ii].mean(0) - pool_mean
            nulls2.append(max(abs(cosine(ax, a)) for a in conc_axes))
        null952 = float(np.quantile(nulls2, 0.95))
        real_abs = max(abs(cosine(mu_abs, a)) for a in conc_axes)
        sep_flags['abstract'] = bool(real_abs <= null952)
        out['q4a_abstract'] = dict(real=float(real_abs),
                                   null95=null952)
    out['q4a'] = dict(real_phys=float(real_phys), null95=null95,
                      **sep_flags)
    q4a_sep = all(sep_flags.values())

    # ---- Q4b grammar reuse
    same_dom_pairs = []
    for d in concrete:
        cl = list(H[d]['classes'].keys())
        for i in range(len(cl)):
            for j in range(i + 1, len(cl)):
                same_dom_pairs.append(
                    abs(cosine(cls_axis[cl[i]], cls_axis[cl[j]])))
    if '情感' in cls_axis and '学科' in cls_axis and same_dom_pairs:
        reuse_val = abs(cosine(cls_axis['情感'], cls_axis['学科']))
        lo, hi = float(min(same_dom_pairs)), float(max(same_dom_pairs))
        q4b = bool(lo <= reuse_val <= hi)
        out['q4b'] = dict(reuse=float(reuse_val), lo=lo, hi=hi,
                          n_pairs=len(same_dom_pairs), pass_=q4b)
    else:
        q4b = None
        out['q4b'] = dict(skipped=True, pass_=None)

    out['q1_verdict'] = q1v
    out['q2_verdict'] = q2v
    out['q3_verdict'] = q3v
    name = f'HIER_{q1v}_{q2v}_{q3v}'
    if q4a_sep:
        name += '_SEP'
    if q4b:
        name += '_REUSE'
    out['verdict'] = name
    if not quiet:
        log(f'Q1 {q1v} ({out["q1_n_pass"]}/{nd}) '
            f'Q2 {q2v} ({npass2}/{len(q2)}) '
            f'Q3 {q3v} rho={rho3:.3f} p={p3:.4f} '
            f'Q4a SEP={q4a_sep} Q4b REUSE={q4b}')
    return out


def entities_of_h(H, d=None, domains=None):
    ds = [d] if d else (domains if domains else list(H.keys()))
    out = []
    for dd in ds:
        for c, lst in H[dd]['classes'].items():
            out += lst
    return out


def group_means(pairs):
    g = {}
    for a, b, c, dist in pairs:
        key = {(1,): 'dom-owncls', (2, 'dd'): 'dom-dom',
               (2, 'cc'): 'cls-cls-samedom', (3,): 'dom-foreigncls',
               (4,): 'cls-cls-crossdom'}.get(
            (dist,) if dist in (1, 3) else
            (2, 'dd' if a[0] == 'dom' else 'cc') if dist == 2 else (4,))
        if key is None:
            key = 'other'
        g.setdefault(key, []).append(float(c))
    return {k: dict(mean=float(np.mean(v)), n=len(v),
                    med=float(np.median(v))) for k, v in g.items()}


# --------------------------------------------------------------------- main
def main():
    t0 = time.time()
    all_meta = {}
    for tag, mod_name in MODELS:
        log(f'=== {tag} ({mod_name}) ===')
        all_meta[tag] = run_model(tag, mod_name)
        log(f'{tag} done ({time.time() - t0:.0f}s)')
    save_lines()
    # verdict: pure offline from frozen npz (采集->写盘->判决->再写盘)
    rep = dict(t_start=time.strftime('%Y-%m-%d %H:%M:%S'),
               frozen=dict(seed=SEED, n_perm=N_PERM, n_perm_q3=N_PERM_Q3,
                           layers=LAYERS, primary='L39 last column'),
               material_token_lens=all_meta)
    for tag in ('glm', 'qwen'):
        st, meta = load_model_bundle(tag)
        bundle = slice_states(st, meta, LAYERS - 1)
        rep[tag] = verdict_from_states(bundle, HIER, layer=LAYERS - 1)
        del st
    rep['verdict'] = rep['glm']['verdict']
    rep['verdict_qwen'] = rep['qwen']['verdict']
    rep['wall_min'] = round((time.time() - t0) / 60, 1)
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1, default=float)
    save_lines()
    log(f'REPORT {rep["verdict"]} qwen={rep["verdict_qwen"]} '
        f'wall={rep["wall_min"]}min')
    return rep


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'main'], required=True)
    args = ap.parse_args()
    if args.stage == 'selftest':
        selftest()
    else:
        main()
