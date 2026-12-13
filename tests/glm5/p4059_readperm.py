"""P4059 category-word readout enrichment with random-direction null
(GLM + qwen, zero GPU).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'tests/glm5/result/p4059_readperm'
SEED = 4059
N_NULL = 500

SET_A = ['物品', '商品', '类别', '品类', '大类', '产品', '名称', '名词',
         '标签', '用品', '类型', '种类', '品种', '门类', '样式']
SET_B = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料',
         '上衣', '制冷电器', '厨房电器', '帽子', '弦乐器', '影音电器',
         '打击乐器', '清洁电器', '管乐器', '裙子', '裤子', '键盘乐器']

MODELS = {
    'glm': {'dir': ROOT / 'models/hf/glm4-9b-chat-hf',
            'key': 'lm_head.weight',
            'states': ROOT / 'tests/glm5/result/p4024_eqsuf',
            'layer': 35, 'obs_side': 'pos', 'axis': 'glm'},
    'qwen': {'dir': ROOT / 'models/hf/Qwen3-14B',
             'key': 'lm_head.weight',
             'states': ROOT / 'tests/glm5/result/p4023_xmodel_frame',
             'layer': 35, 'obs_side': 'neg', 'axis': 'qwen'},
}


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def load_lmhead(mdir, key):
    from safetensors.torch import safe_open
    idx = json.loads((mdir / 'model.safetensors.index.json')
                     .read_text(encoding='utf-8'))['weight_map']
    shard = mdir / idx[key]
    with safe_open(str(shard), framework='pt') as f:
        W = f.get_tensor(key)
    return W.float().numpy()


def load_axis_glm(L=35):
    """4048 冻结口径内联复刻：4030 源类级 CISA-CBASE op 矩阵 SVD Vt[0]。
    selftest trap2 对照 4048 冻结报告验证一致性。"""
    SRC24 = ROOT / 'tests/glm5/result/p4024_eqsuf'
    SRC30 = ROOT / 'tests/glm5/result/p4030_chain'
    mat24 = json.loads((SRC24 / 'materials.json').read_text(
        encoding='utf-8'))
    e2c = {p['e']: p['c'] for p in mat24['pairs']}
    mat30 = json.loads((SRC30 / 'materials.json').read_text(
        encoding='utf-8'))
    c2g = mat30['c2g']
    classes = sorted(c2g)
    ce = {c: sorted(e for e in e2c if e2c[e] == c) for c in classes}
    keys30 = sorted(mat30['sentences'].keys())
    st30 = np.load(SRC30 / 'states_new39.npy', mmap_mode='r')
    i30 = {k: i for i, k in enumerate(keys30)}
    h30 = np.asarray(st30[L], dtype=np.float64)
    M = np.stack([h30[i30[f'CISA|{c}|{c2g[c]}']]
                  - h30[i30[f'CBASE|{c}|{c}']] for c in classes])
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    a = Vt[0].astype(np.float64)
    # 4048 sign convention: positive = shared jump direction (mean op)
    if float(a @ M.mean(axis=0)) < 0:
        a = -a
    return a


def load_axis_qwen(L=35):
    m = json.loads((ROOT / 'tests/glm5/result/p4020_cone_src/'
                    'materials.json').read_text(encoding='utf-8'))
    keys = sorted(m['sentences'].keys())
    st = np.load(MODELS['qwen']['states'] / 'states_qwen14.npy',
                 mmap_mode='r')
    idx = {k: i for i, k in enumerate(keys)}
    e2c = {p['e']: p['c'] for p in m['pairs']}
    c2g = {p['e']: p['g'] for p in m['pairs']}
    classes = sorted(set(e2c.values()))
    ce = {c: sorted(e for e in e2c if e2c[e] == c) for c in classes}
    h = np.asarray(st[L], dtype=np.float64)
    hr = h - h.mean(axis=0)
    rows = []
    for c in classes:
        isa, base = [], []
        for e in ce[c]:
            for t in ('T1', 'T2', 'T3'):
                isa.append(idx[f'{t}ISA|{e}|{c2g[e]}'])
                base.append(idx[f'{t}BASE|{e}|{e2c[e]}'])
        rows.append(hr[isa].mean(axis=0) - hr[base].mean(axis=0))
    _, _, Vt = np.linalg.svd(np.stack(rows), full_matrices=False)
    return Vt[0].astype(np.float64)


def set_score(lg, word_ids):
    """Mean percentile (fraction of vocab below) of each word's best
    token score. Higher = more enriched toward +logit side."""
    order = np.argsort(lg)            # ascending
    rank = np.empty_like(order)
    rank[order] = np.arange(len(lg))
    vals = []
    for ids in word_ids:
        ids_arr = np.asarray(ids, dtype=int).ravel()
        vals.append(float(np.max(rank[ids_arr])))   # best token
    return float(np.mean(vals)) / len(lg)


T0 = [time.time()]


def z_enrich_pair(W, u, ids_list, seed, n_null=N_NULL):
    """z of axis enrichment vs random-direction null for multiple
    word sets in ONE null loop (scores computed jointly)."""
    H = W.shape[1]
    rng = np.random.default_rng(seed)
    # obs
    outs = []
    for sign in (1.0, -1.0):
        lg = np.asarray(W @ np.asarray(sign * u, dtype=np.float32),
                        dtype=np.float32)
        outs.append([set_score(lg, ids) for ids in ids_list])
    # null: n_null directions x 2 signs, all word sets
    null = {0: [], 1: []}
    for i in range(n_null):
        g = rng.standard_normal(H)
        g /= np.linalg.norm(g)
        for si, sign in enumerate((1.0, -1.0)):
            lg = np.asarray(W @ np.asarray(sign * g, dtype=np.float32),
                            dtype=np.float32)
            null[si].append([set_score(lg, ids) for ids in ids_list])
        if (i + 1) % 100 == 0:
            log(f'  null {i + 1}/{n_null} '
                f'elapsed={time.time() - T0[0]:.0f}s')
    res = {}
    wnames = ('A', 'B')[:len(ids_list)]
    for wi, wname in enumerate(wnames):
        for si, side in enumerate(('pos', 'neg')):
            obs = outs[si][wi]
            arr = np.asarray([n[wi] for n in null[si]])
            z = (obs - np.median(arr)) / (np.std(arr) + 1e-12)
            res[f'{wname}_{side}'] = {'pct': round(obs, 5),
                                      'z': round(float(z), 3),
                                      'null_med':
                                          round(float(np.median(arr)),
                                                4)}
    return res


def run_main():
    t0 = time.time()
    T0[0] = t0
    log('main begin (zero GPU)')
    from transformers import AutoTokenizer
    res = {'meta': {'phase': 4059, 'n_null': N_NULL,
                    'setA': SET_A, 'setB': SET_B}}
    gates = {}
    for name, cfg in MODELS.items():
        W = load_lmhead(cfg['dir'], cfg['key'])
        log(f'{name} lm_head loaded {W.shape} '
            f'{time.time() - t0:.0f}s')
        tok = AutoTokenizer.from_pretrained(
            str(cfg['dir']), local_files_only=True,
            trust_remote_code=True)
        u = (load_axis_glm(cfg['layer']) if cfg['axis'] == 'glm'
             else load_axis_qwen(cfg['layer']))
        assert u.shape[0] == W.shape[1], (u.shape, W.shape)
        idsA = [tok.encode(w, add_special_tokens=False) for w in SET_A]
        idsB = [tok.encode(w, add_special_tokens=False) for w in SET_B]
        row = z_enrich_pair(W, u, [idsA, idsB],
                            SEED + (0 if name == 'glm' else 1))
        for k, v in row.items():
            log(f'{name} {k}: pct={v["pct"]:.4f} z={v["z"]:.3f}')
        res[name] = row
        gates[name] = {
            'G-' + ('R1' if name == 'glm' else 'R2'):
                bool(row[f'A_{cfg["obs_side"]}']['z'] >= 2),
            'G-R3': bool(max(row['B_pos']['z'],
                             row['B_neg']['z']) < 2)}
    g1 = gates['glm']['G-R1']
    g2 = gates['qwen']['G-R2']
    g3 = gates['glm']['G-R3'] and gates['qwen']['G-R3']
    if g1 and g2 and g3:
        verdict = 'READOUT_CATEGORY_CROSS_MODEL'
    elif (g1 and g3) or (g2 and g3):
        verdict = 'READOUT_CATEGORY_ONE_MODEL'
    elif not g3:
        verdict = 'READOUT_CLASSWORDS'
    else:
        verdict = 'NO_ENRICHMENT'
    res['gates'] = gates
    res['verdict'] = verdict
    res['elapsed_s'] = round(time.time() - t0, 1)
    (RES / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1),
        encoding='utf-8')
    log(f'verdict={verdict} gates={gates} elapsed={res["elapsed_s"]}s')


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    V, H = 5000, 64
    W = rng.standard_normal((V, H))
    # fake tokenizer: fixed random ids per word
    ids_map = {w: [int(rng.integers(0, V))]
               for w in SET_A + SET_B}
    idsA = [ids_map[w] for w in SET_A]
    g = rng.standard_normal(H)
    g /= np.linalg.norm(g)
    # baseline: z near 0 on untouched W
    r0 = z_enrich_pair(W, g, [idsA], SEED + 2, n_null=200)
    assert abs(r0['A_pos']['z']) < 3, f'trap1 null z={r0}'
    # planted: set-A rows REPLACED by g (+ small noise) -> strong
    # alignment with u=g, row norms unchanged (null unpolluted)
    for w in SET_A:
        W[ids_map[w][0]] = g + 0.05 * rng.standard_normal(H)
    r1 = z_enrich_pair(W, g, [idsA], SEED + 3, n_null=200)
    assert r1['A_pos']['z'] > 2, f'trap1 planted z={r1}'
    log('trap1 enrichment detection PASS')
    # trap2: scoring bounds
    lg = np.asarray(W @ g, dtype=np.float64)
    s = set_score(lg, idsA)
    assert 0 <= s <= 1
    log('trap2 scoring bounds PASS')
    # trap2b: GLM axis reproduces 4048 frozen report top1 pos token
    u35 = load_axis_glm(35)
    Wg = load_lmhead(MODELS['glm']['dir'], MODELS['glm']['key'])
    lg35 = Wg @ np.asarray(u35, dtype=np.float32)
    from transformers import AutoTokenizer
    tokg = AutoTokenizer.from_pretrained(
        str(MODELS['glm']['dir']), local_files_only=True,
        trust_remote_code=True)
    top1 = tokg.decode([int(np.argmax(lg35))]).strip()
    rep48 = json.loads((ROOT / 'tests/glm5/result/p4048_readout/'
                        'report_main.json').read_text(
                            encoding='utf-8'))
    ref1 = rep48['top50_deep_L35_pos'][0][1]
    assert top1 == ref1, f'trap2b top1 {top1!r} vs 4048 {ref1!r}'
    log(f'trap2b axis matches 4048 (top1={top1!r}) PASS')
    # trap3: null reproducibility
    z_a = z_enrich_pair(W, g, [idsA], 999, n_null=50)['A_pos']['z']
    z_b = z_enrich_pair(W, g, [idsA], 999, n_null=50)['A_pos']['z']
    assert z_a == z_b
    log('trap3 null reproducibility PASS')
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin')
    from transformers import AutoTokenizer
    for name in MODELS:
        tok = AutoTokenizer.from_pretrained(
            str(MODELS[name]['dir']), local_files_only=True,
            trust_remote_code=True)
        for w in ['物品', '上衣', '是一种']:
            ids = tok.encode(w, add_special_tokens=False)
            dec = [tok.decode([i]) for i in ids]
            log(f'{name} {w} -> {ids} {dec}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    if a.stage == 'selftest':
        run_selftest()
    elif a.stage == 'smoke':
        run_smoke()
    else:
        run_main()
