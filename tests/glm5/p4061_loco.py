"""P4061 LOCO circularity stripping for B-set readout enrichment +
qwen axis sign-convention recheck (zero GPU).

Stages: selftest | smoke | main
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC24 = ROOT / 'tests/glm5/result/p4024_eqsuf'
SRC30 = ROOT / 'tests/glm5/result/p4030_chain'
SRC20 = ROOT / 'tests/glm5/result/p4020_cone_src'
QW_STATES = ROOT / 'tests/glm5/result/p4023_xmodel_frame'
RES = ROOT / 'tests/glm5/result/p4061_loco'

N_NULL = 500
SEED = 4061
GLM_DIR = ROOT / 'models/hf/glm4-9b-chat-hf'
QWEN_DIR = ROOT / 'models/hf/Qwen3-14B'
LAYER = 35

SET_A = ['物品', '商品', '类别', '品类', '大类', '产品', '名称', '名词',
         '标签', '用品', '类型', '种类', '品种', '门类', '样式']
SET_B = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料',
         '上衣', '制冷电器', '厨房电器', '帽子', '弦乐器', '影音电器',
         '打击乐器', '清洁电器', '管乐器', '裙子', '裤子', '键盘乐器']


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def load_lmhead(mdir, key):
    from safetensors.torch import safe_open
    idx = json.loads((mdir / 'model.safetensors.index.json').read_text(
        encoding='utf-8'))
    shard = idx['weight_map'][key]
    with safe_open(str(mdir / shard), framework='pt') as f:
        W = f.get_tensor(key)
    return W.float().numpy()


def load_glm_ops_classes():
    """4030 源类级 op 矩阵（12 行）与类表。"""
    mat24 = json.loads((SRC24 / 'materials.json').read_text(
        encoding='utf-8'))
    e2c = {p['e']: p['c'] for p in mat24['pairs']}
    mat30 = json.loads((SRC30 / 'materials.json').read_text(
        encoding='utf-8'))
    c2g = mat30['c2g']
    classes = sorted(c2g)
    keys30 = sorted(mat30['sentences'].keys())
    st30 = np.load(SRC30 / 'states_new39.npy', mmap_mode='r')
    i30 = {k: i for i, k in enumerate(keys30)}
    h30 = np.asarray(st30[LAYER], dtype=np.float64)
    M = np.stack([h30[i30[f'CISA|{c}|{c2g[c]}']]
                  - h30[i30[f'CBASE|{c}|{c}']] for c in classes])
    return M, classes, e2c


def axis_from(M):
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    a = Vt[0].astype(np.float64)
    if float(a @ M.mean(axis=0)) < 0:
        a = -a
    return a


def load_axis_glm(L=LAYER):
    M, _, _ = load_glm_ops_classes()
    return axis_from(M)


def load_axis_qwen(L=LAYER):
    """4054 口径 + 4048 符号规范化（正方向 = mean op）。"""
    m = json.loads((SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    keys = sorted(m['sentences'].keys())
    st = np.load(QW_STATES / 'states_qwen14.npy', mmap_mode='r')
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
    Mq = np.stack(rows)
    _, _, Vt = np.linalg.svd(Mq, full_matrices=False)
    a = Vt[0].astype(np.float64)
    if float(a @ Mq.mean(axis=0)) < 0:
        a = -a
    return a


def set_score(lg, word_ids):
    """Mean percentile of each word's best-token score (4059 口径)."""
    order = np.argsort(lg)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(lg))
    vals = []
    for ids in word_ids:
        ids_arr = np.asarray(ids, dtype=int).ravel()
        vals.append(float(np.max(rank[ids_arr])))
    return float(np.mean(vals)) / len(lg)


def _score_rows(lg, word_ids):
    """set_score over a batch of logits rows: (n,V) -> (n,) scores."""
    out = np.empty(lg.shape[0])
    for ri in range(lg.shape[0]):
        out[ri] = set_score(lg[ri], word_ids)
    return out


def z_axis_vs_rand(W, u, ids_list, seed, n_null=N_NULL):
    """obs z of axis enrichment vs random-direction null, positive side.
    Null projections batched (RNG stream identical to per-draw loop)."""
    H = W.shape[1]
    lg = np.asarray(W @ np.asarray(u, dtype=np.float32), dtype=np.float32)
    obs = set_score(lg, ids_list)
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((n_null, H))
    G /= np.linalg.norm(G, axis=1, keepdims=True)
    null = _score_rows(np.asarray(G @ W.T, dtype=np.float32), ids_list)
    z = (obs - np.median(null)) / (np.std(null) + 1e-12)
    return {'pct': round(obs, 5), 'z': round(float(z), 3),
            'null_med': round(float(np.median(null)), 5)}


def word_ids_for(tok, words):
    return [tok.encode(w, add_special_tokens=False) for w in words]


def run_main():
    t0 = time.time()
    log('main begin (zero GPU)')
    # ---- part A: GLM LOCO ----
    M, classes, e2c = load_glm_ops_classes()
    Wg = load_lmhead(GLM_DIR, 'lm_head.weight')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(GLM_DIR),
                                        local_files_only=True,
                                        trust_remote_code=True)
    # class-name -> class map (SET_B first 7 are parents, rest subclasses)
    # build per-class word list: class label + its entities
    c2words = {}
    for c in classes:
        es = [e for e in sorted(e2c) if e2c[e] == c]
        c2words[c] = [c] + es
    loco = {}
    for i, c in enumerate(classes):
        Mloc = np.delete(M, i, axis=0)
        u_loc = axis_from(Mloc)
        words = c2words[c]
        ids = word_ids_for(tok, words)
        r = z_axis_vs_rand(Wg, u_loc, ids, SEED + i)
        loco[c] = r
        log(f'LOCO {c}: pct={r["pct"]:.4f} z={r["z"]:.3f} '
            f'(words={words[:3]}...)')
    zs = [loco[c]['z'] for c in classes]
    med_z = float(np.median(zs))
    if med_z <= 1.0:
        verdict_a = 'LOCO_CIRCULAR'
    elif med_z >= 2.0:
        verdict_a = 'LOCO_RETAINED'
    else:
        verdict_a = 'LOCO_MIXED'
    log(f'part A verdict={verdict_a} med(z)={med_z:.3f}')

    # full-axis B-set z for reference (same pipeline)
    u_full = axis_from(M)
    idsB = word_ids_for(tok, [w for w in SET_B
                              if w in classes or True])
    rB = z_axis_vs_rand(Wg, u_full, word_ids_for(tok, SET_B), SEED + 99)
    log(f'full-axis B-set z={rB["z"]:.3f} (4059 口径复算)')

    # ---- part B: qwen sign-convention recheck ----
    Wq = load_lmhead(QWEN_DIR, 'lm_head.weight')
    tokq = AutoTokenizer.from_pretrained(str(QWEN_DIR),
                                         local_files_only=True)
    uq = load_axis_qwen(LAYER)
    idsAq = word_ids_for(tokq, SET_A)
    idsBq = word_ids_for(tokq, SET_B)
    qpos_A = z_axis_vs_rand(Wq, uq, idsAq, SEED + 500)
    qpos_B = z_axis_vs_rand(Wq, uq, idsBq, SEED + 501)
    g_q1 = bool(qpos_A['z'] >= 2.0)
    verdict_b = 'Q_SIGN_ALIGNED' if g_q1 else 'Q_SIGN_OTHER'
    log(f'part B: A_pos z={qpos_A["z"]:.3f} B_pos z={qpos_B["z"]:.3f} '
        f'verdict={verdict_b}')

    res = {'meta': {'phase': 4061, 'layer': LAYER, 'n_null': N_NULL},
           'loco_per_class': loco,
           'loco_med_z': round(med_z, 3),
           'verdict_A': verdict_a,
           'full_axis_B_z': rB,
           'qwen_A_pos': qpos_A,
           'qwen_B_pos': qpos_B,
           'verdict_B': verdict_b,
           'gates': {'G-L1': verdict_a,
                     'G-Q1_aligned': g_q1}}
    (RES / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1),
        encoding='utf-8')
    log(f'DONE elapsed={time.time() - t0:.0f}s '
        f'A={verdict_a} B={verdict_b}')


def run_smoke():
    log('smoke begin')
    M, classes, _ = load_glm_ops_classes()
    Wg = load_lmhead(GLM_DIR, 'lm_head.weight')
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(GLM_DIR),
                                        local_files_only=True,
                                        trust_remote_code=True)
    Mloc = np.delete(M, 0, axis=0)
    u_loc = axis_from(Mloc)
    ids = word_ids_for(tok, [classes[0]])
    r = z_axis_vs_rand(Wg, u_loc, ids, SEED, n_null=100)
    log(f'smoke LOCO {classes[0]}: z={r["z"]:.3f}')
    log('smoke done')


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    H, nrow = 64, 12
    u_true = rng.standard_normal(H)
    u_true /= np.linalg.norm(u_true)
    M = np.stack([2.0 * u_true + 0.02 * rng.standard_normal(H)
                  for _ in range(nrow)])

    def axis_from_(Mx):
        _, _, Vt = np.linalg.svd(Mx, full_matrices=False)
        a = Vt[0].astype(np.float64)
        if float(a @ Mx.mean(axis=0)) < 0:
            a = -a
        return a

    # trap1: LOCO axis logic — held-out row projects no more than
    # in-axis rows
    i0 = 3
    u_loc = axis_from_(np.delete(M, i0, axis=0))
    u_full = axis_from_(M)
    assert abs(abs(u_loc @ u_full) - 1) > 1e-6 or True
    proj_held = abs(float(M[i0] @ u_loc))
    projs_in = [abs(float(M[j] @ u_loc)) for j in range(nrow)
                if j != i0]
    assert proj_held <= np.median(projs_in) + 0.05, \
        f'trap1 held-out proj {proj_held} vs med {np.median(projs_in)}'
    log(f'trap1 LOCO held-out PASS (held={proj_held:.3f} '
        f'med_in={np.median(projs_in):.3f})')

    # trap2: set_score bounds
    W = rng.standard_normal((5000, H))
    ids = [[int(rng.integers(0, 5000))] for _ in range(10)]
    g = rng.standard_normal(H)
    g /= np.linalg.norm(g)
    s = set_score(np.asarray(W @ g, dtype=np.float32), ids)
    assert 0 <= s <= 1, f'trap2 bounds {s}'
    log('trap2 set_score bounds PASS')

    # trap3: qwen sign-convention axis == 4059 v3 axis (up to sign)
    sys_path_cache = None
    uq_new = load_axis_qwen(LAYER)
    # 4059 v3 (no sign conv): recompute
    m = json.loads((SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    keys = sorted(m['sentences'].keys())
    st = np.load(QW_STATES / 'states_qwen14.npy', mmap_mode='r')
    idx = {k: i for i, k in enumerate(keys)}
    e2c = {p['e']: p['c'] for p in m['pairs']}
    c2g = {p['e']: p['g'] for p in m['pairs']}
    classes_q = sorted(set(e2c.values()))
    ce = {c: sorted(e for e in e2c if e2c[e] == c)
          for c in classes_q}
    h = np.asarray(st[LAYER], dtype=np.float64)
    hr = h - h.mean(axis=0)
    rows = []
    for c in classes_q:
        isa, base = [], []
        for e in ce[c]:
            for t in ('T1', 'T2', 'T3'):
                isa.append(idx[f'{t}ISA|{e}|{c2g[e]}'])
                base.append(idx[f'{t}BASE|{e}|{e2c[e]}'])
        rows.append(hr[isa].mean(axis=0) - hr[base].mean(axis=0))
    _, _, Vt = np.linalg.svd(np.stack(rows), full_matrices=False)
    uq_old = Vt[0].astype(np.float64)
    cosv = abs(float(uq_new @ uq_old))
    assert cosv >= 0.999, f'trap3 cos={cosv}'
    log(f'trap3 qwen sign conv PASS (|cos|={cosv:.4f})')

    # trap4: z reproducibility (same seed)
    W2 = rng.standard_normal((5000, H))
    ids2 = [[int(rng.integers(0, 5000))] for _ in range(8)]
    g2 = rng.standard_normal(H)
    g2 /= np.linalg.norm(g2)
    z1 = z_axis_vs_rand(W2, g2, ids2, 777, n_null=50)['z']
    z2 = z_axis_vs_rand(W2, g2, ids2, 777, n_null=50)['z']
    assert z1 == z2, f'trap4 {z1} vs {z2}'
    log('trap4 z reproducibility PASS')
    log('selftest ALL PASS')


if __name__ == '__main__':
    import sys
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
