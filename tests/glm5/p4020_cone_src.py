# -*- coding: utf-8 -*-
"""P4020: cone source dissection -- entity signal vs paraphrase noise.
GLM4-9B, L34 main readout, all layers saved.

Prereg: research/glm5/docs/P4020_CONE_SRC_PREREG_v1.md
Materials: tests/glm5/result/p4020_cone_src/materials.json (frozen)
Gates: G-C1 (noise floor < cone width, MW permutation), G-C2 (entity SS
> residual SS in >= 9/12 classes, binomial).
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3962_d2_qwen14_cross import build_batch       # noqa: E402

OUT = Path('tests/glm5/result/p4020_cone_src')
MAT_DIR = Path('tests/glm5/result/p4020_cone_src')
N_LAYERS = 40
MAIN_LAYER = 34
BATCH = 32
N_PERM = 2000
RNG_SEED = 40202
TEMPLATES = ['T1', 'T2', 'T3']


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- utils
def mu_cos(pred, true):
    pn = pred / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True),
                           1e-12)
    tn = true / np.maximum(np.linalg.norm(true, axis=1, keepdims=True),
                           1e-12)
    return float((pn * tn).sum(1).mean())


def angle_deg(a, b):
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)
                              + 1e-12))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def project_out(v, basis):
    """Orthogonal projection of v onto complement of basis rows."""
    if len(basis) == 0:
        return v
    B = np.array(basis)
    q, _ = np.linalg.qr(B.T)
    return v - q @ (q.T @ v)


def nested_ss(rows, idx_a, idx_b):
    """Two-factor sequential SS: mu -> A -> B -> residual.
    rows: (n, d); idx_a/idx_b: group labels. Returns ss_mu, ss_a, ss_b,
    ss_res (sequential, A then B entered after)."""
    X = np.array(rows)
    m = X.mean(0)
    ss_mu = float(((X - m) ** 2).sum())
    # factor A: group means
    resid_a = []
    ss_a = 0.0
    lab_a = sorted(set(idx_a))
    means_a = {}
    for a in lab_a:
        rows_a = X[[i for i, x in enumerate(idx_a) if x == a]]
        means_a[a] = rows_a.mean(0)
        ss_a += float(((rows_a - means_a[a]) ** 2).sum())
        resid_a.append(rows_a - means_a[a])
    R = np.vstack(resid_a)
    ss_b = 0.0
    resid_b = []
    for bi in sorted(set(idx_b)):
        rows_b = R[[i for i, x in enumerate(idx_b) if x == bi]]
        if len(rows_b) > 1:
            mb = rows_b.mean(0)
            ss_b += float(((rows_b - mb) ** 2).sum())
            resid_b.append(rows_b - mb)
        else:
            resid_b.append(rows_b)
    RB = np.vstack(resid_b)
    ss_res = float(((RB - RB.mean(0)) ** 2).sum()) if len(RB) > 1 else \
        float((RB ** 2).sum())
    return ss_mu, ss_mu - ss_a, ss_a - ss_b, ss_res


# --------------------------------------------------------------- capture
def capture_states(model, seqs_ids):
    t = model.t
    pad = model.tok.pad_token_id
    N = len(seqs_ids)
    st_all = []
    with t.no_grad():
        for st in range(0, N, BATCH):
            chunk = seqs_ids[st:st + BATCH]
            nn = len(chunk)
            ids, vb, pos, mask, width = build_batch(chunk, pad, 'cuda')
            assert bool(vb[:, width - 1].all()) and bool(
                vb[:, width - 2].all()), 'tail cols not all content'
            r1 = width - 2
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            cap = []
            for b in range(N_LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    out = pp + layer.mlp.down_proj(hh)
                    xb = out
                cap.append(out[range(nn), r1].float().cpu().numpy())
            st_all.append(np.stack(cap))
            print(f'packet {st // BATCH + 1}/{(N + BATCH - 1) // BATCH}',
                  flush=True)
    return np.concatenate(st_all, axis=1)


# ------------------------------------------------------------- pipeline
def run_pipeline(mat, states, smoke=False):
    L = MAIN_LAYER
    S = {k: states[L, i] for k, i in mat['index'].items()}
    Sl = {k: states[:, i] for k, i in mat['index'].items()}
    pairs = mat['pairs']
    have_e = {k.split('|')[1] for k in mat['index']}
    pairs = [p for p in pairs if p['e'] in have_e]   # smoke filter
    es = sorted({p['e'] for p in pairs})
    e2c = {p['e']: p['c'] for p in pairs}
    classes = sorted({p['c'] for p in pairs})

    # deltas per (tpl, entity)
    D = {f'{p["tpl"]}|{p["e"]}':
         S[f'{p["tpl"]}ISA|{p["e"]}|{p["g"]}']
         - S[f'{p["tpl"]}BASE|{p["e"]}|{p["c"]}'] for p in pairs}

    # cone angles: T1, within class, cross entity
    cone = []
    cone_cls = []
    for c in classes:
        ce = [e for e in es if e2c[e] == c]
        for i in range(len(ce)):
            for j in range(i + 1, len(ce)):
                cone.append(angle_deg(D[f'T1|{ce[i]}'], D[f'T1|{ce[j]}']))
                cone_cls.append(c)
    # noise floor: same entity, T1 vs T2/T3
    noise = []
    for e in es:
        for tk in ('T2', 'T3'):
            noise.append(angle_deg(D[f'T1|{e}'], D[f'{tk}|{e}']))
    res = {'cone_med_deg': float(np.median(cone)),
           'noise_med_deg': float(np.median(noise)),
           'n_cone': len(cone), 'n_noise': len(noise)}

    # G-C1: MW-type permutation on pooled angles
    pooled = np.array(cone + noise)
    is_cone = np.array([True] * len(cone) + [False] * len(noise))
    obs = float(np.median(pooled[is_cone]) - np.median(pooled[~is_cone]))
    rng = np.random.default_rng(RNG_SEED)
    cnt = 0
    for _ in range(N_PERM):
        idx = rng.permutation(len(pooled))
        if np.median(pooled[idx[is_cone]]) \
                - np.median(pooled[idx[~is_cone]]) >= obs:
            cnt += 1
    # p-value for "noise < cone": observed direction is cone - noise > 0;
    # null flips labels. count how often permuted cone-noise >= obs is the
    # upper tail of the label permutation null.
    p_c1 = (cnt + 1) / (N_PERM + 1)
    res['g_C1'] = {
        'obs_gap_deg': obs, 'p_perm': p_c1,
        'pass': bool(res['noise_med_deg'] < res['cone_med_deg']
                     and p_c1 < 0.05)}

    # G-C2: per-class sequential SS (template then entity)
    be_gt_eps = []
    ss_detail = []
    for c in classes:
        ce = [e for e in es if e2c[e] == c]
        rows, ia, ib = [], [], []
        for tk in TEMPLATES:
            for e in ce:
                rows.append(D[f'{tk}|{e}'])
                ia.append(tk)
                ib.append(e)
        _, ss_tpl, ss_e, ss_eps = nested_ss(rows, ia, ib)
        be_gt_eps.append(ss_e > ss_eps)
        ss_detail.append({'class': c, 'ss_template': float(ss_tpl),
                          'ss_entity': float(ss_e),
                          'ss_residual': float(ss_eps)})
    n_pos = int(sum(be_gt_eps))
    from math import comb
    p_binom = sum(comb(12, k) for k in range(n_pos, 13)) / 2 ** 12
    res['g_C2'] = {
        'n_entity_gt_resid': n_pos, 'of': 12,
        'p_binom_one_sided': p_binom,
        'per_class': ss_detail,
        'pass': bool(n_pos >= 9 and p_binom < 0.05)}
    res['verdict'] = ('CONE_ENTITY_SIGNAL'
                      if res['g_C1']['pass'] and res['g_C2']['pass']
                      else 'CONE_NOISE_HEAVY' if not res['g_C1']['pass']
                      else 'CONE_ENTITY_WEAK')
    return res


# -------------------------------------------------------------- modes
def selftest():
    assert abs(angle_deg(np.array([1., 0]), np.array([0., 1.])) - 90.0) \
        < 0.1
    assert abs(angle_deg(np.array([1., 0]), np.array([1., 0]))) < 0.01
    # nested_ss: construct data with known structure
    rng = np.random.default_rng(0)
    rows = []
    ia, ib = [], []
    for a in ('x', 'y'):
        for b in ('p', 'q', 'r'):
            base = (np.array([1.0, 0]) if a == 'x' else np.array([0, 1.0])) \
                * 10 + (np.array([5, 5]) if b == 'p' else np.array([0, 0]))
            rows.append(base + rng.normal(scale=0.01, size=2))
            ia.append(a)
            ib.append(b)
    _, ss_a, ss_b, ss_r = nested_ss(rows, ia, ib)
    assert ss_a > ss_b > ss_r, (ss_a, ss_b, ss_r)
    # projection tripwire: project [3,4] out of e1 -> [0,4]
    v = np.array([3.0, 4.0])
    r2 = project_out(v, np.eye(2)[:1])
    assert abs(np.linalg.norm(r2) - 4.0) < 1e-9
    assert abs(r2[0]) < 1e-9 and abs(r2[1] - 4.0) < 1e-9
    h = sha256(MAT_DIR / 'materials.json')
    print('selftest ok (materials sha256', h[:16], ')', flush=True)
    mat = json.loads((MAT_DIR / 'materials.json').read_text(
        encoding='utf-8'))
    assert len(mat['sentences']) == 216
    m12 = json.loads((Path('tests/glm5/result/p4012_t3_expand')
                      / 'materials.json').read_text(encoding='utf-8'))
    used = {d['e'] for d in m12['fit']} | {d['e'] for d in m12['lock']}
    new = {e for es in mat['new_entities'].values() for e in es}
    assert not (new & used) and len(new) == 36
    # tail structure under GLM tokenizer
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('models/hf/glm4-9b-chat-hf',
                                        local_files_only=True)
    bad = 0
    for k, st_ in mat['sentences'].items():
        ids = tok.encode(st_, add_special_tokens=False)
        if tok.decode([ids[-2]]) not in st_[:-1]:
            bad += 1
    assert bad == 0, f'tail violations: {bad}'
    print('tail structure ok (glm tokenizer)', flush=True)


def main(smoke=False):
    t0 = time.time()
    from kv_bf_glm9 import Engine
    mat = json.loads((MAT_DIR / 'materials.json').read_text(
        encoding='utf-8'))
    S = mat['sentences']
    keys = sorted(S.keys())
    if smoke:
        # keep 3 entities x full template grid
        keep_e = sorted({p['e'] for p in mat['pairs']})[:3]
        keys = sorted(k for k in keys
                      if k.split('|')[1] in keep_e)
        assert len(keys) < 40
    model = Engine()
    seqs = [model.tok.encode(S[k], add_special_tokens=False)
            for k in keys]
    print(f'forward {len(seqs)} sentences (smoke={smoke})', flush=True)
    states = capture_states(model, seqs)
    assert states.shape == (N_LAYERS, len(keys), model.width), states.shape
    mat['index'] = {k: i for i, k in enumerate(keys)}
    res = run_pipeline(mat, states, smoke=smoke)
    res['meta'] = {'mode': 'smoke' if smoke else 'main',
                   'n_sentences': len(keys), 'model': 'GLM4-9B',
                   'main_layer': MAIN_LAYER,
                   'prereg': 'P4020_CONE_SRC_PREREG_v1.md',
                   't_start': time.strftime('%Y-%m-%d %H:%M:%S',
                                            time.localtime(t0))}
    tag = 'smoke' if smoke else 'main'
    (OUT / f'report_{tag}.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float),
        encoding='utf-8')
    if not smoke:
        np.save(OUT / 'states_all_layers.npy', states)
    show = ['verdict', 'cone_med_deg', 'noise_med_deg', 'g_C1', 'g_C2']
    print(json.dumps({k: res.get(k) for k in show},
                     ensure_ascii=False, indent=1, default=float))
    print(f'wall {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
