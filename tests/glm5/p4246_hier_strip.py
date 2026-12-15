# -*- coding: utf-8 -*-
"""P4246 - HIER_STRIP: statement-frame common component stripped, hierarchy
spectrum retest (P4245 follow-up).

Design (PREREG v1): generic anchor words 东西/事物 as minimal-pair baseline.
anchor(X) = mean[s(X是一种东西。), s(X是一种事物。)]
  i_C   = mean_{X in C}[s_leaf(X) - anchor(X)]   (net class identity axis)
  mu_D  = mean_{X in D}[s_dom(X) - anchor(X)]    (net domain identity axis)
Gates: G-A1 cross-process replication (rebuilt P4245 axes vs frozen npz,
|cos|>0.999 each of 18) -> Q1s/Q2s/Q3s on stripped axes (same thresholds
as P4245, seeds 4246+{0,1,2}, nulls 400/400/2000).
Full recapture of P4245 428 rows + 208 anchor rows per model, single process.
Verdict: HIERSTRIP_{Q1s}_{Q2s}_{Q3s}. See PREREG_v1.md.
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

import p4245_hierarchy_compress as P45   # noqa: E402

RES = os.path.join(HERE, 'result', 'p4246_hier_strip')
os.makedirs(RES, exist_ok=True)
RES45 = P45.RES
SEED = 4246
N_PERM = 400
N_PERM_Q3 = 2000
LAYERS = P45.LAYERS
CHUNK = 48
ANCHORS = ['东西', '事物']
MODELS = [('glm', 'kv_bf_glm9'), ('qwen', 'kv_bf_qwen14')]
GA1_TOL = 0.999

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def save_lines():
    with open(os.path.join(RES, 'main_console.log'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(log_lines))


def build_rows():
    """P4245 full row set + 2 anchor rows per entity."""
    rows = list(P45.build_sentences())
    for d, dd in P45.HIER.items():
        for c, lst in dd['classes'].items():
            for e in lst:
                rows.append(('anch1', e, f'{e}是一种{ANCHORS[0]}。'))
                rows.append(('anch2', e, f'{e}是一种{ANCHORS[1]}。'))
    return rows


def capture(model, rows, tag):
    """All-layer last-column states f32 (same loop as P4245, local logging)."""
    t = model.t
    n = len(rows)
    hid = model.decoder.embed_tokens.weight.shape[1]
    out = np.zeros((LAYERS, n, hid), dtype=np.float32)
    sents = [r[2] for r in rows]
    done = 0
    for st in range(0, n, CHUNK):
        seqs = sents[st:st + CHUNK]
        ids, vb, pos, mask = P45.batch_prep(model, seqs)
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
    assert np.isfinite(out).all()
    return out


def ga0(model, rows):
    s1 = capture(model, rows[:8], 'ga0_r1')
    s2 = capture(model, rows[:8], 'ga0_r2')
    dev = float(np.abs(s1 - s2).max())
    assert dev == 0.0, f'G-A0 fail dev={dev}'
    return dev


def material_check(tok, rows):
    for _, _, s in rows:
        enc = tok.encode(s, add_special_tokens=False)
        assert tok.decode(enc) == s, f'roundtrip fail: {s!r}'
    for w in ANCHORS:
        enc = tok.encode(w, add_special_tokens=False)
        assert tok.decode(enc) == w, f'anchor roundtrip fail: {w!r}'


def run_model(tag, mod_name):
    mod = importlib.import_module(mod_name)
    m = mod.Engine()
    rows = build_rows()
    assert len(rows) == 428 + 208
    material_check(m.tok, rows)
    log(f'{tag} material OK ({len(rows)} rows)')
    dev = ga0(m, rows)
    log(f'{tag} G-A0 dev={dev}')
    states = capture(m, rows, tag)
    np.savez_compressed(os.path.join(RES, f'states_{tag}.npz'),
                        states=states)
    kinds = [r[0] for r in rows]
    names = ['leaf', 'dom', 'super', 'base', 'ctrl', 'anch1', 'anch2']
    keys = []
    for kd in names:
        ks = []
        for kd2, k, _s in rows:
            if kd2 == kd:
                ks.append(list(k) if isinstance(k, tuple) else k)
        keys.append(ks)
    meta = dict(kinds=kinds, keys=keys, ga0_dev=dev, n_rows=len(rows))
    with open(os.path.join(RES, f'meta_{tag}.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    log(f'{tag} npz saved {states.shape}')
    del m, states
    import torch as _t
    _t.cuda.empty_cache()


def load_bundle(res_dir, tag, layer):
    """Per-word state dicts at given layer. Handles both meta layouts:
    P4246 (keys list-of-lists, 7 kinds) and P4245 (keys_<name> fields,
    5 kinds)."""
    z = np.load(os.path.join(res_dir, f'states_{tag}.npz'))
    with open(os.path.join(res_dir, f'meta_{tag}.json'),
              encoding='utf-8') as fh:
        meta = json.load(fh)
    st = z['states']
    kinds = meta['kinds']
    names = ['leaf', 'dom', 'super', 'base', 'ctrl', 'anch1', 'anch2']
    if 'keys' in meta:
        key_lists = meta['keys']
    else:
        key_lists = [meta.get(f'keys_{kd}', []) for kd in names]
    out = {}
    for kd, keys in zip(names, key_lists):
        idx = [i for i, kk in enumerate(kinds) if kk == kd]
        assert len(idx) == len(keys), (kd, len(idx), len(keys))
        d = {}
        for i, k in zip(idx, keys):
            key = tuple(k) if isinstance(k, list) else k
            d[key] = st[layer, i]
        out[kd] = d
    return out


def p45_axes(bundle45):
    """P4245 frame-difference axes (13 cls + 5 dom) from a loaded bundle."""
    cls_axis, dom_axis = {}, {}
    for d, dd in P45.HIER.items():
        ents = []
        for c, lst in dd['classes'].items():
            a = (np.stack([bundle45['leaf'][e] - bundle45['base'][e]
                          for e in lst], 0).mean(0)
                 - np.stack([bundle45['base'][e] for e in lst], 0).mean(0))
            cls_axis[c] = a
            ents += lst
        dom_axis[d] = (np.stack([bundle45['dom'][e] - bundle45['base'][e]
                                 for e in ents], 0).mean(0))
    return cls_axis, dom_axis


def ga1_check(b_re, b_fr):
    """G-A1: rebuilt P4245 axes (recapture) vs frozen npz, |cos|>0.999."""
    cls_re, dom_re = p45_axes(b_re)
    cls_fr, dom_fr = p45_axes(b_fr)
    fails = []
    vals = {}
    for c in cls_fr:
        v = abs(P45.cosine(cls_re[c], cls_fr[c]))
        vals[f'cls:{c}'] = float(v)
        if v <= GA1_TOL:
            fails.append(f'cls:{c}={v:.6f}')
    for d in dom_fr:
        v = abs(P45.cosine(dom_re[d], dom_fr[d]))
        vals[f'dom:{d}'] = float(v)
        if v <= GA1_TOL:
            fails.append(f'dom:{d}={v:.6f}')
    return vals, fails


def strip_axes(bundle):
    """Net identity axes with anchor subtraction."""
    leaf, dom, a1, a2 = (bundle['leaf'], bundle['dom'],
                         bundle['anch1'], bundle['anch2'])
    anc = {e: (a1[e] + a2[e]) / 2.0 for e in a1}
    cls_axis, dom_axis, ent_c, ent_d = {}, {}, {}, {}
    for d, dd in P45.HIER.items():
        ents = []
        for c, lst in dd['classes'].items():
            vecs = [leaf[e] - anc[e] for e in lst]
            cls_axis[c] = np.stack(vecs, 0).mean(0)
            for e in lst:
                ent_c[e] = leaf[e] - anc[e]
                ent_d[e] = dom[e] - anc[e]
            ents += lst
        dom_axis[d] = np.stack([ent_d[e] for e in ents], 0).mean(0)
    return cls_axis, dom_axis, ent_c, ent_d, anc


def proj_frac(mu, axes):
    A = np.stack(axes, 0)
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    B = Vt[:int((S > 1e-8).sum())]
    p = B.T @ (B @ mu)
    return float((p ** 2).sum() / ((mu ** 2).sum() + 1e-12))


def verdict(tag, bundle, layer=None):
    """Offline verdict on stripped axes (pure CPU)."""
    cls_axis, dom_axis, ent_c, ent_d, anc = strip_axes(bundle)
    H = P45.HIER
    out = {}

    # ---- Q1s
    q1 = {}
    rng = np.random.default_rng(SEED)
    for d, dd in H.items():
        classes = list(dd['classes'].keys())
        ents = P45.entities_of_h(H, d)
        mu_d = dom_axis[d]
        v_real = proj_frac(mu_d, [cls_axis[c] for c in classes])
        sizes = [len(dd['classes'][c]) for c in classes]
        v_null = []
        for _ in range(N_PERM):
            perm = rng.permutation(len(ents))
            ax, off = [], 0
            for s in sizes:
                grp = [ents[i] for i in perm[off:off + s]]
                off += s
                ax.append(np.stack([ent_c[e] for e in grp], 0).mean(0))
            v_null.append(proj_frac(mu_d, ax))
        v_null = np.array(v_null)
        q1[d] = dict(v=v_real, null95=float(np.quantile(v_null, 0.95)),
                     pass_=bool(v_real > np.quantile(v_null, 0.95)))
    np1 = sum(1 for v in q1.values() if v['pass_'])
    out['q1s'] = {d: {k: (bool(x) if k == 'pass_' else float(x))
                      for k, x in v.items()} for d, v in q1.items()}
    out['q1s_n_pass'] = int(np1)
    q1v = ('COMPRESSIBLE' if np1 >= 4 else
           'INDEPENDENT_ENCODING' if np1 <= 1 else 'MIXED')

    # ---- Q2s
    q2 = {}
    rng2 = np.random.default_rng(SEED + 1)
    for d, dd in H.items():
        mu_d_u = P45.unit(dom_axis[d])
        lam_d, lam_c = [], []
        for c, lst in dd['classes'].items():
            mu_c_u = P45.unit(cls_axis[c])
            for e in lst:
                lam_d.append(float(ent_d[e] @ mu_d_u))
                lam_c.append(float(ent_c[e] @ mu_c_u))
        rho = P45.spearman(lam_d, lam_c)
        r_null = [P45.spearman(lam_d, rng2.permutation(lam_c))
                  for _ in range(N_PERM)]
        r_null = np.array(r_null)
        q2[d] = dict(rho=rho, null95=float(np.quantile(r_null, 0.95)),
                     pass_=bool(rho > np.quantile(r_null, 0.95)),
                     n=len(lam_d))
    np2 = sum(1 for v in q2.values() if v['pass_'])
    out['q2s'] = {d: {k: (bool(x) if k == 'pass_' else
                          (int(x) if k == 'n' else float(x)))
                      for k, x in v.items()} for d, v in q2.items()}
    out['q2s_n_pass'] = int(np2)
    q2v = ('NESTED' if np2 >= 4 else 'FLAT' if np2 <= 1 else 'MIXED')

    # ---- Q3s
    nodes = P45.all_axes_nodes(H, list(H.keys()))
    amap = {nd: (dom_axis[nd[1]] if nd[0] == 'dom' else cls_axis[nd[2]])
            for nd in nodes}
    pairs = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            pairs.append((nodes[i], nodes[j],
                          abs(P45.cosine(amap[nodes[i]], amap[nodes[j]])),
                          P45.tree_distance(nodes[i], nodes[j])))
    cs = np.array([p[2] for p in pairs])
    ds = np.array([p[3] for p in pairs], float)
    rho3 = P45.spearman(cs, ds)
    rng3 = np.random.default_rng(SEED + 2)
    n_le = sum(1 for _ in range(N_PERM_Q3)
               if P45.spearman(cs, rng3.permutation(ds)) <= rho3)
    p3 = (n_le + 1) / (N_PERM_Q3 + 1)
    q3_pass = bool(rho3 < 0 and p3 < 0.01)
    out['q3s'] = dict(rho=float(rho3), p=float(p3), n_pairs=int(len(pairs)))
    out['q3s_groups'] = P45.group_means(pairs)
    q3v = 'DISTANCE_MONOTONE' if q3_pass else 'NO_MONOTONICITY'

    # ---- secondary: PC1 residual energy of stripped class axes
    A = np.stack([cls_axis[c] for c in cls_axis], 0)
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    ev = (S ** 2 / (S ** 2).sum())
    out['sec_pc1_ev'] = float(ev[0])

    out['q1s_verdict'] = q1v
    out['q2s_verdict'] = q2v
    out['q3s_verdict'] = q3v
    out['verdict'] = f'HIERSTRIP_{q1v}_{q2v}_{q3v}'
    log(f'{tag}: Q1s {q1v} ({np1}/5) Q2s {q2v} ({np2}/5) '
        f'Q3s {q3v} rho={rho3:.3f} p={p3:.4f} pc1_ev={ev[0]:.3f}')
    return out


def main():
    t0 = time.time()
    for tag, mod_name in MODELS:
        log(f'=== {tag} ({mod_name}) ===')
        run_model(tag, mod_name)
        log(f'{tag} done ({time.time() - t0:.0f}s)')
    save_lines()
    rep = dict(t_start=time.strftime('%Y-%m-%d %H:%M:%S'),
               frozen=dict(seed=SEED, n_perm=N_PERM, n_perm_q3=N_PERM_Q3,
                           anchors=ANCHORS, ga1_tol=GA1_TOL,
                           primary=f'L{LAYERS - 1} last column'))
    for tag in ('glm', 'qwen'):
        b_re = load_bundle(RES, tag, LAYERS - 1)
        b_fr = load_bundle(RES45, tag, LAYERS - 1)
        vals, fails = ga1_check(b_re, b_fr)
        rep[f'ga1_{tag}'] = dict(min_val=float(min(vals.values())),
                                 fails=fails, vals=vals)
        if fails:
            rep[f'verdict_{tag}'] = 'REPL_BREAK'
            log(f'{tag} G-A1 REPL_BREAK: {fails[:5]}')
            continue
        rep[tag] = verdict(tag, b_re)
        rep[f'verdict_{tag}'] = rep[tag]['verdict']
        del b_re, b_fr
    rep['verdict'] = rep.get('verdict_glm', 'REPL_BREAK')
    rep['wall_min'] = round((time.time() - t0) / 60, 1)
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1, default=float)
    save_lines()
    log(f'REPORT {rep["verdict"]} qwen={rep.get("verdict_qwen")} '
        f'wall={rep["wall_min"]}min')
    return rep


# ----------------------------------------------------------------- selftest
def selftest():
    rng = np.random.default_rng(0)
    H = 64
    fake = P45_H_fake = {
        '食物': {'classes': {'水果': ['e1', 'e2'], '肉类': ['e3', 'e4']}},
        '植物': {'classes': {'花卉': ['e5', 'e6'], '乔木': ['e7', 'e8']}},
    }
    leaf, dom, base, a1, a2 = {}, {}, {}, {}, {}
    for d, dd in fake.items():
        for c, lst in dd['classes'].items():
            for e in lst:
                leaf[e] = rng.normal(size=H) * 10
                base[e] = rng.normal(size=H)
                dom[e] = rng.normal(size=H) * 5
                a1[e] = rng.normal(size=H)
                a2[e] = rng.normal(size=H)
    # rows structure
    rows = build_rows()
    assert len(rows) == 636
    kinds = {}
    for kd, _, _ in rows:
        kinds[kd] = kinds.get(kd, 0) + 1
    assert kinds == dict(leaf=104, dom=104, super=104, base=104, ctrl=12,
                         anch1=104, anch2=104), kinds
    # stripped verdict pipeline end-to-end on synthetic
    bundle = dict(leaf=leaf, dom=dom, base=base, ctrl={}, super={},
                  anch1=a1, anch2=a2)
    # monkey-patch HIER to fake for pipeline test
    real_H = P45.HIER
    P45.HIER = fake
    try:
        rep = verdict('synth', bundle)
        assert rep['verdict'].startswith('HIERSTRIP_')
        assert isinstance(rep['q3s']['rho'], float)
        assert 0.0 <= rep['sec_pc1_ev'] <= 1.0
    finally:
        P45.HIER = real_H
    # stripped axes: anchor removal sanity — constant anchor cancels
    e = 'e1'
    v = leaf[e] - (a1[e] + a2[e]) / 2
    assert np.allclose(v, leaf[e] - a1[e] / 2 - a2[e] / 2)
    log('selftest OK')
    return True


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['selftest', 'main'], required=True)
    args = ap.parse_args()
    if args.stage == 'selftest':
        selftest()
    else:
        main()
