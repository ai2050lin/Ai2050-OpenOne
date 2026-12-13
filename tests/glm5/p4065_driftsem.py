"""P4065 gemma drift-axis semantic content (L28-33 band, zero GPU).

Question: what semantic content does the NEW direction written in the
L29-33 progressive drift band carry (P4064 verdict SWITCH_NEW)?
Probes: discriminability spectrum (class/group/template/cond),
class-shared vs entity-specific organization, unembedding readout with
LOCO arbitration, continuity with the pre-band stable axis.

Stages: selftest | smoke | main
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC20 = ROOT / 'tests/glm5/result/p4020_cone_src'
SRC23 = ROOT / 'tests/glm5/result/p4023_xmodel_frame'
SRC64 = ROOT / 'tests/glm5/result/p4064_switch'
GEMMA_DIR = ROOT / 'models/hf/gemma-3-4b-it'
EMB_FILE = GEMMA_DIR / 'model-00001-of-00002.safetensors'
EMB_KEY = 'language_model.model.embed_tokens.weight'
RES = ROOT / 'tests/glm5/result/p4065_driftsem'
SEED = 4065
N_RAND = 500
N_RAND_RO = 2000
N_PERM_ORG = 2000
TOPK = 100


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(RES / 'run_log.txt', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)
                                 + 1e-12))


def axis_from_ops(M):
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    a = Vt[0].astype(np.float64)
    if float(a @ M.mean(axis=0)) < 0:
        a = -a
    return a


def orth_normalize(v, against):
    d = v - (v @ against) * against
    n = np.linalg.norm(d)
    if n < 1e-12:
        return None
    return d / n


def load_inputs():
    m = json.loads((SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    keys = sorted(m['sentences'].keys())
    idx = {k: i for i, k in enumerate(keys)}
    e2c = {p['e']: p['c'] for p in m['pairs']}
    e2g = {p['e']: p['g'] for p in m['pairs']}
    ents = sorted(e2c)
    classes = sorted(set(e2c.values()))
    groups = sorted(set(e2g.values()))
    ce = {c: sorted(e for e in ents if e2c[e] == c) for c in classes}
    # per-sample labels (216,)
    lab_c, lab_g, lab_t, lab_cond = [], [], [], []
    for k in keys:
        head, e, tag = k.split('|')
        t, cond = head[:-3], head[-3:]
        lab_c.append(classes.index(e2c[e]))
        lab_g.append(groups.index(e2g[e]))
        lab_t.append(int(t[1]) - 1)
        lab_cond.append(0 if cond == 'ISA' else 1)
    st = np.load(SRC23 / 'states_gemma4.npy', mmap_mode='r')
    return dict(m=m, keys=keys, idx=idx, e2c=e2c, e2g=e2g, ents=ents,
                classes=classes, groups=groups, ce=ce, st=st,
                lab_c=np.array(lab_c), lab_g=np.array(lab_g),
                lab_t=np.array(lab_t), lab_cond=np.array(lab_cond))


def compute_axes(D):
    st, idx, ce, classes, e2c, e2g = (D['st'], D['idx'], D['ce'],
                                      D['classes'], D['e2c'], D['e2g'])
    nL = st.shape[0]
    axes, ops = {}, {}
    for L in range(nL):
        h = np.asarray(st[L], dtype=np.float64)
        hr = h - h.mean(axis=0)
        rows = []
        for c in classes:
            isa, base = [], []
            for e in ce[c]:
                for t in ('T1', 'T2', 'T3'):
                    isa.append(idx[f'{t}ISA|{e}|{e2g[e]}'])
                    base.append(idx[f'{t}BASE|{e}|{e2c[e]}'])
            rows.append(hr[isa].mean(axis=0) - hr[base].mean(axis=0))
        M = np.stack(rows)
        ops[L] = M
        axes[L] = axis_from_ops(M)
    return axes, ops


def drift_dirs(axes):
    """d_L (L=28..32) = axes[L+1] orth to axes[L]; d_final = axes[33]
    orth to axes[28]."""
    d = {}
    for L in range(28, 33):
        d[L] = orth_normalize(axes[L + 1], axes[L])
    dfinal = orth_normalize(axes[33], axes[28])
    return d, dfinal


def fratio(x, lab):
    """One-way ANOVA F-ratio of projections x (n,) grouped by lab."""
    g = np.unique(lab)
    n = len(x)
    grand = x.mean()
    ssb = 0.0
    ssw = 0.0
    for gi in g:
        xi = x[lab == gi]
        ssb += len(xi) * (xi.mean() - grand) ** 2
        ssw += ((xi - xi.mean()) ** 2).sum()
    k = len(g)
    if ssw < 1e-30:
        return 0.0
    return (ssb / (k - 1)) / (ssw / (n - k))


def disc_spectrum(h, dirv, D, rng, n_rand=N_RAND):
    """z-scored F-ratio of projection onto dirv for 4 label variables,
    vs random-direction null."""
    hr = h - h.mean(axis=0)
    x = hr @ dirv
    obs = {name: fratio(x, D[lab]) for name, lab in
           [('class', 'lab_c'), ('group', 'lab_g'),
            ('template', 'lab_t'), ('cond', 'lab_cond')]}
    H = h.shape[1]
    null = {name: [] for name in obs}
    for _ in range(n_rand):
        u = rng.standard_normal(H)
        u /= np.linalg.norm(u)
        xu = hr @ u
        for name, lab in [('class', 'lab_c'), ('group', 'lab_g'),
                          ('template', 'lab_t'), ('cond', 'lab_cond')]:
            null[name].append(fratio(xu, D[lab]))
    z = {}
    for name in obs:
        arr = np.array(null[name])
        sd = arr.std() + 1e-12
        z[name] = (obs[name] - arr.mean()) / sd
    return obs, z


def org_test(D, axes28, axes33):
    """Entity net displacement L28->L33; within- vs between-class cos."""
    st, idx, ents, ce, e2c, e2g = (D['st'], D['idx'], D['ents'], D['ce'],
                                   D['e2c'], D['e2g'])
    h28 = np.asarray(st[28], dtype=np.float64)
    h33 = np.asarray(st[33], dtype=np.float64)
    delvec = {}
    for e in ents:
        rows = [idx[f'{t}{cond}|{e}|{(e2g if cond == "ISA" else e2c)[e]}']
                for t in ('T1', 'T2', 'T3')
                for cond in ('ISA', 'BASE')]
        delvec[e] = h33[rows].mean(axis=0) - h28[rows].mean(axis=0)
    E = np.stack([delvec[e] for e in ents])
    E = E - E.mean(axis=0)
    En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    e2c_arr = np.array([e2c[e] for e in ents])
    n = len(ents)
    rin, rout, pairs_in, pairs_out = [], [], 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            c = float(En[i] @ En[j])
            if e2c_arr[i] == e2c_arr[j]:
                rin.append(c)
                pairs_in += 1
            else:
                rout.append(c)
    diff = float(np.mean(rin) - np.mean(rout))
    # precompute pairwise cos once; permutations just index it
    C = En @ En.T
    iu, ju = np.triu_indices(n, k=1)
    same = (e2c_arr[iu] == e2c_arr[ju])
    rng = np.random.default_rng(SEED + 1)
    diffs = []
    for _ in range(N_PERM_ORG):
        perm = rng.permutation(n)
        lp = e2c_arr[perm]
        sp = (lp[iu] == lp[ju])
        diffs.append(C[iu[sp], ju[sp]].mean()
                     - C[iu[~sp], ju[~sp]].mean())
    diffs = np.array(diffs)
    p = float((diffs >= diff).mean())
    return dict(r_in=float(np.mean(rin)), r_out=float(np.mean(rout)),
                diff=diff, p_perm=p, pairs_in=pairs_in,
                pairs_out=pairs_out)


def load_embed():
    from safetensors.torch import safe_open
    with safe_open(str(EMB_FILE), framework='pt') as f:
        W = f.get_tensor(EMB_KEY)
    return W.float().numpy()


def class_vocab_ids(tok):
    words = set()
    for pr in json.loads((SRC20 / 'materials.json').read_text(
            encoding='utf-8'))['pairs']:
        words.update((pr['e'], pr['c'], pr['g']))
    words = {w for w in words if w}
    ids = set()
    for w in sorted(words):
        ids.update(tok.encode(w, add_special_tokens=False))
    return words, sorted(ids)


def enrichment_score(ids_sorted_desc, Wset, k=TOPK):
    top = set(ids_sorted_desc[:k].tolist())
    return len(top & set(Wset))


def _topk_scores(U, Wset, k=TOPK, chunk=200):
    """U: (n_dir, H) directions; returns list of enrichment scores.
    Batched matmul + argpartition (P4061 lesson)."""
    scores = []
    Wset_s = set(Wset)
    for i0 in range(0, U.shape[0], chunk):
        P = U[i0:i0 + chunk]            # (b, H) already unit-norm
        idx = np.argpartition(-P, kth=min(k + 50, P.shape[1] - 1),
                              axis=1)[:, :k + 50]
        for b in range(P.shape[0]):
            row = idx[b]
            vals = -P[b, row]
            top = row[np.argsort(-vals)[:k]]
            scores.append(len(set(top.tolist()) & Wset_s))
    return scores


def readout(dfinal, axes, ops, rng):
    """Full-axis class-word enrichment + LOCO arbitration."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(GEMMA_DIR))
    words, Wset = class_vocab_ids(tok)
    W = load_embed()
    V, H = W.shape
    # v3: kill common-mode direction (v2 null was degenerate)
    W = W - W.mean(axis=0, keepdims=True)
    Wn = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)
    proj = Wn @ (dfinal / np.linalg.norm(dfinal))
    order = np.argsort(-proj)
    obs = enrichment_score(order, Wset)
    # batched random-direction null
    U = rng.standard_normal((N_RAND_RO, H))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    null = np.array(_topk_scores(U, Wset), dtype=np.float64)
    degenerate = bool(null.std() < 1e-9)
    z_full = ((obs - null.mean()) / (null.std() + 1e-12)
              if not degenerate else None)
    # LOCO: rebuild d_final leaving one class op row out at a time
    n_cls = ops[33].shape[0]
    loco_dirs = []
    for c_out in range(n_cls):
        rows = [i for i in range(ops[33].shape[0]) if i != c_out]
        a33 = axis_from_ops(ops[33][rows])
        a28 = axis_from_ops(ops[28][rows])
        dloc = orth_normalize(a33, a28)
        if dloc is not None:
            loco_dirs.append(dloc)
    loco_scores = []
    for dloc in loco_dirs:
        pl = Wn @ (dloc / np.linalg.norm(dloc))
        loco_scores.append(enrichment_score(np.argsort(-pl), Wset))
    loco_med = float(np.median(loco_scores))
    z_loco = ((loco_med - null.mean()) / (null.std() + 1e-12)
              if not degenerate else None)
    top_tokens = [tok.decode([int(t)]).strip() or f'#{int(t)}'
                  for t in order[:TOPK]]
    return dict(n_vocab=int(V), obs=int(obs),
                z_full=None if z_full is None else round(float(z_full), 2),
                null_mean=float(null.mean()),
                null_std=float(null.std()),
                degenerate=degenerate,
                loco_med=loco_med,
                z_loco=None if z_loco is None else round(float(z_loco), 2),
                top_tokens=top_tokens, words=list(sorted(words)))


def run_analysis():
    D = load_inputs()
    axes, ops = compute_axes(D)
    dmap, dfinal = drift_dirs(axes)
    rng = np.random.default_rng(SEED)
    st = D['st']
    # A1 drift magnitude profile
    prof = {}
    for L in range(28, 33):
        h0 = np.asarray(st[L], dtype=np.float64)
        h1 = np.asarray(st[L + 1], dtype=np.float64)
        s = (h1 - h0) @ dmap[L]
        prof[L] = dict(mean=float(s.mean()), std=float(s.std()))
    # A2 discriminability spectrum
    spec = {}
    for L in range(29, 34):
        h = np.asarray(st[L], dtype=np.float64)
        obs, z = disc_spectrum(h, dmap[L - 1], D, rng)
        spec[L] = dict(obs={k: round(v, 2) for k, v in obs.items()},
                       z={k: round(v, 2) for k, v in z.items()})
    # G-C1 (v3: cond excluded — circular by construction; descriptive only)
    zall = {name: max(spec[L]['z'][name] for L in spec) for name in
            ('class', 'group', 'template')}
    zcond = max(spec[L]['z']['cond'] for L in spec)
    main_v = max(zall, key=zall.get)
    rest = sorted(zall.values(), reverse=True)
    g_c1 = bool(zall[main_v] >= 2.0 and rest[0] - rest[1] >= 1.0)
    content = f'CONTENT_{main_v.upper()}' if g_c1 else 'CONTENT_NOSPEC'
    # A3 organization
    org = org_test(D, axes[28], axes[33])
    if org['p_perm'] < 0.05 and org['diff'] > 0:
        orgv = 'CLASS_SHARED'
    elif org['p_perm'] < 0.05 and org['diff'] < 0:
        orgv = 'ENTITY_SPECIFIC'
    else:
        orgv = 'ORG_NORES'
    # A4 readout (v3: degenerate-null guard)
    ro = readout(dfinal, axes, ops, rng)
    g_c4 = bool((not ro['degenerate']) and ro['z_loco'] is not None
                and ro['z_loco'] >= 2.0)
    rov = 'CLASS_WORD_CONTENT' if g_c4 else 'NOT_CLASS_WORDS'
    # A5 continuity
    cont = {L: round(abs(cos(dmap[L], axes[27])), 4)
            for L in range(28, 33)}
    verdict = f'{content}|{orgv}|{rov}'
    res = dict(meta=dict(phase=4065, n_layers=int(st.shape[0])),
               drift_profile={str(L): {k: round(v, 4) for k, v in
                                       p.items()} for L, p in
                              prof.items()},
               disc_spectrum=spec,
               z_max={k: round(v, 2) for k, v in zall.items()},
               z_cond_max=round(float(zcond), 2),
               org=org, readout=dict(n_vocab=ro['n_vocab'],
                                     obs=ro['obs'],
                                     z_full=ro['z_full'],
                                     null_mean=ro['null_mean'],
                                     null_std=ro['null_std'],
                                     degenerate=ro['degenerate'],
                                     loco_med=ro['loco_med'],
                                     z_loco=ro['z_loco']),
               top_tokens=ro['top_tokens'][:30],
               continuity=cont,
               gates={'G-C1_disc': g_c1, 'G-C4_loco': g_c4},
               verdict=verdict)
    return res, dmap, dfinal, axes, ops


def run_main():
    t0 = time.time()
    log('main begin (zero GPU)')
    res, dmap, dfinal, axes, ops = run_analysis()
    log(f"z_max(non-circular)={res['z_max']} z_cond_max={res['z_cond_max']}")
    log(f"org: r_in={res['org']['r_in']:.4f} r_out={res['org']['r_out']:.4f}"
        f" diff={res['org']['diff']:.4f} p={res['org']['p_perm']:.4f}")
    log(f"readout: obs={res['readout']['obs']} z_full={res['readout']['z_full']}"
        f" null_mean={res['readout']['null_mean']:.2f}"
        f" null_std={res['readout']['null_std']:.2f}"
        f" degenerate={res['readout']['degenerate']}"
        f" loco_med={res['readout']['loco_med']} z_loco={res['readout']['z_loco']}")
    log(f"top10 tokens: {res['top_tokens'][:10]}")
    log(f"continuity vs axes[27]: {res['continuity']}")
    (RES / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    log(f"verdict={res['verdict']} gates={res['gates']} "
        f"elapsed={time.time() - t0:.0f}s")


def run_smoke():
    log('smoke begin')
    D = load_inputs()
    axes, ops = compute_axes(D)
    dmap, dfinal = drift_dirs(axes)
    log(f'smoke: |cos(d32,ax33)|={abs(cos(dmap[32], axes[33])):.4f} '
        f'|cos(dfinal,ax33)|={abs(cos(dfinal, axes[33])):.4f} '
        f'adj31={abs(cos(axes[31], axes[32])):.4f}')


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    # trap3: P4064 anchor — adjacent cos L28..32 must match frozen report
    D = load_inputs()
    axes, ops = compute_axes(D)
    ref = json.loads((SRC64 / 'report_main.json').read_text(
        encoding='utf-8'))['adjacent_cos']
    for L in range(28, 33):
        got = abs(cos(axes[L], axes[L + 1]))
        assert abs(got - ref[str(L)]) <= 0.02, \
            f'trap3 L{L}: {got} vs {ref[str(L)]}'
    log('trap3 P4064 anchor PASS (L28-32 adjacent cos)')
    # trap1: synthetic template-structured drift recovered by spectrum
    n, H, nT = 216, 64, 3
    base = rng.standard_normal((n, H)) * 0.1
    u_t = rng.standard_normal((nT, H))
    for i in range(n):
        base[i] += 2.0 * u_t[i % nT]
    lab_t = np.array([i % nT for i in range(n)])
    lab_c = np.array([(i // nT) % 12 for i in range(n)])
    # drift band: L -> L+1 writes template direction
    h0 = base
    h1 = base + np.stack([2.0 * u_t[lab_t[i]] for i in range(n)])
    hr = h1 - h1.mean(axis=0)
    u = u_t[0] / np.linalg.norm(u_t[0])
    obs, z = disc_spectrum(h1, u, {'lab_c': lab_c, 'lab_g': lab_c,
                                   'lab_t': lab_t,
                                   'lab_cond': lab_t}, rng, n_rand=200)
    assert max(z, key=z.get) == 'template', f'trap1 z={z}'
    log(f"trap1 synthetic template drift -> template max z={z['template']:.1f}"
        ' PASS')
    # trap2: sign invariance of F-ratio
    hr2 = h1 - h1.mean(axis=0)
    f_pos = fratio(hr2 @ u, lab_t)
    f_neg = fratio(hr2 @ (-u), lab_t)
    assert abs(f_pos - f_neg) < 1e-9, 'trap2 sign leakage'
    log('trap2 F-ratio sign invariance PASS')
    log('selftest ALL PASS')


if __name__ == '__main__':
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
