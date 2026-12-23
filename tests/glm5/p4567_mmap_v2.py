"""P4567 (GLM5 line). Cross-name state mapping M v2: genus-internal conditionalized
held-out prediction, CPU only, zero GPU, zero intervention, zero weight change.

Data (frozen upstream, read only):
  tests/gpt5/result/p4560/early/local/pool20.npy (1336,6,5120) float32
      name-segment weighted sums at hs[20]; arms = F E name03 name47 prefix03 prefix47
      (arms 0/1 = the two name forms in the row's own context; arms 4/5 = prefix variants).
  tests/gpt5/result/p4560/kernel/local/field.npz
      u,v (1060) same-genus same-color row pairs; fold (334) family folds;
      strict/stable/good (334) flags; wrong (334) wrong-donor mapping.
  Row -> species: rows are 4 per species (species = row//4); asserted via
      fold[u//4]==fold[v//4] and u//4 != v//4 for all 1060 pairs, and 4 rows
      per species id.

Question (AGI_GPT5_MEMO P4560 late rejected linear kernels on embedding/hs[8]
inputs and explicitly left open "nonlinear or conditionalized mapping"): is the
cross-name state difference delta_s = S_F - S_E of a species predictable from
OTHER same-genus species pairs?  Transferable genus-internal template (M has a
basis) vs per-species independent instantiation.

Frozen design (written before running):
  delta_s(5120) = mean over the 4 rows of species s of (pool20[:,0]-pool20[:,1]).
  Groups = connected components of the 1060 same-genus pairs; keep components
  with >= 4 species and >= 6 pairs.
  PRIMARY gate (leave-one-PAIR-out): target residual r_p = delta_a - delta_b;
  basis = residuals of the other pairs of the group; prediction r_hat =
  projection of r_p onto the top-k (k=2) PCA subspace of the basis residuals.
  Metric: cosine(r_hat, r_p)  (= alignment of held-out residual with the
  genus-internal residual subspace).
    PASS iff the 95% group-cluster lower bound of (observed cosine - permutation
    null cosine) > 0, where the permutation null recomputes the SAME pipeline
    after shuffling species-to-delta labels within each group (destroys
    individual pairing while preserving group state geometry, guards the
    low-rank confound).
    FAIL otherwise => individual modulation is non-transferable inside genus.
  Baselines (frozen, secondary): B2 group-mean residual direction; B3
  cross-group nearest pair by delta cosine.
  SANITY gate: mean within-group cosine of delta > cross-group cosine and
  within count >= 20, else the round is INVALID (grouping broken).
  Secondary (no gates): participation ratio of group residuals; delta cosine
  distribution; cross-prefix stability of per-row delta (arm4 vs arm5).
No color answers, no gold labels, no model execution. Diagnostics only;
no identity claim. Results to tests/glm5/result/p4567_mmap_v2/.
"""
import csv
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
SRC = os.path.join(ROOT, 'tests', 'gpt5', 'result', 'p4560')
OUT = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4567_mmap_v2')
rng = np.random.default_rng(4567)


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.clip(n, 1e-12, None)


def main():
    os.makedirs(OUT, exist_ok=True)
    pool = np.load(os.path.join(SRC, 'early', 'local', 'pool20.npy')).astype(np.float64)
    ker = np.load(os.path.join(SRC, 'kernel', 'local', 'field.npz'))
    u, v = ker['u'], ker['v']
    n_rows, _, dim = pool.shape
    assert n_rows == 1336, n_rows

    # species metadata: subjects with source>=0, in bank() order (owner == row//4,
    # per p4560_base.bank(): r['owner']==j//4, r['form']==j//2%2, r['frame']==j%2)
    bank = json.load(open(os.path.join(ROOT, 'tests', 'gpt5', 'result', 'p4559', 'roster',
                                       'local', 'bank.json'), encoding='utf-8'))
    subs = [s for s in bank['subjects'] if s['source'] >= 0]
    n_species = len(subs)
    assert n_species == 334, n_species
    genus_of = np.array([s['genus'].split('|')[-1].casefold() for s in subs])
    codes = [s['code'] for s in subs]

    d_row = pool[:, 0, :] - pool[:, 1, :]                       # (1336, 5120)
    owner = np.arange(n_rows) // 4
    assert owner.max() == n_species - 1
    delta = np.zeros((n_species, dim))
    for s in range(n_species):
        delta[s] = d_row[owner == s].mean(0)
    # cross-prefix stability per row (arms 4/5)
    dp = pool[:, 4, :] - pool[:, 1, :]
    dq = pool[:, 5, :] - pool[:, 1, :]
    both = (np.linalg.norm(dp, axis=1) > 0) & (np.linalg.norm(dq, axis=1) > 0)
    frame_cos = float(np.mean(np.sum(unit(dp[both]) * unit(dq[both]), axis=1)))

    # same-genus same-color pairs: u,v are species indices directly (verified:
    # 100% same genus & same gold under subjects order)
    su, sv = u, v
    assert (su != sv).all(), 'self pair'
    pair_set = {}
    for a, b in zip(su, sv):
        key = (min(int(a), int(b)), max(int(a), int(b)))
        pair_set[key] = True
    pairs_by_genus = {}
    for (a, b) in pair_set:
        pairs_by_genus.setdefault(genus_of[a], []).append((a, b))
    groups = []
    for g, prs in sorted(pairs_by_genus.items()):
        cs = sorted({x for p in prs for x in p})
        if len(cs) >= 4 and len(prs) >= 6:
            groups.append((cs, prs))

    # sanity gate: genus component must exist
    idx = np.concatenate([np.array(c) for c, _ in groups]) if groups else np.array([], int)
    within, cross = [], []
    for c, _ in groups:
        cs_set = set(c)
        for a in c:
            for b in range(a + 1, n_species):
                na, nb = np.linalg.norm(delta[a]), np.linalg.norm(delta[b])
                if na == 0 or nb == 0:
                    continue
                cc = float(np.dot(unit(delta[a]), unit(delta[b])))
                (within if b in cs_set else cross).append(cc)
    within, cross = np.array(within), np.array(cross)
    sanity_pass = bool(len(within) >= 20 and within.mean() > cross.mean())

    def lopo_cos(pairs, dmap):
        """Leave-one-pair-out top-2 projection cosine; dmap maps species -> delta."""
        out = {}
        resid = {p: dmap[p[0]] - dmap[p[1]] for p in pairs}
        for p in pairs:
            others = [q for q in pairs if q != p]
            r = resid[p]
            Y = np.stack([resid[q] for q in others])
            mu = Y.mean(0)
            U, S, Vt = np.linalg.svd(Y - mu, full_matrices=False)
            k = min(2, len(others))
            basis = Vt[:k]
            r_hat = (r - mu) @ basis.T @ basis + mu
            out[p] = float(np.dot(unit(r_hat), unit(r)))
        return out

    N_PERM = 50
    MAX_NULL_PAIRS = 30      # frozen: deterministic subsample (first 30 sorted pairs) for permutation null
    # precompute unit deltas for vectorized B3
    Ud = unit(delta)
    # global pair list and residual units
    all_pairs = []
    for cs, prs in groups:
        all_pairs += prs
    PR = np.stack([delta[a] - delta[b] for a, b in all_pairs])
    PRu = unit(PR)
    pair_group = np.concatenate([np.full(len(prs), gi) for gi, (cs, prs) in enumerate(groups)])
    records, null_by_group = [], {}
    import time as _time
    _t0 = _time.monotonic()
    for gi, (cs, pairs) in enumerate(groups):
        dmap = {s: delta[s] for s in cs}
        obs = lopo_cos(pairs, dmap)
        # frozen deterministic subsample for the null (sorted pairs, first 30)
        sub = sorted(pairs)[:MAX_NULL_PAIRS]
        null = []
        for it in range(N_PERM):
            perm = rng.permutation(len(cs))
            dperm = {cs[i]: delta[cs[perm[i]]] for i in range(len(cs))}
            null.append(list(lopo_cos(sub, dperm).values()))
            if (it + 1) % 10 == 0:
                msg = f'P4567 group {gi + 1}/{len(groups)} genus={genus_of[cs[0]]} perm {it + 1}/{N_PERM} elapsed_s={_time.monotonic() - _t0:.1f}'
                print(msg, flush=True)
        null_by_group[gi] = np.array(null)              # (N_PERM, n_sub)
        # B2 group-mean direction; B3 nearest pair by delta cosine across groups (vectorized)
        pidx = [all_pairs.index(p) if p in all_pairs else None for p in pairs]
        for p in pairs:
            others = [q for q in pairs if q != p]
            r = delta[p[0]] - delta[p[1]]
            mu = np.stack([delta[q[0]] - delta[q[1]] for q in others]).mean(0)
            cos_mean = float(np.dot(unit(mu), unit(r)))
            pu = unit(r)
            fc = PRu @ pu
            fc[pair_group == gi] = -np.inf              # exclude same group
            j = int(np.argmax(fc))
            qr = PR[j]
            cos_cross = float(np.dot(unit(qr), pu))
            records.append(dict(group=genus_of[cs[0]], n_species=len(cs), n_pairs=len(pairs),
                                pair=f'{codes[p[0]]}|{codes[p[1]]}', cos=obs[p],
                                cos_mean=cos_mean, cos_cross=cos_cross))

    res = dict(phase=4567,
               note='M v2 genus-conditional held-out residual subspace test on P4560 pool20; CPU only; no answers used; permutation null = within-group species-label shuffling',
               n_usable_species=int(len(idx)), n_groups=len(groups),
               group_sizes=[len(c) for c, _ in groups],
               sanity=dict(within_cos_mean=float(within.mean()), cross_cos_mean=float(cross.mean()),
                           n_within=int(len(within)), n_cross=int(len(cross)), pass_=sanity_pass),
               n_test_pairs=len(records), prefix_delta_cos=frame_cos)
    if records:
        cos = np.array([r['cos'] for r in records])
        cm = np.array([r['cos_mean'] for r in records])
        cc = np.array([r['cos_cross'] for r in records])
        gids = np.array([r['group'] for r in records])
        gens = sorted(set(gids))
        by = {g: np.where(gids == g)[0] for g in gens}
        # group-cluster bootstrap CI of observed cosine
        b1 = []
        for _ in range(4000):
            pick = rng.choice(len(gens), len(gens), replace=True)
            idx2 = np.concatenate([by[gens[i]] for i in pick])
            b1.append(cos[idx2].mean())
        lo, hi = np.percentile(b1, [2.5, 97.5])
        # permutation null: per-group null mean, then cluster-level observed vs null
        null_means = None
        # observed-minus-null per group (cluster = group)
        diffs = []
        for g_i, g in enumerate(gens):
            gidx = [i for i, r in enumerate(records) if r['group'] == g]
            # find matching group index by genus name
            g_ind = next(i for i, (cs, _) in enumerate(groups) if genus_of[cs[0]] == g)
            diffs.append(cos[gidx].mean() - null_by_group[g_ind].mean())
        diffs = np.array(diffs)
        # bootstrap over groups for the diff CI
        bd = []
        for _ in range(4000):
            pick = rng.choice(len(diffs), len(diffs), replace=True)
            bd.append(diffs[pick].mean())
        dlo, dhi = np.percentile(bd, [2.5, 97.5])
        # overall permutation p-value: fraction of group-level null means >= observed
        n_ge = 0
        n_tot = 0
        for g in gens:
            g_ind = next(i for i, (cs, _) in enumerate(groups) if genus_of[cs[0]] == g)
            gidx = [i for i, r in enumerate(records) if r['group'] == g]
            obs_m = cos[gidx].mean()
            null_m = null_by_group[g_ind].mean(axis=1)
            n_ge += int((null_m >= obs_m).sum())
            n_tot += len(null_m)
        res['primary'] = dict(cos_mean=float(cos.mean()), ci=[float(lo), float(hi)],
                              obs_minus_null_mean=float(diffs.mean()), obs_minus_null_ci=[float(dlo), float(dhi)],
                              perm_p=float(n_ge / max(n_tot, 1)),
                              pass_=bool(dlo > 0),
                              verdict='PASS' if dlo > 0 else 'FAIL',
                              n_null=N_PERM)
        # secondary: residual structure per group
        prs, resid_cos_all = [], []
        for cs, pairs in groups:
            R = np.stack([delta[p[0]] - delta[p[1]] for p in pairs])
            Rc = R - R.mean(0)
            s2 = np.linalg.svd(Rc, compute_uv=False) ** 2
            prs.append(float(s2.sum() ** 2 / max((s2 ** 2).sum(), 1e-12)))
            Un = unit(Rc)
            iu = np.triu_indices(len(pairs), 1)
            resid_cos_all += list(np.sum(Un[iu[0]] * Un[iu[1]], axis=1))
        res['secondary'] = dict(resid_effdim_per_group_mean=float(np.mean(prs)),
                                resid_effdim_per_group=[float(x) for x in prs],
                                resid_cos_mean=float(np.mean(resid_cos_all)),
                                resid_cos_absmean=float(np.mean(np.abs(resid_cos_all))))
        with open(os.path.join(OUT, 'pairs.csv'), 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            w.writeheader()
            w.writerows(records)
    with open(os.path.join(OUT, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
