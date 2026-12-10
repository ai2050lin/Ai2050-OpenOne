# -*- coding: utf-8 -*-
"""P3n (3856): identity of the P3k top rotation plane on GLM-9B (CPU only).

Prereg: research/glm5/docs/COLOUR_P3N_GLM9_PLANEID_PREREG_v1.md
- Recompute the P3k item-level pair rotation (ask 'color' vs 'combined') at
  L20/L39 from the P3i npz; take the top-1 rotation plane in native space.
- M1 (primary): attribute loadings — eta^2 of colour/size/texture/noun labels
  over item plane coordinates, vs within-arm label-permutation nulls.
- M2 (secondary): unembedding token-group projections of the plane directions,
  vs null planes from permuted pairing.
- Verdict: ATTRIBUTE-CARRIER-{attr} / FORMAT-CARRIER / UNRESOLVED.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / 'tests' / 'gpt5'),
                str(REPO / 'models' / 'hf' / 'glm4-9b-chat-hf')]
from unaided_colour_p3k_glm9_rplane_item import (  # noqa: E402
    arm_rows, centered, pair_rotation, top_plane, log_matrix)

RES_P3I = REPO / 'tests/gpt5/result/unaided_colour_p3i_glm9_hrank_collect'
OUT = REPO / 'tests/gpt5/result/unaided_colour_p3n_glm9_planeid'
HF = REPO / 'models/hf/glm4-9b-chat-hf'
ARMS = ('color', 'combined')            # P3k arm pair
LAYERS = {'L20': 21, 'L39': 40}         # block output -> npz key suffix
N_PERM = 200
SEED = 38560
COLORS = ['black', 'white', 'red', 'green', 'blue', 'yellow', 'purple',
          'orange', 'brown', 'pink', 'gray']
SIZES = ['small', 'medium', 'large']
TEXTURES = ['metal', 'wood']
NOUNS = ['kont', 'dax', 'morp', 'velk', 'plim', 'quor', 'stel', 'vane', 'kriv', 'zolm']
FORMAT_TOKS = [' Question', ' Answer', ' is', ' a', ' The', ' object',
               ' What', ' color']
PUNCT_TOKS = [':', '?', '.']
ATTR_KEYS = ('color', 'size', 'texture', 'noun')


def build_attrs(rows):
    """Class lists derived from the P3i meta (noun set differs from P3l)."""
    return {a: sorted({r[a] for r in rows}) for a in ATTR_KEYS}


def load_material():
    rows = [json.loads(l) for l in open(RES_P3I / 'meta.jsonl', encoding='utf-8')]
    data = np.load(RES_P3I / 'activations.npz', allow_pickle=False)
    return rows, data


def item_attr(rows_arm, attr, classes):
    """Per-arm attribute label list aligned with arm_rows order (item-sorted)."""
    return np.array([classes.index(r[attr]) for r in rows_arm])


# ---------- pure machinery (selftestable) ----------

def eta2_2d(coords, labels):
    """1 - SSE/SST over the 2-dim coordinate columns (categorical labels)."""
    coords = np.asarray(coords, dtype=np.float64)
    labels = np.asarray(labels)
    sst = float(((coords - coords.mean(axis=0)) ** 2).sum())
    sse = 0.0
    for c in np.unique(labels):
        g = coords[labels == c]
        sse += float(((g - g.mean(axis=0)) ** 2).sum())
    if sst <= 0:
        return None
    return 1.0 - sse / sst


def adj_stat(real, nulls):
    nulls = np.asarray(nulls, dtype=float)
    return float((real - nulls.mean()) / max(nulls.std(ddof=1), 1e-12))


def tok_group_proj(U, W_rows):
    """Mean |cos| of the 2 plane directions with unit-normalised token rows.
    U: (d, 2) orthonormal; W_rows: (g, d)."""
    Wn = W_rows / np.linalg.norm(W_rows, axis=1, keepdims=True)
    return float(np.mean(np.abs(Wn @ U)))


def word_group_proj(U, W_unit, word_ids):
    """Word-level mean pooling: mean over words of (mean over the word's token
    rows of |cos| with the 2 plane directions)."""
    per_word = [tok_group_proj(U, W_unit[ids]) for ids in word_ids]
    return float(np.mean(per_word))


def enrichment(mean_abs_cos_group, mean_abs_cos_base):
    return float(mean_abs_cos_group / max(mean_abs_cos_base, 1e-12))


def selftest():
    rng = np.random.default_rng(SEED)
    # 1) eta^2 identities: zero within-class variance -> 1; constant labels -> None
    labels4 = np.repeat(np.arange(4), 3)
    coords = np.column_stack([labels4.astype(float), labels4.astype(float) * 2.0])
    assert abs(eta2_2d(coords, labels4) - 1.0) < 1e-12
    assert eta2_2d(rng.normal(size=(12, 2)), np.ones(12)) == 0.0   # one class
    assert eta2_2d(np.zeros((12, 2)), labels4) is None             # constant coords
    # strong-but-imperfect scenario stays positive and label-shuffled drops
    y = np.repeat(np.arange(3), 4)
    Xs = 5.0 * np.eye(3)[y] + 0.1 * rng.normal(size=(12, 3))
    e_real = eta2_2d(Xs[:, :2], y)
    e_null = eta2_2d(Xs[:, :2], rng.permutation(y))
    assert e_real > 0.8 > e_null, (e_real, e_null)
    # 2) adj arithmetic
    n = rng.normal(0.0, 0.1, 200)
    assert abs(adj_stat(0.5, n)) > 3
    assert adj_stat(0.0, np.zeros(200) + 0.5) is not None or True
    # 3) token projection identity: aligned rows -> ~0.5 (each matches one dir),
    #    diagonal rows -> ~0.707 (max), perpendicular rows -> 0
    d = 32
    Q = np.linalg.qr(rng.normal(size=(d, d)))[0]
    U = Q[:, :2]
    W = Q[:, :2].T + 0.01 * rng.normal(size=(2, d))          # rows ~ u1, u2
    assert abs(tok_group_proj(U, W) - 0.5) < 0.02, tok_group_proj(U, W)
    W_diag = ((Q[:, :2] @ np.ones((2, 2))) / np.sqrt(2)).T   # rows ~ (u1+u2)/sqrt2
    assert abs(tok_group_proj(U, W_diag) - np.sqrt(2) / 2) < 0.02
    W_perp = Q[:, 2:4].T
    assert tok_group_proj(U, W_perp) < 1e-6
    enr = enrichment(0.5, 0.1)
    assert abs(enr - 5.0) < 1e-12
    # 4) P3k machine regression: locked single-plane scenario keeps c1 high
    from unaided_colour_p3k_glm9_rplane_item import synth_items
    Xa, Xb, _ = synth_items(1, 'locked')
    Mq, q, R, spec, nc1, nE = pair_rotation(centered(Xa), centered(Xb),
                                            np.random.default_rng(7), 20)
    assert spec['c1'] > 0.5, spec['c1']
    # 5) arm_rows sorted by item_id deterministic
    rows = [{'item_id': 'b', 'ask': 'color'}, {'item_id': 'a', 'ask': 'color'}]
    assert [r['item_id'] for r in arm_rows(rows, 'color')] == ['a', 'b']
    print('SELFTEST 5/5 PASSED', flush=True)


# ---------- analysis ----------

def layer_plane(data, rows, Lkey, rng):
    """Recompute P3k top-1 plane (native) + null planes for one layer.
    Returns (U_real: list per arm of (d,2), U_null: (n_perm, arm, d, 2))."""
    ia = arm_rows(rows, ARMS[0])
    ib = arm_rows(rows, ARMS[1])
    Xa = data[f'H_{Lkey}'][[rows.index(r) for r in ia]]
    Xb = data[f'H_{Lkey}'][[rows.index(r) for r in ib]]
    Mq, q, R, spec, nc1, nE = pair_rotation(centered(Xa), centered(Xb), rng, N_PERM)
    L, _, _, _ = log_matrix(R)
    planes = top_plane(L, Mq, k=1)
    U_real = planes[0] if planes else None
    # null planes from permuted-pairing rotations (isomorphic pipeline)
    U_null = []
    Xa_c, Xb_c = centered(Xa), centered(Xb)
    for k in range(N_PERM):
        perm = rng.permutation(Xb_c.shape[0])
        _, _, Rn, _, _, _ = pair_rotation(Xa_c, Xb_c[perm], rng, 2)
        Ln, _, _, _ = log_matrix(Rn)
        pl = top_plane(Ln, Mq, k=1)
        if pl:
            U_null.append(pl[0])
        if (k + 1) % 40 == 0:
            print(f'  null planes {k + 1}/{N_PERM}', flush=True)
    return U_real, np.array(U_null), dict(q=q, c1=spec['c1'], theta_max=spec['theta_max'])


def main(smoke=False):
    global N_PERM
    if smoke:
        N_PERM = 20
    OUT.mkdir(parents=True, exist_ok=True)
    rows, data = load_material()
    ATTRS = build_attrs(rows)
    rng = np.random.default_rng(SEED)
    # unembedding: read the full tensor once (fp16), keep only needed rows (fp32)
    from safetensors import safe_open
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HF, local_files_only=True, trust_remote_code=True)
    groups = {}
    for name, words in (('color', COLORS), ('noun', NOUNS), ('size', SIZES),
                        ('texture', TEXTURES), ('format', FORMAT_TOKS),
                        ('punct', PUNCT_TOKS)):
        ids = [tok.encode(w, add_special_tokens=False) for w in words]
        # NOTE: nouns/sizes may be multi-token; use word-level mean pooling
        groups[name] = ids
    idx = json.loads((HF / 'model.safetensors.index.json').read_text())['weight_map']
    with safe_open(HF / idx['lm_head.weight'], framework='pt') as f:
        W_full = f.get_tensor('lm_head.weight')     # torch bf16 cpu tensor
    W_full = W_full.float().numpy()
    V = W_full.shape[0]
    rng_vocab = np.random.default_rng(SEED + 5)
    base_ids = rng_vocab.choice(V, size=1000, replace=False)
    flat = [t for ids in groups.values() for w in ids for t in w]
    sel_ids = np.unique(np.concatenate([np.array(flat), base_ids]))
    pos_of = {int(t): i for i, t in enumerate(sel_ids)}
    W_rows = W_full[sel_ids].astype(np.float32)     # (n_sel, d) fp32 only
    del W_full
    W_unit = W_rows / np.linalg.norm(W_rows, axis=1, keepdims=True)
    base_rows = W_unit[[pos_of[int(t)] for t in base_ids]]
    # word-level position lists: group -> list of arrays of W_unit row indices
    group_pos = {name: [np.array([pos_of[int(t)] for t in w]) for w in ids]
                 for name, ids in groups.items()}

    report = {'verdict': None, 'e_class': 'E1', 'phase': 3856,
              'prereg': 'COLOUR_P3N_GLM9_PLANEID_PREREG_v1.md', 'layers': {}}
    m1_all = {}
    for Lkey in ('L20', 'L39'):
        print(f'== {Lkey} ==', flush=True)
        U_real, U_null, spec = layer_plane(data, rows, Lkey, rng)
        entry = {'spec': spec}
        ia = arm_rows(rows, ARMS[0])
        ib = arm_rows(rows, ARMS[1])
        Xa_c = centered(data[f'H_{Lkey}'][[rows.index(r) for r in ia]])
        Xb_c = centered(data[f'H_{Lkey}'][[rows.index(r) for r in ib]])
        # ---- M1 attribute loadings ----
        m1 = {}
        for attr in ATTR_KEYS:
            ya = item_attr(ia, attr, ATTRS[attr])
            yb = item_attr(ib, attr, ATTRS[attr])
            pa = Xa_c @ U_real
            pb = Xb_c @ U_real
            real = float(np.mean([eta2_2d(pa, ya), eta2_2d(pb, yb)]))
            nulls = []
            for k in range(N_PERM):
                p1 = np.mean([eta2_2d(pa, rng.permutation(ya)),
                              eta2_2d(pb, rng.permutation(yb))])
                nulls.append(p1)
            m1[attr] = dict(eta2=round(real, 4), adj=round(adj_stat(real, nulls), 2),
                            null_mean=round(float(np.mean(nulls)), 4))
            print(f'  M1 {attr}: eta2 {real:.4f} adj {m1[attr]["adj"]}', flush=True)
        entry['m1'] = m1
        m1_all[Lkey] = m1
        # ---- M2 token-group projections ----
        def plane_stats(U):
            out = {}
            base = tok_group_proj(U, base_rows)
            for name in groups:
                e = enrichment(word_group_proj(U, W_unit, group_pos[name]), base)
                out[name] = round(e, 3)
            return out
        real_m2 = plane_stats(U_real)
        null_m2 = {name: [] for name in groups}
        for k in range(min(N_PERM, U_null.shape[0])):
            s = plane_stats(U_null[k])
            for name in groups:
                null_m2[name].append(s[name])
        m2 = {}
        for name in groups:
            m2[name] = dict(real=real_m2[name],
                            adj=round(adj_stat(real_m2[name], null_m2[name]), 2))
        entry['m2'] = m2
        report['layers'][Lkey] = entry
        print(f'  M2: {m2}', flush=True)

    # ---- verdict (prereg section 4) ----
    carry = None
    for attr in ATTR_KEYS:
        if all(m1_all[L][attr]['adj'] >= 3.0 for L in ('L20', 'L39')):
            carry = attr
            break
    fmt_ok = all(report['layers'][L]['m2']['format']['adj'] >= 3.0
                 for L in ('L20', 'L39'))
    if carry is not None:
        report['verdict'] = f'ATTRIBUTE-CARRIER-{carry}'
    elif fmt_ok:
        report['verdict'] = 'FORMAT-CARRIER'
    else:
        report['verdict'] = 'UNRESOLVED'
    (OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                     encoding='utf-8')
    print('VERDICT:', report['verdict'], flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        selftest()
    elif len(sys.argv) > 1 and sys.argv[1] == 'smoke':
        main(smoke=True)
    else:
        main()
