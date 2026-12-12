# -*- coding: utf-8 -*-
"""P6z (3935): what does the L32 five-head gap read carry?
Per-head read vectors at the answer position (pre-merge z @ o_proj column
slice) on P6k 320-row WHO material; held-out two-fold nearest-centroid
decode of subject (answer) / action / place, per arm, with L36-top5 /
random-5 / all-32 controls. Prereg P6Z_READ_DECODE_PREREG_v1.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from kv_bf_glm9 import Engine                                    # noqa: E402
import p6k_gap_attention as p6k                                  # noqa: E402

OUT = Path('tests/gpt5/result/p6z_read_decode')
Z_BLOCKS = (32, 36)
HEADS32 = (13, 4, 8, 26, 5)
HEADS36 = (28, 30, 18, 19, 24)
N_RAND = 5
SEED = 39351
N_PERM = 1000
MARGIN = 0.15
BATCH = 12
TARGETS = ('subj', 'act', 'place')


def fact_labels(rows):
    return [dict(subj=r['s'], act=r['a'], place=r['p']) for r in rows]


def build_all(smoke=False):
    rows = p6k.build_rows(smoke)
    fact_idx = [i // 5 for i in range(len(rows))]
    return rows, fact_idx


def forward_z(model, prompts, blocks):
    """Per-head pre-merge z at answer position: {b: (n, H, hd)} +
    o_proj weights {b: (4096, H*hd)} (cpu float32 snapshot)."""
    t = model.t
    n = len(prompts)
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    widths = [len(x) for x in enc]
    width = ((max(widths) + 7) // 8) * 8
    Z = {b: [] for b in blocks}
    Wo = {}
    with t.no_grad():
        for st in range(0, n, BATCH):
            chunk = list(range(st, min(st + BATCH, n)))
            nn = len(chunk)
            ids = t.full((nn, width), model.tok.pad_token_id,
                         dtype=t.long, device='cuda')
            vb = t.zeros((nn, width), dtype=t.bool, device='cuda')
            for i, x in enumerate([enc[i] for i in chunk]):
                ids[i, -len(x):] = t.tensor(x, device='cuda')
                vb[i, -len(x):] = True
            pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
            mask = vb[:, None, None, :] & t.ones(
                width, width, dtype=t.bool, device='cuda').tril()
            xb = model.decoder.embed_tokens(ids)
            ang = model.rope(xb.cuda(), pos)
            xb = xb.cuda()
            for b in range(max(blocks) + 1):
                with model.block(b) as layer:
                    if b in blocks and b not in Wo:
                        Wo[b] = layer.self_attn.o_proj.weight.detach(
                            ).float().cpu().numpy()
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    if b in blocks:
                        ap = t.as_tensor([width - widths[chunk[i]] - 1
                                          for i in range(nn)],
                                         device=z.device)
                        zb = z[t.arange(nn, device=z.device), :, ap, :]
                        zb = zb.detach().float().cpu().numpy()
                        Z[b].append(zb)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    xb = pp + layer.mlp.down_proj(hh)
            print(f'packet {st // BATCH + 1}/{(n + BATCH - 1) // BATCH}',
                  flush=True)
    return {b: np.concatenate(Z[b], 0) for b in blocks}, Wo


def read_vecs(Z, Wo, heads, hd=128):
    """Concatenated o_proj-projected head reads: (n, 5*4096)."""
    out = []
    for b in Z:
        W = Wo[b]                       # (4096, H*hd)
        cols = np.concatenate([W[:, h * hd:(h + 1) * hd]
                               for h in heads], 1)   # (4096, 5*hd)
        zz = Z[b]                       # (n, H, hd)
        zz5 = np.concatenate([zz[:, h, :] for h in heads], 1)  # (n, 5*hd)
        out.append(zz5 @ cols.T)        # (n, 4096) per block
    return np.concatenate(out, 1)       # (n, blocks*4096)


def nc_decode(X, y, folds, seed):
    """Two-fold held-out NC cosine decode; train-only centering (v2);
    perm p within folds."""
    accs = []
    rng = np.random.default_rng(seed)
    obs_pool = []
    classes = sorted(set(y))
    for tr_mask, te_mask in folds:
        mu = X[tr_mask].mean(0, keepdims=True)      # train-only centering
        Xc = X - mu
        Xs = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-8)
        cents = {}
        for c in classes:
            rows = [i for i in range(len(y)) if tr_mask[i] and y[i] == c]
            if not rows:
                continue
            cents[c] = Xs[rows].mean(0)
        cents = {c: v / (np.linalg.norm(v) + 1e-8)
                 for c, v in cents.items()}
        cc = sorted(cents)
        M = np.stack([cents[c] for c in cc])
        pred = M @ Xs[te_mask].T
        yte = [y[i] for i in range(len(y)) if te_mask[i]]
        pred = [cc[i] for i in pred.argmax(0)]
        accs.append(np.mean([a == b for a, b in zip(pred, yte)]))
        obs_pool.append((pred, yte))
    acc = float(np.mean(accs))
    n = sum(len(p) for p, _ in obs_pool)
    hit = sum(a == b for p, yte in obs_pool
              for a, b in zip(p, yte))
    ge = 0
    for _ in range(N_PERM):
        h2 = 0
        for p, yte in obs_pool:
            perm = rng.permutation(len(yte))
            yy2 = [yte[i] for i in perm]
            h2 += sum(a == b for a, b in zip(p, yy2))
        ge += h2 >= hit
    return acc, float((ge + 1) / (N_PERM + 1))


def folds_two(fact_idx):
    ev = [i for i in range(len(fact_idx)) if fact_idx[i] % 2 == 0]
    od = [i for i in range(len(fact_idx)) if fact_idx[i] % 2 == 1]
    m_ev = np.zeros(len(fact_idx), bool)
    m_ev[ev] = True
    m_od = ~m_ev
    return [(m_ev, m_od), (m_od, m_ev)]


def folds_strat(rows_sub):
    """(s+a)-parity stratified split (v2): within each place group,
    train = facts with (s_idx+a_idx) even -> each fold contains all
    4 places x 4 subjects x 4 acts. Deterministic, no seed."""
    s_ord = {s: i for i, s in enumerate(sorted({r['s'] for r in rows_sub}))}
    a_ord = {a: i for i, a in enumerate(sorted({r['a'] for r in rows_sub}))}
    tr = np.array([(s_ord[r['s']] + a_ord[r['a']]) % 2 == 0
                   for r in rows_sub], bool)
    return [(tr, ~tr), (~tr, tr)]


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, fact_idx = build_all(smoke)
    prompts = [r['prompt'] for r in rows]
    arms = sorted({r['arm'] for r in rows})
    labels = fact_labels(rows)
    model = Engine()
    res = {}
    try:
        Z, Wo = forward_z(model, prompts, Z_BLOCKS)
    finally:
        model.close()
    sets = dict(h32=HEADS32, h36=HEADS36)
    rng = np.random.default_rng(SEED)
    rand5 = [int(x) for x in rng.choice(32, N_RAND, replace=False)]
    sets['rand5'] = rand5
    sets['all32'] = tuple(range(32))
    for arm in arms:
        idx = [i for i, r in enumerate(rows) if r['arm'] == arm]
        fs = folds_strat([rows[i] for i in idx])
        arm_res = {}
        for sname, heads in sets.items():
            X = read_vecs({b: Z[b][idx] for b in Z}, Wo, list(heads))
            tg = {}
            for tname in TARGETS:
                y = [labels[i][tname] for i in idx]
                acc, p = nc_decode(X, y, fs, SEED)
                tg[tname] = dict(acc=round(acc, 4), p=round(p, 4))
            arm_res[sname] = tg
        res[arm] = arm_res
        print(f'{arm} done', flush=True)
    # verdicts on STD
    std = res['STD']
    best = max(TARGETS, key=lambda t: std['h32'][t]['acc'])
    a5 = std['h32'][best]['acc']
    ar = std['rand5'][best]['acc']
    p5 = std['h32'][best]['p']
    v1 = (f'CONTENT-TARGET:{best}' if (a5 - ar >= MARGIN and p5 < 0.05)
          else 'NO-DECODABLE-CONTENT')
    best_inv = max(TARGETS, key=lambda t: res['INV']['h32'][t]['acc'])
    a_inv = res['INV']['h32'][best_inv]['acc']
    v2 = 'STRUCT-LOCKED' if a5 - a_inv >= MARGIN else 'STRUCT-UNLOCKED'
    body = dict(phase=3935, smoke=smoke, prereg=
                'research/glm5/docs/P6Z_READ_DECODE_PREREG_v1.md',
                rand5=rand5, cells=res,
                verdict=dict(V1=v1, V2=v2, std_best=best,
                             a5=round(a5, 4), arand5=round(ar, 4),
                             p5=p5, a_inv=round(a_inv, 4)))
    name = 'smoke_report.json' if smoke else 'report.json'
    (OUT / name).write_text(json.dumps(body, ensure_ascii=False, indent=1),
                            encoding='utf-8')
    print(f'VERDICT: {body["verdict"]}', flush=True)
    return body


def selftest():
    assert Z_BLOCKS == (32, 36) and HEADS32 == (13, 4, 8, 26, 5)
    assert HEADS36 == (28, 30, 18, 19, 24) and SEED == 39351
    assert N_PERM == 1000 and MARGIN == 0.15
    rows, fact_idx = build_all(False)
    assert len(rows) == 320 and len(set(fact_idx)) == 64
    rows_std = [r for r in rows if r['arm'] == 'STD']
    assert len(rows_std) == 64
    fs0 = folds_strat(rows_std)
    import collections as _cl
    for m_tr, m_te in fs0:
        ps = _cl.Counter(rows_std[i]['p'] for i in range(64) if m_te[i])
        ss = _cl.Counter(rows_std[i]['s'] for i in range(64) if m_te[i])
        aa = _cl.Counter(rows_std[i]['a'] for i in range(64) if m_te[i])
        assert len(ps) == 4 and len(ss) == 4 and len(aa) == 4, (ps, ss, aa)
    assert all(r['arm'] in ('STD', 'BLANK', 'INV', 'BOX', 'SOMEONE')
               for r in rows)
    # nc_decode sanity: separable data → acc 1.0, p small; shuffled → low
    rng = np.random.default_rng(3)
    y = [0, 1] * 20
    X = np.stack([(rng.standard_normal(8) * (0.1 if yy == 0 else 0.1)
                   + np.eye(8)[yy] * 3.0) for yy in y])
    folds = folds_two([i // 2 for i in range(40)])
    acc, p = nc_decode(X, y, folds, 7)
    assert acc == 1.0 and p <= 0.01, (acc, p)
    X2 = rng.standard_normal((40, 8))
    acc2, p2 = nc_decode(X2, y, folds, 7)
    assert acc2 < 0.6 and p2 > 0.05, (acc2, p2)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
