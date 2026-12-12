# -*- coding: utf-8 -*-
"""P6w (3932): cat mid-window class->group recoding — held-out nearest-
centroid decode of cat-span states (class 16-way vs group 4-way) across
layers. Prereg P6W_CAT_RECODE_PREREG_v1.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from kv_bf_glm9 import Engine                                    # noqa: E402
import p6c_isa_expanded as p6c                                   # noqa: E402
import p6h_seed_replication as p6h                               # noqa: E402

OUT = Path('tests/gpt5/result/p6w_cat_recode')
LAYERS = (2, 6, 10, 14, 18, 22, 26, 30, 38)
VALLEY = (14, 18)
N_PERM = 200
SEED = 39321
G_GATE = 0.05
C_GATE = 0.10


def cat_states(model, rows, cat_spans, layers):
    """Per-row cat-span mean state at each layer (n, d) per layer."""
    enc = [model.tok.encode(r['prompt'], add_special_tokens=False)
           for r in rows]
    widths = [len(x) for x in enc]
    width = ((max(widths) + 7) // 8) * 8
    H = {L: [] for L in layers}
    t = model.t
    with t.no_grad():
        for st in range(0, len(rows), p6h.BATCH if hasattr(p6h, 'BATCH')
                        else 12):
            chunk = list(range(st, min(st + 12, len(rows))))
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
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(max(layers) + 1):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    xb = pp + layer.mlp.down_proj(hh)
                    if b in layers:
                        xn = xb.detach().float().cpu().numpy()
                        for i, gi in enumerate(chunk):
                            w0 = width - widths[gi]
                            cs = [w0 + j for j in cat_spans[gi]]
                            H[b].append(xn[i, cs].mean(0))
            print(f'packet {st // 12 + 1}/'
                  f'{(len(rows) + 11) // 12}', flush=True)
    return {L: np.stack(v) for L, v in H.items()}


def nc_decode(X, y, tr_mask, classes):
    """Nearest-centroid (cosine) held-out decode; returns acc on test."""
    trX, ytr = X[tr_mask], y[tr_mask]
    cents_list, cmap = [], []
    for c in classes:
        if (ytr == c).any():
            cents_list.append(trX[ytr == c].mean(0))
            cmap.append(c)
    cents = np.stack(cents_list)
    cmap = np.array(cmap)

    def nrm(a):
        return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)

    trn, ten, cn = nrm(X[tr_mask]), nrm(X[~tr_mask]), nrm(cents)
    sim = ten @ cn.T
    pred = cmap[np.argmax(sim, 1)]
    return float(np.mean(pred == y[~tr_mask]))


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    model = Engine()
    try:
        rows, ents, l1_names, gmap = p6c.build_rows(False)
        if smoke:
            rows = rows[:120]
        cat_spans = p6c.cat_spans_of(model, rows)
        cls_idx = {nm: k for k, nm in enumerate(l1_names)}
        keep = [i for i, r in enumerate(rows) if r['cat'] in cls_idx]
        rows = [rows[i] for i in keep]
        cat_spans = [cat_spans[i] for i in keep]
        y_cls = np.array([cls_idx[r['cat']] for r in rows])
        y_grp = np.array([gmap[r['cat']] for r in rows])
        ents_list = [e for e, _ in ents]
        ei = {e: k for k, e in enumerate(ents_list)}
        eidx = np.array([ei[r['entity']] for r in rows])
        tr_mask = (eidx % 2 == 0)
        print(f'n={len(rows)} n_tr={int(tr_mask.sum())}', flush=True)
        H = cat_states(model, rows, cat_spans, LAYERS)
    finally:
        model.close()
    rng = np.random.default_rng(SEED)
    cls16 = sorted(set(y_cls.tolist()))
    grp4 = sorted(set(y_grp.tolist()))
    rep = {}
    nperm = 20 if smoke else N_PERM
    for L in LAYERS:
        X = H[L]
        acc_c = nc_decode(X, y_cls, tr_mask, cls16)
        acc_g = nc_decode(X, y_grp, tr_mask, grp4)
        pc = float(np.mean([nc_decode(X, rng.permutation(y_cls), tr_mask,
                                      cls16) >= acc_c
                            for _ in range(nperm)]))
        pg = float(np.mean([nc_decode(X, rng.permutation(y_grp), tr_mask,
                                      grp4) >= acc_g
                            for _ in range(nperm)]))
        maj_c = float(np.max(np.bincount(y_cls[~tr_mask])) /
                      (~tr_mask).sum())
        maj_g = float(np.max(np.bincount(y_grp[~tr_mask])) /
                      (~tr_mask).sum())
        rep[L] = dict(acc_class=round(acc_c, 4), acc_group=round(acc_g, 4),
                      p_class=round(pc, 4), p_group=round(pg, 4),
                      maj_class=round(maj_c, 4), maj_group=round(maj_g, 4))
        print(f'L{L}: {rep[L]}', flush=True)
    if smoke:
        (OUT / 'smoke_report.json').write_text(
            json.dumps(dict(phase=3932, smoke=True, profile=rep),
                       ensure_ascii=False, indent=1), encoding='utf-8')
        print('smoke ok', flush=True)
        return rep
    av = lambda k: float(np.mean([rep[L][k] for L in VALLEY]))
    ac2, ag2 = rep[2]['acc_class'], rep[2]['acc_group']
    d_c, d_g = ac2 - av('acc_class'), ag2 - av('acc_group')
    late_ok = min(rep[30]['acc_class'], rep[38]['acc_class']) >= \
        ac2 - 0.05
    if d_g <= G_GATE and d_c >= C_GATE:
        v = 'RECODE-KEEP-GROUP'
    elif d_c >= C_GATE and d_g >= C_GATE:
        v = 'ERASE-ALL'
    elif d_c < C_GATE:
        v = 'KEEP-ALL'
    else:
        v = 'GROUP-DROPS-TOO'
    body = dict(phase=3932, smoke=False, verdict=v,
                prereg='research/glm5/docs/P6W_CAT_RECODE_PREREG_v1.md',
                profile={str(L): rep[L] for L in LAYERS},
                d_class_valley=round(d_c, 4), d_group_valley=round(d_g, 4),
                class_late_recovered=bool(late_ok),
                n=len(rows), n_tr=int(tr_mask.sum()))
    (OUT / 'report.json').write_text(
        json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'd_class={d_c:.4f} d_group={d_g:.4f} late={late_ok}', flush=True)
    print(f'VERDICT: {v}', flush=True)
    return body


def selftest():
    assert LAYERS[0] == 2 and LAYERS[-1] == 38 and len(LAYERS) == 9
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 8)) * 0.05
    # separable synthetic: classes offset in opposite directions
    X[:20, 0] += 1.0
    X[20:, 0] -= 1.0
    y = np.array([0] * 20 + [1] * 20)
    tr = np.zeros(40, bool)
    tr[::2] = True
    acc = nc_decode(X, y, tr, [0, 1])
    assert acc == 1.0, acc
    rows, ents, l1n, gmap = p6c.build_rows(False)
    assert len(rows) == 1088 and len(l1n) == 16
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
