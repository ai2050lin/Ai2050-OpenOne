# -*- coding: utf-8 -*-
"""P6z recheck (3943): rerun 3935 five-head decode with fixed z-capture.
P6af (3941) audit: attention z layout = (nn, width, H, hd); answer pos =
width-1 under left padding. Original p6z.forward_z had both wrong
(ap = width-len-1 lands in pad region; z[arange, :, ap, :] takes
head=ap over all positions, then read_vecs treats dim1 as heads).
This run captures BROKEN (verbatim 3935) and FIXED from the same
forward; protocol/thresholds/seeds identical to 3935.
Prereg: research/glm5/docs/P6Z_RECHECK_PREREG_v1.md
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from kv_bf_glm9 import Engine                                    # noqa: E402
import p6z_read_decode as p6z                                    # noqa: E402

OUT = Path('tests/gpt5/result/p6z_recheck')
Z_BLOCKS = p6z.Z_BLOCKS
SEED = p6z.SEED
BATCH = p6z.BATCH
TARGETS = p6z.TARGETS
HEADS32 = p6z.HEADS32
REPRO_TOL = 0.02


def forward_z2(model, prompts, blocks):
    """Dual capture at blocks: BROKEN (verbatim 3935 indexing) and
    FIXED (answer pos width-1, correct layout) + o_proj weights.
    Returns Zb, Zf: {b: (n, K, hd)} arrays, Wo {b: (4096, H*hd)}.
    BROKEN zb = z[arange, :, ap_broken, :] -> (nn, width, hd);
    FIXED  zf = z[arange, ap_fixed, :, :] -> (nn, H, hd)."""
    t = model.t
    n = len(prompts)
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    widths = [len(x) for x in enc]
    width = ((max(widths) + 7) // 8) * 8
    Zb = {b: [] for b in blocks}
    Zf = {b: [] for b in blocks}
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
                        ar = t.arange(nn, device=z.device)
                        ap_broken = t.as_tensor(
                            [width - widths[chunk[i]] - 1
                             for i in range(nn)], device=z.device)
                        zb = z[ar, :, ap_broken, :]
                        zf = z[ar, width - 1, :, :]
                        Zb[b].append(zb.detach().float().cpu().numpy())
                        Zf[b].append(zf.detach().float().cpu().numpy())
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    xb = pp + layer.mlp.down_proj(hh)
            print(f'packet {st // BATCH + 1}/{(n + BATCH - 1) // BATCH}',
                  flush=True)
    cat = lambda D: {b: np.concatenate(D[b], 0) for b in D}
    return cat(Zb), cat(Zf), Wo


def run_cell(Z, Wo, rows, idx, sets):
    """Decode 3 targets for each headset on rows[idx]; p6z machinery."""
    labels = p6z.fact_labels(rows)
    fs = p6z.folds_strat([rows[i] for i in idx])
    arm_res = {}
    for sname, heads in sets.items():
        X = p6z.read_vecs({b: Z[b][idx] for b in Z}, Wo, list(heads))
        tg = {}
        for tname in TARGETS:
            y = [labels[i][tname] for i in idx]
            acc, p = p6z.nc_decode(X, y, fs, SEED)
            tg[tname] = dict(acc=round(acc, 4), p=round(p, 4))
        arm_res[sname] = tg
    return arm_res


def best_of(cell, sname='h32', arm='STD'):
    tg = cell[arm][sname]
    bt = max(TARGETS, key=lambda t: tg[t]['acc'])
    return bt, tg[bt]['acc'], tg[bt]['p']


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, _ = p6z.build_all(smoke)
    prompts = [r['prompt'] for r in rows]
    arms = sorted({r['arm'] for r in rows})
    model = Engine()
    try:
        Zb, Zf, Wo = forward_z2(model, prompts, Z_BLOCKS)
    finally:
        model.close()
    sets = dict(h32=HEADS32, h36=p6z.HEADS36)
    sets['rand5'] = p6z.__dict__.get('rand5') or [3, 26, 31, 13, 17]
    sets['all32'] = tuple(range(32))
    cells = {}
    for cap, Z in (('broken', Zb), ('fixed', Zf)):
        cap_res = {}
        for arm in arms:
            idx = [i for i, r in enumerate(rows) if r['arm'] == arm]
            cap_res[arm] = run_cell(Z, Wo, rows, idx, sets)
            print(f'{cap}/{arm} done', flush=True)
        cells[cap] = cap_res
    # R1/R2 on FIXED
    bt_f, a5_f, p5_f = best_of(cells['fixed'])
    _, ar_f, _ = best_of(cells['fixed'], 'rand5')
    v1 = (f'CONTENT-TARGET:{bt_f}' if (a5_f - ar_f >= p6z.MARGIN
                                      and p5_f < 0.05)
          else 'NO-DECODABLE-CONTENT')
    bt_fi, a_inv_f, _ = best_of(cells['fixed'], 'h32', 'INV')
    v2 = 'STRUCT-LOCKED' if a5_f - a_inv_f >= p6z.MARGIN \
        else 'STRUCT-UNLOCKED'
    # R3: BROKEN repro check vs 3935 report (main only; smoke has 4 facts
    # so its cells cannot reproduce the 64-fact baseline)
    old_path = Path('tests/gpt5/result/p6z_read_decode/report.json')
    repro, repro_diffs = None, {}
    if smoke:
        repro = 'SKIPPED-SMOKE'
    elif old_path.exists():
        old = json.loads(old_path.read_text(encoding='utf-8'))
        diffs = []
        for arm in ('STD', 'INV'):
            for s in ('h32', 'rand5'):
                for tname in TARGETS:
                    d = abs(cells['broken'][arm][s][tname]['acc']
                            - old['cells'][arm][s][tname]['acc'])
                    diffs.append(d)
        repro_diffs = dict(max_diff=round(max(diffs), 4),
                           n_cells=len(diffs))
        repro = max(diffs) <= REPRO_TOL
    verdict_3935 = dict(V1='NO-DECODABLE-CONTENT',
                        V2='STRUCT-UNLOCKED')
    if repro == 'SKIPPED-SMOKE':
        r3 = 'SMOKE-SKIP'
    elif repro is None:
        r3 = 'NO-BASELINE'
    elif not repro:
        r3 = 'CAPTURE-IRREPRODUCIBLE'
    elif (v1, v2) != (verdict_3935['V1'], verdict_3935['V2']):
        r3 = 'OVERTURNED'
    else:
        r3 = 'VERDICT-ROBUST'
    # R4: per-head profile on FIXED, STD arm, L32
    idx_std = [i for i, r in enumerate(rows) if r['arm'] == 'STD']
    labels = p6z.fact_labels(rows)
    fs = p6z.folds_strat([rows[i] for i in idx_std])
    profile = {}
    for hh in range(32):
        X = p6z.read_vecs({b: Zf[b][idx_std] for b in Zf}, Wo, [hh])
        profile[hh] = {t: round(p6z.nc_decode(
            X, [labels[i][t] for i in idx_std], fs, SEED)[0], 4)
            for t in TARGETS}
    body = dict(phase=3943, smoke=smoke, prereg=
                'research/glm5/docs/P6Z_RECHECK_PREREG_v1.md',
                width_note='answer pos = width-1; layout (nn,width,H,hd)',
                cells=cells, per_head_fixed=profile,
                repro=repro_diffs,
                verdict=dict(R1=v1, R2=v2, R3=r3,
                             fixed_best=bt_f, a5=round(a5_f, 4),
                             arand5=round(ar_f, 4), p5=p5_f,
                             a_inv=round(a_inv_f, 4)))
    name = 'smoke_report.json' if smoke else 'report.json'
    (OUT / name).write_text(json.dumps(body, ensure_ascii=False, indent=1),
                            encoding='utf-8')
    print(f'VERDICT: {body["verdict"]}', flush=True)
    return body


def selftest():
    assert Z_BLOCKS == (32, 36) and SEED == 39351 and TARGETS == \
        ('subj', 'act', 'place')
    rows, fact_idx = p6z.build_all(False)
    assert len(rows) == 320 and len(set(fact_idx)) == 64
    # dual-capture index sanity on a synthetic z tensor
    nn, width, H, hd = 2, 16, 32, 4
    z = np.arange(nn * width * H * hd, dtype=np.float64).reshape(
        nn, width, H, hd)
    ap_broken = np.array([width - 5 - 1, width - 7 - 1])
    zb = z[np.arange(nn), :, ap_broken, :]       # (nn, width, hd)
    zf = z[np.arange(nn), width - 1, :, :]       # (nn, H, hd)
    assert zb.shape == (nn, width, hd) and zf.shape == (nn, H, hd)
    # broken takes head=ap over ALL positions (verbatim 3935 behaviour);
    # fixed takes ALL heads at answer position -> different slices
    assert np.array_equal(zb[0], z[0, :, ap_broken[0], :])
    assert np.array_equal(zf[0], z[0, width - 1])
    assert not np.array_equal(zb[0, :H, :], zf[0])
    # read_vecs consumes (n, K, hd=128) either way
    Wo = {32: np.random.default_rng(0).standard_normal((64, 32 * 128))}
    zf2 = np.random.default_rng(1).standard_normal((nn, 32, 128))
    Xf = p6z.read_vecs({32: zf2}, Wo, list(HEADS32))
    assert Xf.shape == (nn, Wo[32].shape[0])
    # nc_decode sanity (same as 3935)
    rng = np.random.default_rng(3)
    y = [0, 1] * 20
    X = np.stack([(rng.standard_normal(8) * 0.1
                   + np.eye(8)[yy] * 3.0) for yy in y])
    folds = p6z.folds_two([i // 2 for i in range(40)])
    acc, p = p6z.nc_decode(X, y, folds, 7)
    assert acc == 1.0 and p <= 0.01, (acc, p)
    X2 = rng.standard_normal((40, 8))
    acc2, p2 = p6z.nc_decode(X2, y, folds, 7)
    assert acc2 < 0.6 and p2 > 0.05, (acc2, p2)
    # best_of picks argmax
    fake = {'STD': {'h32': {'subj': {'acc': .3, 'p': .5},
                            'act': {'acc': .9, 'p': .01},
                            'place': {'acc': .2, 'p': .5}}}}
    assert best_of(fake) == ('act', 0.9, 0.01)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
