"""P4147: tail-channel x head-atlas alignment -- is the L31 tense head
cluster (P4141 top-5: h3/h10/h12/h13/h4) the WRITER of the tail-state
channel? Method: head KO (zero head block before o_proj) on glm4-9b T_ref
frame, measure behavioral endpoint (nat_gap), post-KO delta field (row31
last column), and late-band tail swap +/- KO.
NOTE: planned phase number 4146 was taken by a parallel industry-line
entry (23:52); this experiment runs as 4147 per the renumbering rule.
Model: glm4-9b, P4130 swap pipeline (SUF_LEN set to 1). PREREG_v1 frozen.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4130_glm_ladder as M130            # glm swap pipeline (SUF_LEN global)
import p4141_head_stage_c as M141          # frozen T_ref frames
import p4129_dirfamily2 as M29             # PAST_W / FUT_W probes

M130.SUF_LEN = 1                            # tail = last column only

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4147_head_writer')
ROW30 = 29                                  # after block 29 (pre-KO control)
ROW31 = 30                                  # after block 30 (post-KO site)
KO_LAYER_B = 30                             # block index 30 == layer L31
CLUSTER = [3, 10, 12, 13, 4]                # P4141 top-5 heads
LATE_FROM = 20                              # swap band: after-block 20..39
SWAP_LAYERS = set(range(LATE_FROM + 1, M130.LAYERS + 1))
SEED = 4147
HEAD_DIM = 128
GATE = 0.5

log_lines = []


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    log_lines.append(line)


def fwd(model, texts, ko=None, swap_dst=None):
    """Unified forward.
    ko = (block_idx, [heads]): zero those head blocks of attention output
    before o_proj at that block.
    swap_dst = (n, LAYERS, 1, 4096): inject dst[:, b, 0] at the last position
    after block b for b+1 in SWAP_LAYERS (P4130 'last' convention).
    Returns logits (n,V), row30 (n,4096), row31 (n,4096), donor_allcol
    (LAYERS, n, 4096) (last-position state after every block).
    """
    import torch as t
    nn = len(texts)
    ids_list = [model.tok.encode(s, add_special_tokens=False)
                for s in texts]
    assert max(len(s) for s in ids_list) <= M130.FIX_W - M130.SUF_LEN
    ids, vb, pos, mask, width = M130._build_batch_w(
        ids_list, model.tok.pad_token_id, 'cuda', M130.FIX_W)
    lp = width - 1
    assert bool(vb[:, lp].all())
    ar = t.arange(nn, device='cuda')
    ds = None if swap_dst is None else t.from_numpy(
        np.ascontiguousarray(swap_dst)).cuda()
    row30, row31, allcol = [], [], []
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        for b in range(M130.LAYERS):
            with model.block(b) as layer:
                q, k, v = model.qkv(layer, xb, ang)
                z = model.attention(layer, q, k, v, mask)
                zr = z.reshape(nn, width, -1)
                if ko is not None and b == ko[0]:
                    for h in ko[1]:
                        zr[:, :, h * HEAD_DIM:(h + 1) * HEAD_DIM] = 0
                pp = xb + layer.self_attn.o_proj(zr)
                h2 = layer.post_attention_layernorm(pp)
                hh = model.mlp_hidden(layer, h2)
                xb = pp + layer.mlp.down_proj(hh)
            allcol.append(xb[ar][:, lp].float().cpu())
            if b == ROW30:
                row30.append(xb[ar][:, lp].float().cpu())
            if b == ROW31:
                row31.append(xb[ar][:, lp].float().cpu())
            if ds is not None and b + 1 in SWAP_LAYERS:
                xb[ar, t.full((nn,), lp, device='cuda')] = \
                    ds[:, b, -1].to(xb.dtype)
        fin = xb[ar][:, lp].float()
        lg = model.logits(fin.to(model.decoder.norm.weight.dtype))
    return (lg.float().cpu().numpy(), t.stack(row30)[0].numpy(),
            t.stack(row31)[0].numpy(), t.stack(allcol).numpy())


def gap_mean(logits, aid, bid):
    """Logit-domain endpoint (softmax probability gap is ~2e-4 on this
    material -- probe PREREG note): mean logit(PAST_W) - mean logit(FUT_W)."""
    return logits[:, aid].mean(1) - logits[:, bid].mean(1)


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def run_smoke():
    from kv_bf_glm9 import Engine
    model = Engine()
    fam = M141.build_frames()['T_ref']
    texts = fam['texts'][:4]
    tok = model.tok
    aid = [tok.encode(w, add_special_tokens=False)[0] for w in M29.PAST_W]
    bid = [tok.encode(w, add_special_tokens=False)[0] for w in M29.FUT_W]
    lg, r30, r31, allcol = fwd(model, texts)
    assert lg.shape[0] == 4 and r30.shape == (4, 4096)
    assert allcol.shape == (M130.LAYERS, 4, 4096), allcol.shape
    g = gap_mean(lg, aid, bid)
    assert abs(g[0] - g[1]) > 1e-6, 'gap not sensitive'
    # KO single cluster head: downstream rows change, pre-KO row30 invariant
    lg2, r30b, r31b, _ = fwd(model, texts, ko=(KO_LAYER_B, [10]))
    assert np.abs(lg2 - lg).max() > 1e-6, 'KO had no effect'
    assert np.allclose(r30b, r30, atol=1e-4), 'row30 moved (KO layer wrong)'
    assert np.abs(r31b - r31).max() > 1e-6, 'row31 did not change'
    # swap-only via unified fwd
    dst = np.zeros((2, M130.LAYERS, 1, 4096), dtype=np.float32)
    dst[:, LATE_FROM:, 0, :] = np.transpose(allcol[LATE_FROM:, 0:2],
                                            (1, 0, 2))
    lg3, _, _, _ = fwd(model, texts[1:3], swap_dst=dst)
    assert np.isfinite(lg3).all()
    log(f'smoke: gap {g[:2].round(3)}; KO + unified-swap pipelines PASS')
    log('smoke PASS')
    return True


def run_main():
    t0 = time.time()
    from kv_bf_glm9 import Engine
    model = Engine()
    tok = model.tok
    fam = M141.build_frames()['T_ref']
    texts = fam['texts']                        # 40 rows: past/future interl.
    n2 = len(texts) // 2
    aid = [tok.encode(w, add_special_tokens=False)[0] for w in M29.PAST_W]
    bid = [tok.encode(w, add_special_tokens=False)[0] for w in M29.FUT_W]
    rng = np.random.RandomState(SEED)
    others = [h for h in range(32) if h not in CLUSTER]
    ko_rand31 = sorted(rng.choice(others, 5, replace=False).tolist())
    ko_rand20 = sorted(rng.choice(range(32), 5, replace=False).tolist())
    report = {'phase': 4147, 'seed': SEED, 'cluster': CLUSTER,
              'ko_rand31': ko_rand31, 'ko_rand20': ko_rand20,
              'ko_layer_block': KO_LAYER_B}

    # ---------- base ----------
    lg0, r30_0, r31_0, allcol0 = fwd(model, texts)
    g0 = gap_mean(lg0, aid, bid)
    nat0 = float(g0[0::2].mean() - g0[1::2].mean())
    d31 = r31_0[0::2] - r31_0[1::2]
    dc31 = unit(d31.mean(0))
    n31 = float(np.linalg.norm(d31.mean(0)))
    log(f'base: nat={nat0:+.4f} |d_cell31|={n31:.2f}')
    report['base'] = {'nat': nat0, 'n31': n31,
                      'gaps': [float(x) for x in g0]}

    # ---------- KO arms ----------
    ko_res = {}
    for name, ko in (('cluster', (KO_LAYER_B, CLUSTER)),
                     ('rand31', (KO_LAYER_B, ko_rand31)),
                     ('rand20', (20, ko_rand20))):
        lg, r30, r31, _ = fwd(model, texts, ko=ko)
        inv = float(np.abs(r30 - r30_0).max())   # pre-KO layer invariance
        g = gap_mean(lg, aid, bid)
        nat = float(g[0::2].mean() - g[1::2].mean())
        d31k = r31[0::2] - r31[1::2]
        dc31k = unit(d31k.mean(0))
        n31k = float(np.linalg.norm(d31k.mean(0)))
        ko_res[name] = {'nat': nat, 'n31': n31k,
                        'cos_dc31': float(dc31k @ dc31),
                        'row30_invariance': inv,
                        'drop_nat': 1 - abs(nat) / (abs(nat0) + 1e-12),
                        'drop_n31': 1 - n31k / (n31 + 1e-12)}
        log(f'KO {name}: nat={nat:+.4f} (drop {ko_res[name]["drop_nat"]:.2f}) '
            f'|d_cell31|={n31k:.2f} '
            f'(drop {ko_res[name]["drop_n31"]:.2f}) '
            f'cos={ko_res[name]["cos_dc31"]:+.3f} inv={inv:.1e}')
        # invariance assert only for KOs at the L31 block (row30 is upstream
        # of them); early-layer KOs legitimately change row30 (downstream)
        if ko[0] == KO_LAYER_B:
            assert inv < 1e-3, f'KO {name}: row30 moved ({inv:.1e})'
    report['ko'] = ko_res

    # ---------- swap arms (donor past rows -> recipient future rows) ----------
    donor_all = allcol0[:, 0::2, :]              # (LAYERS, n2, 4096) past rows
    dst = np.zeros((n2, M130.LAYERS, 1, 4096), dtype=np.float32)
    dst[:, LATE_FROM:, 0, :] = np.transpose(donor_all[LATE_FROM:], (1, 0, 2))
    lg_s, _, _, _ = fwd(model, texts[1::2], swap_dst=dst)
    g_s = gap_mean(lg_s, aid, bid)
    rec_swap = float((g_s - g0[1::2]).mean() / (nat0 + 1e-12))
    log(f'swap only: rec={rec_swap:+.3f}')
    # swap + KO cluster (same forward)
    lg_sk, _, _, _ = fwd(model, texts[1::2], ko=(KO_LAYER_B, CLUSTER),
                         swap_dst=dst)
    g_sk = gap_mean(lg_sk, aid, bid)
    rec_sk = float((g_sk - g0[1::2]).mean() / (nat0 + 1e-12))
    log(f'swap+KO cluster: rec={rec_sk:+.3f}')
    report['swap_only_rec'] = rec_swap
    report['swap_ko_rec'] = rec_sk
    report['swap_per_pair'] = {'swap': [float(x) for x in g_s],
                               'swap_ko': [float(x) for x in g_sk]}

    # ---------- frozen gates ----------
    w_nat = bool(ko_res['cluster']['drop_nat'] >= GATE
                 and ko_res['rand31']['drop_nat'] < GATE
                 and ko_res['rand20']['drop_nat'] < GATE)
    w_delta = bool(ko_res['cluster']['drop_n31'] >= GATE
                   and ko_res['rand31']['drop_n31'] < GATE
                   and ko_res['rand20']['drop_n31'] < GATE)
    w_swap = bool(abs(rec_sk) >= GATE * abs(rec_swap))
    if w_nat and w_delta:
        verdict = 'TAIL_WRITER_CONFIRMED'
    elif w_nat:
        verdict = 'CLUSTER_DOWNSTREAM_READER'
    else:
        verdict = 'TAIL_WRITER_REJECTED'
    report.update({'W_nat': w_nat, 'W_delta': w_delta, 'W_swap': w_swap,
                   'verdict': verdict, 'elapsed_s': time.time() - t0})
    log(f'VERDICT: {verdict} (W_nat={w_nat} W_delta={w_delta} '
        f'W_swap={w_swap})')
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    return verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['smoke', 'main'])
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    if a.stage == 'smoke':
        run_smoke()
    else:
        run_main()
    suffix = '' if a.stage == 'main' else '_smoke'
    with open(os.path.join(RES, f'run_log{suffix}.txt'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(log_lines))


if __name__ == '__main__':
    main()
