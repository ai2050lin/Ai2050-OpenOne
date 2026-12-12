"""P4003 / E1b: SAE feature-ablation causal spectrum on gemma-3-4b-it.
Q3 (E1 third question): can SAE features separate the loss account (dCE)
from the content account (answer-position argmax flip)? Ablation
x' = x - f_k * d_k at resid_post L29 (all valid positions), recompute
blocks 30..33 + logits. Feature pool from NAT forward only (no leakage).
Frozen in PREREG P4003_E1B_TWO_ACCOUNTS_PREREG_v1.md; no SAELens."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, 'tests/glm5')
sys.path.insert(0, 'tests/gpt5')
import p6c_isa_expanded as p6c                                   # noqa: E402
from p3970_d9_fourth_model import g_fwd_layer                    # noqa: E402
from p4002_e1a_gemma_scope import load_sae, sae_encode, sha256   # noqa: E402

OUT = Path('tests/gpt5/result/p4003_e1b_two_accounts')
PREREG = 'research/glm5/docs/P4003_E1B_TWO_ACCOUNTS_PREREG_v2.md'
ABL_LAYER = 29
TOP_M = 96
RAND_N = 32
SET_K = 16
FLIP_MIN = 0.05
RATIO = 2.0
SEED = 20261212
CHUNK = 8
T0 = 0.0
YES_ID = None
NO_ID = None


def log(msg):
    print(f'[{time.time() - T0:6.0f}s] {msg}', flush=True)


def ce_stats(logits_t, ids_t, vb_t, valid_ce):
    """logits (n,W,V) torch on gpu float32; ids (n,W) long; vb (n,W) bool;
    valid_ce (n,W-1) bool: position p predicts token p+1.
    Returns per-row (ce_mean (n,), argmax_at_last (n,)) as numpy."""
    import torch
    lp = torch.log_softmax(logits_t.float(), dim=-1)
    tgt = ids_t[:, 1:]
    ce_tok = -lp[:, :-1, :].gather(-1, tgt[..., None])[..., 0]
    mask = valid_ce.float()
    ce_row = (ce_tok * mask).sum(-1) / mask.sum(-1).clamp(min=1)
    p_last = vb_t.float().sum(-1).long() - 1
    r = torch.arange(logits_t.shape[0], device=logits_t.device)
    am = logits_t[r, p_last, :].argmax(-1)
    if YES_ID is not None:
        lyl = logits_t[r, p_last, YES_ID[0]]
        ln_ = logits_t[r, p_last, NO_ID[0]]
        bc = (lyl > ln_)  # True = 答'是'
        bc = bc.cpu().numpy()
    else:
        bc = None
    return ce_row.cpu().numpy(), am.cpu().numpy(), bc


def abl_stats(gm, xb29, vb_t, fmat, k, d_k, ids_t, valid_ce, ang,
              mask):
    """Ablate feature k: xb' = xb - f_k*d_k on valid positions, recompute
    blocks ABL_LAYER+1..end, logits, stats. xb29 (n,W,2560) torch gpu."""
    import torch
    t = gm.t
    assert fmat.dim() == 3 and fmat.shape[-1] == 16384, (
        f'fmat {tuple(fmat.shape)}')
    assert d_k.shape == (2560,), tuple(d_k.shape)
    assert xb29.shape[-1] == 2560, tuple(xb29.shape)
    delta = fmat[..., k][..., None] * d_k[None, None, :]
    assert delta.shape == xb29.shape, (
        f'delta {tuple(delta.shape)} vs xb29 {tuple(xb29.shape)}')
    # engine runs bf16; ablation computed fp32 then cast back
    # (documented precision limit: deltas below bf16 ulp at large
    # activations round away; recorded in report diagnostics)
    xb = (xb29.float() - delta * vb_t[..., None]).to(xb29.dtype)
    res_local = dict(dtype=str(xb29.dtype))
    with t.no_grad():
        for b in range(ABL_LAYER + 1, len(gm.decoder.layers)):
            xb, _, _ = g_fwd_layer(gm, b, xb, ang, mask)
        lg = gm.logits(xb)
    return ce_stats(lg, ids_t, vb_t, valid_ce)


def run_selftest():
    import torch
    t = torch
    # 1) ablation arithmetic: subtracted feature contribution is exactly
    #    removable and re-addable
    x = t.randn(3, 5, 7, dtype=t.float32)
    f = t.rand(3, 5, 4)
    d = t.randn(7)
    k = 2
    vb = t.ones(3, 5, dtype=t.bool)
    delta = f[..., k][..., None] * d[None, None, :]
    x2 = x - delta * vb[..., None].to(x.dtype)
    assert torch.equal(x2 + delta, x) or \
        (x2 + delta - x).abs().max() < 1e-5
    # valid-mask only ablation leaves pad rows untouched
    vb2 = t.tensor([[True, True, False, False, False]] * 3)
    x3 = x - delta * vb2[..., None].to(x.dtype)
    assert torch.equal(x3[:, 2:], x[:, 2:])
    # 2) JumpReLU formula on synthetic CPU tensors
    x1 = t.tensor([[0.4, 1.5]], dtype=t.float32)
    b_dec = t.zeros(2)
    w_enc = t.eye(2)
    thr = t.tensor([1.0, 1.0])
    pre = (x1 - b_dec) @ w_enc
    f1 = pre * (pre > thr).float()
    assert f1[0, 0] == 0.0 and f1[0, 1] == 1.5, f1
    # 3) CE hand case: uniform logits -> ln2
    lg = t.zeros(1, 2, 4)
    ids = t.tensor([[3, 1]])
    vce = t.ones(1, 1, dtype=t.bool)
    vb3 = t.ones(1, 2, dtype=t.bool)
    ce_row, _, _ = ce_stats(lg, ids, vb3, vce)
    assert abs(ce_row[0] - float(np.log(4.0))) < 1e-5, ce_row
    # 4) flip logic via argmax at last
    lg = t.zeros(1, 3, 4)
    lg[0, 2, 1] = 5.0
    _, am, bc = ce_stats(lg, t.tensor([[3, 3, 3]]),
                         t.ones(1, 3, dtype=t.bool),
                         t.ones(1, 2, dtype=t.bool))
    assert am[0] == 1 and bc is None
    # 5) ranking determinism (stable sort on ties)
    a = np.array([3.0, 1.0, 3.0, 2.0])
    r1 = np.argsort(-a, kind='stable')
    r2 = np.argsort(-a, kind='stable')
    assert list(r1) == list(r2) == [0, 2, 3, 1]
    # 6) pool selection independence: uses only NAT stats + rng
    mass = np.random.default_rng(0).random(1000)
    pool = select_pool(mass, np.random.default_rng(SEED))
    assert len(pool['top']) == TOP_M and len(pool['rand']) == RAND_N
    assert set(pool['top']).isdisjoint(pool['rand'])
    pool2 = select_pool(mass, np.random.default_rng(SEED))
    assert pool['rand'] == pool2['rand'] and pool['top'] == pool2['top']
    print('selftest ok', flush=True)


def select_pool(mass, rng):
    """TOP_M by mass desc (stable) + RAND_N from active non-top, seeded."""
    top = list(np.argsort(-mass, kind='stable')[:TOP_M])
    active = np.nonzero(mass > 0)[0]
    cand = np.array([i for i in active if i not in set(top)])
    pick = rng.choice(cand, size=min(RAND_N, len(cand)), replace=False)
    return {'top': top, 'rand': [int(i) for i in sorted(pick)]}


def prep_chunk(gm, enc_chunk):
    import torch
    t = gm.t
    n = len(enc_chunk)
    width = ((max(len(x) for x in enc_chunk) + 7) // 8) * 8
    ids = t.full((n, width), gm.tok.pad_token_id, dtype=t.long,
                 device='cuda')
    vb = t.zeros((n, width), dtype=t.bool, device='cuda')
    for i, x in enumerate(enc_chunk):
        ids[i, -len(x):] = t.tensor(x, device='cuda')
        vb[i, -len(x):] = True
    pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
    mask = vb[:, None, None, :] & t.ones(
        width, width, dtype=t.bool, device='cuda').tril()
    ang = gm.rope(ids, pos)
    return ids, vb, mask, ang


def forward_full(gm, ids, vb, mask, ang):
    """Full 34-block forward. Returns (xb29 (n,W,2560), logits)."""
    import torch
    t = gm.t
    xb = gm.decoder.embed_tokens(ids).cuda()
    xb29 = None
    with t.no_grad():
        for b in range(len(gm.decoder.layers)):
            xb, _, _ = g_fwd_layer(gm, b, xb, ang, mask)
            if b == ABL_LAYER:
                xb29 = xb.detach().clone()
        lg = gm.logits(xb)
    return xb29, lg


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(mode='smoke' if smoke else 'main',
               t_start=time.strftime('%Y-%m-%d %H:%M:%S'))
    res['frozen'] = dict(script=sha256(__file__)[:16],
                         prereg=sha256(PREREG)[:16])
    sae = load_sae(ABL_LAYER)
    log('sae L29 loaded')
    from kv_bf_gemma3 import Engine as GEngine
    gm = GEngine()
    try:
        assert gm.tok.bos_token_id == 2 and len(gm.decoder.layers) == 34
        rows, ents, l1_names, _ = p6c.build_rows(smoke=False)
        rows = [r for r in rows if r['ptype'] == 'TRUE_L1']
        if smoke:
            keep, per_c = set(), {}
            for r in rows:
                c = r['l1']
                if r['entity'] not in per_c.setdefault(c, set()) \
                        and len(per_c[c]) < 2:
                    per_c[c].add(r['entity'])
                    keep.add(r['entity'])
            rows = [r for r in rows if r['entity'] in keep]
        n_rows = len(rows)
        global YES_ID, NO_ID
        YES_ID = gm.tok.encode('是', add_special_tokens=False)
        NO_ID = gm.tok.encode('否', add_special_tokens=False)
        assert len(YES_ID) == 1 and len(NO_ID) == 1
        res['n_rows'] = n_rows
        enc = [[2] + gm.tok.encode(r['prompt'], add_special_tokens=False)
               for r in rows]
        chunks = [enc[i:i + CHUNK] for i in range(0, n_rows, CHUNK)]
        # pass A: full forward per chunk -> NAT stats + xb29 storage
        ce_nat, am_nat, bin_nat = [], [], []
        vb_all, ids_all = [], []
        xb29_store = []
        for ci, ch in enumerate(chunks):
            ids, vb, mask, ang = prep_chunk(gm, ch)
            xb29, lg = forward_full(gm, ids, vb, mask, ang)
            valid_ce = vb[:, :-1] & vb[:, 1:]
            ce_row, am, bc = ce_stats(lg, ids, vb, valid_ce)
            ce_nat.append(ce_row)
            am_nat.append(am)
            bin_nat.append(bc)
            vb_all.append(vb.cpu())
            ids_all.append(ids.cpu())
            xb29_store.append(xb29.cpu())
            log(f'pass A chunk {ci + 1}/{len(chunks)}')
        ce_nat = np.concatenate(ce_nat)
        am_nat = np.concatenate(am_nat)
        bin_nat = np.concatenate(bin_nat)
        res['ce_nat_mean'] = float(ce_nat.mean())
        res['nat_binary_hit_yes'] = float(bin_nat.mean())
        nl_id = gm.tok.encode(chr(10), add_special_tokens=False)[0]
        res['nat_fmt_argmax_is_nl'] = float(np.mean(am_nat == nl_id))
        log(f'NAT: ce={res["ce_nat_mean"]:.4f} '
            f'bin_yes={res["nat_binary_hit_yes"]:.3f}')
        # pass B: pipeline check (blocks 30..33 from xb29 == full logits)
        max_diff = 0.0
        for ci, ch in enumerate(chunks):
            ids, vb, mask, ang = prep_chunk(gm, ch)
            ids, vb = ids.cuda(), vb.cuda()
            xb29 = xb29_store[ci].cuda()
            valid_ce = (vb[:, :-1] & vb[:, 1:])
            with gm.t.no_grad():
                xb = xb29
                for b in range(ABL_LAYER + 1, len(gm.decoder.layers)):
                    xb, _, _ = g_fwd_layer(gm, b, xb, ang, mask)
                lg = gm.logits(xb)
            # full-forward reference: rerun from embed (independent path)
            ang2 = ang
            xb_r, lg_r = forward_full(gm, ids, vb, mask, ang2)
            d = (lg.float() - lg_r.float()).abs().max().item()
            max_diff = max(max_diff, d)
            ce_row, _, _ = ce_stats(lg, ids, vb, valid_ce)
            assert np.allclose(ce_row, ce_nat[ci * CHUNK:(ci + 1) * CHUNK],
                               atol=1e-4)
        res['pipeline_max_diff'] = max_diff
        assert max_diff < 1e-2, max_diff
        log(f'pipeline check max|dlogit|={max_diff:.2e}')
        # feature pool from NAT statistics only
        sae_d = sae
        mass = np.zeros(16384, dtype=np.float64)
        active_cnt = np.zeros(16384, dtype=np.int64)
        fmat_store = []
        recon_rels = []
        for ci, ch in enumerate(chunks):
            ids, vb, _, _ = prep_chunk(gm, ch)
            xb29 = xb29_store[ci].cuda()
            x = xb29[vb].float()
            f, xh = sae_encode(sae_d, x.cpu().numpy())
            rel = np.linalg.norm(x.cpu().numpy() - xh, axis=1) / \
                np.maximum(np.linalg.norm(x.cpu().numpy(), axis=1), 1e-9)
            recon_rels.append(rel)
            fv = np.abs(f)
            mass += fv.sum(0)
            active_cnt += (fv > 0).sum(0)
            # keep gpu-side dense fmat for ablation loop
            with gm.t.no_grad():
                xt = xb29.reshape(-1, 2560).float()
                pre = (xt - sae_d['b_dec']) @ sae_d['w_enc']
                fmat = pre * (pre > sae_d['threshold']).float()
            fmat_store.append(
                fmat.reshape(xb29.shape[0], xb29.shape[1], -1).cpu())
            log(f'encode chunk {ci + 1}/{len(chunks)}')
        res['recon_med'] = float(np.median(np.concatenate(recon_rels)))
        if res['recon_med'] > 0.9:
            res['branch'] = ['sae_mismatch_L29']
            raise SystemExit('L29 recon fails gate; L17 fallback not '
                             'wired in v1 — record branch and stop')
        pool = select_pool(mass, np.random.default_rng(SEED))
        res['pool_sizes'] = dict(top=len(pool['top']),
                                 rand=len(pool['rand']))
        log(f'pool: top{len(pool["top"])}+rand{len(pool["rand"])}')
        # ablation loop
        arms = [('top', u) for u in pool['top']] + \
               [('rand', u) for u in pool['rand']]
        res['xb29_dtype'] = str(xb29_store[0].dtype)
        log(f'xb29 dtype {res["xb29_dtype"]}')
        out = {}
        for ci, ch in enumerate(chunks):
            ids, vb, _, _ = prep_chunk(gm, ch)
            ids, vb = ids.cuda(), vb.cuda()
            valid_ce = vb[:, :-1] & vb[:, 1:]
            xb29 = xb29_store[ci].cuda()
            fmat = fmat_store[ci].cuda()
            base_ce = ce_nat[ci * CHUNK:(ci + 1) * CHUNK]
            base_am = am_nat[ci * CHUNK:(ci + 1) * CHUNK]
            base_bin = bin_nat[ci * CHUNK:(ci + 1) * CHUNK]
            for tag, k in arms:
                ce_ab, am_ab, bc_ab = abl_stats(
                    gm, xb29, vb, fmat, k,
                    sae_d['w_dec'][k, :].float(), ids, valid_ce, ang,
                    mask)
                d = out.setdefault(int(k), dict(tag=tag, dce2=0.0,
                                                flip2=0.0, fflip2=0.0,
                                                mass=0.0))
                d['dce2'] += float((ce_ab - base_ce).sum())
                d['flip2'] += int((bc_ab != base_bin).sum())
                d['fflip2'] += int((am_ab != base_am).sum())
                d['mass'] += float(mass[k])
            log(f'ablation chunk {ci + 1}/{len(chunks)} '
                f'({len(arms)} features)')
        n = n_rows
        recs = []
        for k, d in out.items():
            recs.append(dict(k=k, tag=d['tag'],
                             dce=d['dce2'] / n,
                             flip=d['flip2'] / n,
                             fflip=d['fflip2'] / n,
                             mass=d['mass']))
        recs.sort(key=lambda r: -r['mass'])
        res['features'] = recs
        # verdict
        ce_recs = sorted(recs, key=lambda r: -abs(r['dce']))
        ce_set = ce_recs[:SET_K]
        flip_ok = [r for r in recs if r['flip'] >= FLIP_MIN]
        flip_recs = sorted(flip_ok, key=lambda r: -r['flip'])
        flip_set = flip_recs[:SET_K]
        rand = [r for r in recs if r['tag'] == 'rand']
        nf_ce = max(abs(r['dce']) for r in rand)
        nf_flip = max(r['flip'] for r in rand)
        branch, g = [], {}
        if len(flip_ok) < 4:
            branch.append('no_content_features')
        if ce_set[0]['dce'] < RATIO * nf_ce or \
                flip_set[0]['flip'] < RATIO * nf_flip:
            branch.append('noise_dominated')
        mf_ce = float(np.mean([r['flip'] for r in ce_set]))
        mf_flip = float(np.mean([r['flip'] for r in flip_set]))
        md_flip = float(np.mean([abs(r['dce']) for r in flip_set]))
        md_ce = float(np.mean([abs(r['dce']) for r in ce_set]))
        g['flip_ratio_ce_set'] = round(mf_flip / max(mf_ce, 1e-9), 3)
        g['ce_ratio_flip_set'] = round(md_ce / max(md_flip, 1e-9), 3)
        sep_a = mf_ce <= 0.5 * mf_flip
        sep_b = md_flip <= 0.5 * md_ce
        if not branch:
            if sep_a and sep_b:
                verdict = 'Q3_PASS'
            elif sep_a or sep_b:
                verdict = 'PARTIAL_SEPARATION'
                branch.append('partial_separation')
            else:
                verdict = 'COUPLED'
                branch.append('coupled')
        else:
            verdict = 'FAILED'
        res['g_q3'] = g
        res['branch'] = branch
        res['verdict'] = verdict
        res['sets'] = dict(
            ce_set=[r['k'] for r in ce_set],
            flip_set=[r['k'] for r in flip_set])
        log(f'verdict={verdict} branch={branch} g_q3={g}')
    finally:
        gm.close()
        import gc
        gc.collect()
        import torch
        torch.cuda.empty_cache()
    res['fails'] = [b for b in res.get('branch', [])]
    if res['verdict'] in ('Q3_PASS',):
        res['fails'] = []
    res['wall_min'] = round((time.time() - T0) / 60, 1)
    with open(OUT / 'report.json', 'w', encoding='utf-8') as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)
    log(f'done wall={res["wall_min"]}min verdict={res["verdict"]}')


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        run_selftest()
    elif mode == 'smoke':
        main(smoke=True)
    elif mode == 'main':
        main(smoke=False)
    else:
        raise SystemExit(f'unknown mode {mode}')
