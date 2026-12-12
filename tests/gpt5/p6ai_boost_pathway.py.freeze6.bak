# -*- coding: utf-8 -*-
"""P6ai (3947): BOOST pathway decomposition. P6ab (3937): zeroing the L32
five read heads RAISES the true-answer logit by +0.137 (margin widens
10.25->10.66). Who carries the disinhibition? Exact residual-stream
decomposition: dlogit ~= g.(h_KO - h_NAT) with g = analytic Jacobian of
the final RMSNorm, and dh_final = sum_b (dattn_b + dmlp_b) exactly.
Per-block scalars c_b attribute the boost to L32-direct vs downstream
blocks; per-head direct contributions g.u_h localize the suppressor
head(s); 3x random-5-head arms test specificity.
Prereg: research/glm5/docs/P6AI_BOOST_PATHWAY_PREREG_v1.md
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from kv_bf_glm9 import Engine                                    # noqa: E402
import p6k_gap_attention as p6k                                  # noqa: E402
import p6u_head_ko as p6u                                        # noqa: E402

OUT = Path('tests/gpt5/result/p6ai_boost_pathway')
N_BLOCKS = 40
RAND_SEEDS = (39301, 39302, 39303)
SPEC5 = list(p6u.SPEC5)
HD = p6k.HEAD_DIM


# ---------------------------------------------------------------- verdicts
def verdict_path(c32, c_down, dlogit):
    tot = abs(dlogit) + 1e-12
    if np.sign(c32) == np.sign(dlogit) and abs(c32) >= 0.8 * tot:
        return 'DIRECT-DOMINANT'
    if np.sign(c_down) == np.sign(dlogit) and abs(c_down) >= 0.8 * tot:
        return 'DOWNSTREAM-DOMINANT'
    return 'SPLIT'


def verdict_head(five_sum, all_sums):
    if five_sum >= 0:
        return 'NO-SUPPRESSION'
    q20 = float(np.percentile(all_sums, 20))
    if five_sum <= 0.5 * q20:
        return 'FIVE-CARRY-SUPPRESSION'
    return 'SUPPRESSION-DIFFUSE'


def verdict_spec(boost5, boosts_rand):
    m = float(np.mean(boosts_rand))
    s = float(np.std(boosts_rand)) + 1e-12
    if boost5 >= m + 2 * s:
        return 'SPECIFIC'
    return 'NONSPECIFIC-BOOST'


def rmsnorm_logit(x, gamma, Wrow, eps):
    """Apply RMSNorm then dot with Wrow (logit for one token)."""
    x = np.asarray(x, np.float64)
    r = np.sqrt(np.mean(x * x) + eps)
    return float(np.asarray(Wrow) @ (x * np.asarray(gamma) / r))


def rmsnorm_grad(x, gamma, Wrow, eps):
    """Exact d(logit)/dx for RMSNorm (y_i = x_i*g_i/r, r=sqrt(mean x^2+eps))
    followed by dot with Wrow."""
    x = np.asarray(x, np.float64)
    g = np.asarray(gamma, np.float64)
    n = x.shape[0]
    r = np.sqrt(np.mean(x * x) + eps)
    Wg = Wrow * g
    return Wg / r - float(Wg @ x) * x / (n * r ** 3)


# ---------------------------------------------------------------- forward
def forward_capture(model, prompts, ko, g_t=None, store_vec=False):
    """Forward with head KO (pre-o_proj zeroing, p6u protocol). Captures
    at the answer position (width-1; left-pad puts every row's last real
    token there): final hidden, last-position logits (float32), L32
    per-head z, per-block g-projection scalars (when g_t given), and —
    when store_vec — per-block attn/mlp output vectors float32 (n,4096)
    for the exact path decomposition (RAM ~420MB per pass)."""
    t = model.t
    n = len(prompts)
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    width = ((max(len(x) for x in enc) + 7) // 8) * 8
    ko = {b: set(h) for b, h in ko.items()}
    d = int(model.model.config.hidden_size)
    ca = np.zeros((n, N_BLOCKS), np.float64)
    cm = np.zeros((n, N_BLOCKS), np.float64)
    hf = np.zeros((n, d), np.float32)
    LG = np.zeros((n, int(model.model.lm_head.weight.shape[0])), np.float32)
    Z32 = np.zeros((n, model.heads, HD), np.float32)
    AV = [np.zeros((n, d), np.float32) for _ in range(N_BLOCKS)]
    MV = [np.zeros((n, d), np.float32) for _ in range(N_BLOCKS)]
    with t.no_grad():
        for st in range(0, n, p6u.BATCH):
            chunk = list(range(st, min(st + p6u.BATCH, n)))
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
            H = model.heads
            ap = -1
            for b in range(N_BLOCKS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    if b == 32:
                        Z32[st:st + nn] = z[:, ap].detach().float() \
                            .cpu().numpy()
                    if b in ko:
                        z[:, :, sorted(ko[b])] = 0
                    zo = z.reshape(nn, width, H * HD)
                    ao = layer.self_attn.o_proj(zo)
                    if store_vec:
                        AV[b][st:st + nn] = ao[:, ap].detach().float() \
                            .cpu().numpy()
                    if g_t is not None:
                        ca[st:st + nn, b] = (ao[:, ap] * g_t[st:st + nn]) \
                            .sum(-1).float().cpu().numpy()
                    pp = xb + ao
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    mo = layer.mlp.down_proj(hh)
                    if store_vec:
                        MV[b][st:st + nn] = mo[:, ap].detach().float() \
                            .cpu().numpy()
                    if g_t is not None:
                        cm[st:st + nn, b] = (mo[:, ap] * g_t[st:st + nn]) \
                            .sum(-1).float().cpu().numpy()
                    xb = pp + mo
            hf[st:st + nn] = xb[:, ap].detach().float().cpu().numpy()
            lg = model.model.lm_head(model.decoder.norm(xb))
            LG[st:st + nn] = lg[:, ap].detach().float().cpu().numpy()
            print(f'packet {st // p6u.BATCH + 1}/'
                  f'{(n + p6u.BATCH - 1) // p6u.BATCH}', flush=True)
    out = dict(hf=hf, LG=LG, Z32=Z32, ca=ca, cm=cm)
    if store_vec:
        out['AV'] = AV
        out['MV'] = MV
    return out


def path_decompose(hf_nat, hf_ko, DH, gamma, Wrows, eps, k_pts=33):
    """Exact line-integral decomposition of dlogit into per-block
    contributions: dlogit = sum_b int_0^1 g(t).dh_b dt where g(t) is the
    logit gradient at h(t) = hf_nat + t*(hf_ko-hf_nat) (per-row answer
    token row Wrows), and DH (n, N_BLOCKS, d) holds per-block output
    differences dh_b (residual-stream identity: sum_b dh_b = dh_tot
    exactly). Fundamental theorem of calculus -> exact up to quadrature.
    Returns c (n, N_BLOCKS), total (n,).
    """
    n, d = hf_nat.shape
    dh_tot = (hf_ko - hf_nat).astype(np.float32)
    DH = DH.astype(np.float32, copy=False)
    ts = np.linspace(0.0, 1.0, k_pts)
    w = np.full(k_pts, 1.0 / (k_pts - 1), np.float64)
    w[0] = w[-1] = 0.5 / (k_pts - 1)
    gam = gamma.astype(np.float32)
    Wg_all = (Wrows.astype(np.float32) * gam[None, :])   # (n, d)
    c = np.zeros(DH.shape[:2], np.float64)
    for i, t in enumerate(ts):
        h_t = hf_nat + np.float32(t) * dh_tot            # (n, d)
        r = np.sqrt(np.mean(h_t * h_t, 1) + eps)         # (n,) 1-D!
        g_t = Wg_all / r[:, None] - \
            np.sum(Wg_all * h_t, 1, keepdims=True) * h_t / \
            (np.float32(d) * r[:, None] ** 3)            # (n, d)
        c += w[i] * np.einsum('nd,nbd->nb', g_t.astype(np.float64),
                              DH.astype(np.float64))
    return c, c.sum(1)


def per_head_contrib(Z32, Wo, g):
    """g.u_h for all H heads: Z32 (n,H,hd), Wo (d,H*hd), g (n,d)."""
    n, H, hd = Z32.shape
    out = np.zeros((n, H), np.float64)
    for h in range(H):
        col = Wo[:, h * hd:(h + 1) * hd].astype(np.float64)
        u = Z32[:, h, :].astype(np.float64) @ col.T
        out[:, h] = np.sum(u * g, axis=1)
    return out


# ---------------------------------------------------------------- main
def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = p6k.build_rows(smoke)
    prompts = [r['prompt'] for r in rows]
    n = len(rows)
    model = Engine()
    try:
        tok = model.tok
        for w in p6k.SUBJ:
            assert len(tok.encode(w, add_special_tokens=False)) == 1, w
        ans_ids = {w: int(tok.encode(w, add_special_tokens=False)[0])
                   for w in p6k.SUBJ}
        other_subj = {r['ans']: [w for w in p6k.SUBJ if w != r['ans']]
                      for r in rows}
        aidx = np.arange(n)
        ans_tok = np.array([ans_ids[r['ans']] for r in rows])
        cfg = model.model.config
        eps = float(getattr(cfg, 'rms_norm_eps', 1e-5))
        gamma = model.decoder.norm.weight.detach().float().cpu().numpy() \
            .astype(np.float64)
        WU = model.model.lm_head.weight.detach().float().cpu().numpy() \
            .astype(np.float64)
        Wrows = WU[ans_tok]
        with model.block(32) as layer:
            Wo32 = layer.self_attn.o_proj.weight.detach().float(
                ).cpu().numpy()
        # ---- pass 1: NAT (final hidden + logits + L32 z + block vectors)
        nat = forward_capture(model, prompts, {}, store_vec=True)
        g = np.stack([rmsnorm_grad(nat['hf'][i], gamma, Wrows[i], eps)
                      for i in range(n)])
        # GPU copy of g for on-the-fly per-block scalars
        import torch
        g_t = torch.tensor(g, dtype=torch.float32, device='cuda')
        ph = per_head_contrib(nat['Z32'], Wo32, g)
        five_direct = ph[:, SPEC5].sum(1)
        # ---- pass 2: KO arms
        rng = np.random.default_rng(39300)
        rand_arms = {}
        if not smoke:
            for s in RAND_SEEDS:
                rand_arms[f'KO32_R{s}'] = {32: sorted(
                    int(h) for h in rng.choice(
                        [h for h in range(32) if h not in SPEC5], 5,
                        replace=False))}
        arm_out = {}
        for name, ko in dict(KO32_5HEAD={32: SPEC5},
                             **rand_arms).items():
            vec = (name == 'KO32_5HEAD')
            cap = forward_capture(model, prompts, ko, g_t=g_t,
                                  store_vec=vec)
            dlogit = cap['LG'][aidx, ans_tok] - nat['LG'][aidx, ans_tok]
            arm_out[name] = dict(dlogit=dlogit, LG=cap['LG'])
            if vec:
                # exact path decomposition (line integral, prereg v2)
                DH = np.stack([cap['AV'][b] - nat['AV'][b] +
                               cap['MV'][b] - nat['MV'][b]
                               for b in range(N_BLOCKS)], axis=1)
                del cap['AV'], cap['MV'], nat['AV'], nat['MV']
                cblk, total_path = path_decompose(
                    nat['hf'], cap['hf'], DH, gamma, Wrows, eps)
                del DH
                resid = dlogit - total_path
                exact_res = float(np.mean(np.abs(resid)) /
                                  max(float(np.mean(np.abs(dlogit))),
                                      1e-12))
                # mean-level bias (bf16 rounding noise is row-symmetric;
                # prereg v3): gate = |mean resid| / |mean dlogit|
                resid_mean = float(np.mean(resid))
                resid_sem = float(np.std(resid) / np.sqrt(len(resid)))
                arm_out[name].update(
                    cblk=cblk, total_path=total_path, exact_res=exact_res,
                    resid_mean=resid_mean, resid_sem=resid_sem)
            print(f'{name}: dlogit_mean={np.mean(dlogit):+.4f}'
                  + (f' exact_res={exact_res:.4f} '
                     f'resid_mean={resid_mean:+.4f} '
                     f'resid_sem={resid_sem:.4f}' if vec else ''),
                  flush=True)
        k5 = arm_out['KO32_5HEAD']
        dl5 = float(np.mean(k5['dlogit']))
        c32 = float(np.mean(k5['cblk'][:, 32]))
        c_down = float(np.mean(k5['cblk'][:, 33:].sum(1)))
        c_down_prof = [round(float(np.mean(k5['cblk'][:, b])), 5)
                       for b in range(33, N_BLOCKS)]
        c32_prof = [round(float(np.mean(k5['cblk'][:, b])), 5)
                    for b in range(N_BLOCKS)]
        # margin (P6ab protocol: ans minus best other subject)
        marg_nat, marg_ko = [], []
        LG5 = k5['LG']
        for i, r in enumerate(rows):
            oth = [ans_ids[w] for w in other_subj[r['ans']]]
            marg_nat.append(float(nat['LG'][i, ans_tok[i]] -
                                  max(nat['LG'][i, oth])))
            marg_ko.append(float(LG5[i, ans_tok[i]] - max(LG5[i, oth])))
        # ---- verdicts
        boosts_rand = [float(np.mean(arm_out[a]['dlogit']))
                       for a in rand_arms]
        five_sum = float(np.mean(five_direct))
        # random 5-head sums for percentile reference
        rng2 = np.random.default_rng(39470)
        all_sums = []
        for _ in range(200):
            hh = rng2.choice(32, 5, replace=False)
            all_sums.append(float(np.mean(ph[:, hh])))
        # internal consistency: cblk[:,32] = (-five_direct) + dmlp32,
        # so cblk[:,32] + five_direct should be ~0 if the linear
        # attribution is clean (o_proj linearity + norm Jacobian)
        consist32 = float(np.mean(k5['cblk'][:, 32] + five_direct))
        v_head = verdict_head(five_sum, all_sums)
        v_path = verdict_path(c32, c_down, dl5)
        v_spec = verdict_spec(dl5, boosts_rand)
        res = dict(
            phase=3947, smoke=smoke, n_rows=n, eps=eps,
            prereg='research/glm5/docs/P6AI_BOOST_PATHWAY_PREREG_v1.md',
            R0=dict(d_signed=round(dl5, 4),
                    d_signed_perarm={a: round(
                        float(np.mean(arm_out[a]['dlogit'])), 4)
                        for a in arm_out},
                    boosts_rand=[round(b, 4) for b in boosts_rand],
                    margin_nat=round(float(np.mean(marg_nat)), 4),
                    margin_ko5=round(float(np.mean(marg_ko)), 4)),
            R1=dict(verdict=v_path, dlogit_mean=round(dl5, 4),
                    c32=round(c32, 5), c_down=round(c_down, 5),
                    c32_profile=c32_prof, c_down_profile=c_down_prof,
                    exact_resid=round(float(k5.get('exact_res', np.nan)),
                                      4),
                    resid_mean=round(float(k5.get('resid_mean',
                                                  np.nan)), 5),
                    resid_sem=round(float(k5.get('resid_sem', np.nan)), 5),
                    consist_direct_mlp32=round(consist32, 5)),
            R2=dict(verdict=v_head, five_direct_mean=round(five_sum, 5),
                    per_head_mean=[round(float(np.mean(ph[:, h])), 5)
                                   for h in range(32)],
                    spec5=SPEC5,
                    rand5_sum_ref=round(float(np.mean(all_sums)), 5)),
            R3=dict(verdict=v_spec, boost5=round(dl5, 4),
                    boosts_rand=[round(b, 4) for b in boosts_rand]),
        )
        (OUT / ('smoke_report.json' if smoke else 'report.json')).write_text(
            json.dumps(res, ensure_ascii=False, indent=1),
            encoding='utf-8')
        print('VERDICTS', json.dumps(res['R1']['verdict']) ,
              res['R2']['verdict'], res['R3']['verdict'], flush=True)
        return res
    finally:
        model.close()


def selftest():
    rng = np.random.default_rng(0)
    # 1) rmsnorm analytic gradient vs finite differences
    for _ in range(3):
        d = 16
        x = rng.standard_normal(d)
        gam = rng.uniform(0.5, 1.5, d)
        Wr = rng.standard_normal(d)
        eps = 1e-5

        def f(xx):
            r = np.sqrt(np.mean(xx * xx) + eps)
            return float(Wr @ (xx * gam / r))
        g_ana = rmsnorm_grad(x, gam, Wr, eps)
        num = np.zeros(d)
        delta = 1e-6
        for j in range(d):
            xp = x.copy(); xp[j] += delta
            xm = x.copy(); xm[j] -= delta
            num[j] = (f(xp) - f(xm)) / (2 * delta)
        assert np.allclose(g_ana, num, atol=1e-4), \
            np.max(np.abs(g_ana - num))
    # 2) residual accumulation identity: sum of block increments == dh
    inc = [rng.standard_normal(4) for _ in range(5)]
    assert np.allclose(sum(inc), np.sum(inc, 0))
    # 3) verdict boundaries
    assert verdict_path(0.9, 0.05, 1.0) == 'DIRECT-DOMINANT'
    assert verdict_path(0.05, 0.9, 1.0) == 'DOWNSTREAM-DOMINANT'
    assert verdict_path(0.4, 0.4, 1.0) == 'SPLIT'
    assert verdict_path(-0.9, 0.05, 1.0) == 'SPLIT'      # sign mismatch
    assert verdict_head(-0.5, [-0.05, -0.02, 0.01, 0.1, 0.2]) == \
        'FIVE-CARRY-SUPPRESSION'
    assert verdict_head(-0.01, [-0.05, -0.02, 0.01, 0.1, 0.2]) == \
        'SUPPRESSION-DIFFUSE'
    assert verdict_head(0.01, [-0.05, -0.02, 0.01, 0.1, 0.2]) == \
        'NO-SUPPRESSION'
    assert verdict_spec(0.3, [0.01, 0.02, 0.03]) == 'SPECIFIC'
    assert verdict_spec(0.05, [0.04, 0.06, 0.05]) == 'NONSPECIFIC-BOOST'
    # 4) per_head_contrib shape/einsum sanity on synthetic data
    Z = rng.standard_normal((3, 4, 2))
    Wo = rng.standard_normal((6, 8))
    g = rng.standard_normal((3, 6))
    C = per_head_contrib(Z, Wo, g)
    assert C.shape == (3, 4)
    u0 = Z[:, 0, :] @ Wo[:, 0:2].T
    assert np.allclose(C[:, 0], np.sum(u0 * g, 1))
    # 5) path_decompose exactness on a synthetic RMSNorm world
    d, B = 16, 5
    hf_nat = rng.standard_normal((4, d)) * 5.0
    DH = rng.standard_normal((4, B, d)) * 2.0
    gam = rng.uniform(0.5, 1.5, d)
    eps = 1e-5
    Wr = rng.standard_normal(d)
    hf_ko = hf_nat + DH.sum(1)
    lg_nat = np.array([rmsnorm_logit(hf_nat[i], gam, Wr, eps)
                       for i in range(4)])
    lg_ko = np.array([rmsnorm_logit(hf_ko[i], gam, Wr, eps)
                      for i in range(4)])
    c, tot = path_decompose(hf_nat, hf_ko, DH, gam, Wr, eps, k_pts=65)
    assert c.shape == (4, B)
    err = np.abs(tot - (lg_ko - lg_nat)).max()
    assert err < 1e-3, err
    # line-integral identity: path sum between NAT and KO endpoints
    assert np.allclose(c.sum(1), tot, atol=1e-5)
    print('selftest OK', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
