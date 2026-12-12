# -*- coding: utf-8 -*-
"""P6af (3941): identity of the ISO0 L4 common-mode mega-delta (P6ad).
V1 W_down column alignment of the mega-mode against the L4 recovery set
(top-256 positive contributors, P6ae machinery) with plain-random and
HH-matched-random controls; V2 causal KO of the recovery set on the ISO0
mega-delta (norm ratio / cm / direction); V3 HH high-activation set vs
recovery set Jaccard; V4 L32 five-head read direction vs mega-mode.
Prereg research/glm5/docs/P6AF_MEGAMODE_IDENTITY_PREREG_v1.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from kv_bf_glm9 import Engine                                    # noqa: E402
import p6x_mlp_carrier as p6x                                    # noqa: E402
import p6ad_commonmode as p6ad                                   # noqa: E402
import p6ae_recovery_neurons as p6ae                             # noqa: E402
import p6z_read_decode as p6z                                    # noqa: E402
import p6c_isa_expanded as p6cA                                  # noqa: E402
import p6h_seed_replication as p6hB                              # noqa: E402

OUT = Path('tests/gpt5/result/p6af_megamode_identity')
L4 = 4
Z_BLOCK = 32
ISO_BLOCKS = (2, 4, 6, 8)
K = 256
N_RAND_SETS = 200
N_RAND_PAIRS = 20
RAND_SEEDS = (39411, 39412, 39413)
COS_Z = 2.0
COLLAPSE_POS = 0.5
COLLAPSE_RAND = 0.8
J_HI, J_LO = 3.0, 1.5
HD = 128
VOCABS = (('A', p6cA), ('B', p6hB))


def cos_mean(m, W, idx):
    mm = m / max(np.linalg.norm(m), 1e-12)
    cols = W[:, idx].astype(np.float64)
    cs = np.abs(cols.T @ mm) / (np.linalg.norm(cols, axis=0) + 1e-12)
    return float(cs.mean())


def hh_bins(hh_mean, n_bins=10):
    H = len(hh_mean)
    order = np.argsort(hh_mean)
    ranks = np.empty(H, dtype=np.int64)
    ranks[order] = np.arange(H)
    return np.minimum(ranks * n_bins // max(H, 1), n_bins - 1)


def hh_matched_set(hh_mean, bins, pos_idx, seed):
    rng = np.random.default_rng(seed)
    sel = []
    for j in pos_idx:
        cand = np.where(bins == bins[j])[0]
        cand = cand[cand != j]
        pool = cand if len(cand) else np.array([j])
        sel.append(int(rng.choice(pool)))
    return sorted(set(sel))


def rand_sets(H, k, n, seed):
    rng = np.random.default_rng(seed)
    return [sorted(rng.choice(H, k, replace=False).tolist())
            for _ in range(n)]


def zscore(obs, pool):
    pool = np.asarray(pool, dtype=np.float64)
    return float((obs - pool.mean()) / (pool.std() + 1e-12))


def verdict_v1(z_m, z_p):
    if z_m >= COS_Z and z_p >= COS_Z:
        return 'READS-THROUGH-RECOVERY+HH-CONFOUND', round(z_m, 2)
    if z_m >= COS_Z:
        return 'READS-THROUGH-RECOVERY', round(z_m, 2)
    if z_p >= COS_Z:
        return 'HH-CONFOUND', round(z_p, 2)
    return 'NO-ALIGNMENT', round(max(z_m, z_p), 2)


def energy_share(hh_mean, m, W, k_list=(1, 5, 16, 64)):
    """First-order neuron decomposition of the mega-mode:
    C_j = mean_i HH_ij * (m . W_down[:,j]); share = C_j^2 / sum C^2.
    MD_i = sum_j HH_ij W_down[:,j] exactly, so this is the common-mode's
    neuron carrier profile (cross-row mean, diagnostic not exact additive)."""
    g = hh_mean * (m.astype(np.float64) @ W.astype(np.float64))
    e = g ** 2
    order = np.argsort(e)[::-1]
    tot = max(e.sum(), 1e-12)
    out = {f'top{k}': round(float(e[order[:k]].sum() / tot), 4)
           for k in k_list}
    out['top_idx'] = [int(x) for x in order[:16]]
    return out, order


def verdict_v2(pos, rands):
    rmin = min(rands)
    if pos <= COLLAPSE_POS and rmin >= COLLAPSE_RAND:
        return 'CARRIER-CONCENTRATED'
    if pos < rmin - 0.1:
        return 'PARTIAL-CARRIER'
    return 'NOT-CARRIER'


def verdict_v3(J, J0):
    r = J / max(J0, 1e-9)
    if r >= J_HI:
        return 'SAME-SET', round(r, 2)
    if r <= J_LO:
        return 'DISTINCT-SETS', round(r, 2)
    return 'PARTIAL-OVERLAP', round(r, 2)


def forward_z_heads(model, prompts, block):
    """Per-head z at the answer position with CORRECT layout.

    Empirical probe (3941): model.attention returns z as (nn, width, H, hd)
    — position in dim1, heads in dim2. p6z.forward_z (3935) indexes
    z[arange, :, ap, :] which reads head=ap at all width positions (layout
    mismatch; P6z re-audit queued). Here: z[arange, ap, :, :] -> (nn, H, hd).
    """
    t = model.t
    n = len(prompts)
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    widths = [len(x) for x in enc]
    width = ((max(widths) + 7) // 8) * 8
    Z, Wo = [], None
    with t.no_grad():
        for st in range(0, n, p6z.BATCH):
            chunk = list(range(st, min(st + p6z.BATCH, n)))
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
            for b in range(block + 1):
                with model.block(b) as layer:
                    if b == block and Wo is None:
                        Wo = layer.self_attn.o_proj.weight.detach(
                            ).float().cpu().numpy()
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    if b == block:
                        # left-pad: the last real token is always at
                        # absolute slot width-1. (v3 fix: width-len-1
                        # lands in the pad zone -> all-zero z; the same
                        # formula bug affects landed p6z.forward_z.)
                        ap = width - 1
                        zb = z[t.arange(nn, device=z.device), ap, :, :]
                        Z.append(zb.detach().float().cpu().numpy())
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    xb = pp + layer.mlp.down_proj(hh)
            print(f'zpacket {st // p6z.BATCH + 1}/'
                  f'{(n + p6z.BATCH - 1) // p6z.BATCH}', flush=True)
    return np.concatenate(Z, 0), Wo


def head_read_dirs(model, prompts, m):
    """Per-head L32 read directions (mean over rows, o_proj-projected)."""
    zz, W = forward_z_heads(model, prompts, Z_BLOCK)
    assert zz.shape[1] == 32 and W.shape == (4096, 32 * HD), \
        (zz.shape, W.shape)
    H = zz.shape[1]
    dirs = np.zeros((H, W.shape[0]), dtype=np.float64)
    for h in range(H):
        col = W[:, h * HD:(h + 1) * HD].astype(np.float64)
        r = zz[:, h, :].astype(np.float64) @ col.T
        dirs[h] = r.mean(0)
    mm = m / max(np.linalg.norm(m), 1e-12)
    dn = dirs / (np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12)
    cos_h = np.abs(dn @ mm)
    return cos_h, dict(heads={int(h): round(float(cos_h[h]), 4)
                              for h in range(H)})


def main(smoke=False):
    k = 64 if smoke else K
    n_sets = 50 if smoke else N_RAND_SETS
    OUT.mkdir(parents=True, exist_ok=True)
    model = Engine()
    res = {}
    try:
        cells = VOCABS if not smoke else VOCABS[:1]
        for tag, mod in cells:
            mat = p6x.true_material(mod, model, smoke)
            # ---- ISO0 captures: mega-mode + HH
            esp0 = [list(range(len(model.tok.encode(p, add_special_tokens=False))))
                    for p in mat['iso']]
            caps_iso, _ = p6x.forward_cap(model, mat['iso'], esp0,
                                          mat['ilabels'], list(ISO_BLOCKS),
                                          need_full=True)
            p6x.gate_check(caps_iso, [(L4, 'AM')],
                           [(L4, 'MD'), (L4, 'HH')])
            D_iso = caps_iso[(L4, 'MD')].astype(np.float64)
            m = D_iso.mean(0)
            dec = p6ad.decompose(D_iso.astype(np.float32))
            HH_iso = caps_iso[(L4, 'HH')].astype(np.float64)
            hh_mean = HH_iso.mean(0)
            # ---- recovery contributions (P6ae single-forward machinery)
            contrib_g, contrib_c, cls_idx = p6ae.class_contrib(
                model, mat, p6x.ATTR_BLOCKS)
            rec = np.argsort(contrib_g[L4])[-k:].tolist()
            neg = np.argsort(contrib_g[L4])[:k].tolist()
            with model.block(L4) as layer:
                W = layer.mlp.down_proj.weight.detach().float().cpu().numpy()
            H = W.shape[1]
            # ---- V1 alignment
            bins = hh_bins(hh_mean)
            matched = [hh_matched_set(hh_mean, bins, rec, s)
                       for s in RAND_SEEDS]
            rsets = rand_sets(H, k, n_sets, RAND_SEEDS[0] + 7)
            a_rec = cos_mean(m, W, rec)
            a_mat = float(np.mean([cos_mean(m, W, s) for s in matched]))
            a_pl = [cos_mean(m, W, s) for s in rsets]
            z_m = zscore(a_rec, a_pl)
            z_p = zscore(a_mat, a_pl)
            v1, z1 = verdict_v1(z_m, z_p)
            # ---- V2 KO collapse (ISO0, L4 span)
            km_nat = None
            arms = dict(
                pos={L4: rec}, neg={L4: neg},
                **{f'mat{s}': {L4: ms} for s, ms in
                   zip(RAND_SEEDS, matched)},
                **{f'rnd{s}': {L4: rs} for s, rs in
                   zip(RAND_SEEDS, rsets[:3])})
            nat_norm = float(np.mean(np.linalg.norm(D_iso, axis=1)))
            m_nat_n = m / max(np.linalg.norm(m), 1e-12)
            ko_out = {}
            for name, km in arms.items():
                caps_k, _ = p6x.forward_cap(
                    model, mat['iso'], esp0, mat['ilabels'], [L4],
                    ko_map=km, need_full=True)
                p6x.gate_check(caps_k, [], [(L4, 'MD')])
                Dk = caps_k[(L4, 'MD')].astype(np.float64)
                mk = Dk.mean(0)
                ratio = float(np.mean(np.linalg.norm(Dk, axis=1)) /
                              max(nat_norm, 1e-12))
                dcos = float(abs(mk @ m_nat_n) /
                             max(np.linalg.norm(mk), 1e-12))
                dkc = p6ad.decompose(Dk.astype(np.float32))
                ko_out[name] = dict(ratio=round(ratio, 4),
                                    dir_cos=round(dcos, 4),
                                    cm=round(dkc['cm'], 4))
                print(f'{tag} KO {name}: ratio={ratio:.3f} '
                      f'dcos={dcos:.3f} cm={dkc["cm"]:.3f}', flush=True)
            ratios_rand = [ko_out[f'rnd{s}']['ratio'] for s in RAND_SEEDS]
            ratios_mat = [ko_out[f'mat{s}']['ratio'] for s in RAND_SEEDS]
            v2 = verdict_v2(ko_out['pos']['ratio'], ratios_rand)
            conc, e_order = energy_share(hh_mean, m, W)
            conc['rec_in_top16'] = int(len(set(e_order[:16]) & set(rec)))
            conc['rec_in_top64'] = int(len(set(e_order[:64]) & set(rec)))
            # ---- V3 HH identity
            hh_top = set(np.argsort(hh_mean)[-k:].tolist())
            J = float(len(hh_top & set(rec)) /
                      max(len(hh_top | set(rec)), 1))
            rng0 = np.random.default_rng(RAND_SEEDS[1])
            js = []
            for _ in range(N_RAND_PAIRS):
                s1 = rng0.choice(H, k, replace=False)
                s2 = rng0.choice(H, k, replace=False)
                js.append(len(set(s1) & set(s2)) /
                          len(set(s1) | set(s2)))
            J0 = float(np.mean(js))
            v3, jr = verdict_v3(J, J0)
            # ---- V4 five-head read alignment
            cos_h, head_prof = head_read_dirs(model, mat['prompts'], m)
            five = float(np.mean([cos_h[h] for h in p6z.HEADS32]))
            r5 = [float(np.mean(cos_h[np.random.default_rng(s).choice(
                32, 5, replace=False)])) for s in range(n_sets)]
            z4 = zscore(five, r5)
            v4 = 'READ-ALIGNED' if z4 >= COS_Z else 'READ-ORTHOGONAL'
            body = dict(
                phase=3941, smoke=smoke, prereg=
                'research/glm5/docs/P6AF_MEGAMODE_IDENTITY_PREREG_v1.md',
                K=k, H=H, mega=dict(cm=round(dec['cm'], 4),
                                    norm=round(dec['mean_norm'], 2),
                                    eff_rank=round(dec['eff_rank'], 3)),
                V1=dict(a_rec=round(a_rec, 5), a_matched=round(a_mat, 5),
                        a_rand_mean=round(float(np.mean(a_pl)), 5),
                        z_matched=round(z_m, 2), z_plain=round(z_p, 2),
                        verdict=v1),
                V2=dict(verdict=v2, pos=ko_out['pos'],
                        neg=ko_out['neg'],
                        rand_mean=round(float(np.mean(ratios_rand)), 4),
                        matched_mean=round(float(np.mean(ratios_mat)), 4),
                        arms=ko_out, concentration=conc),
                V3=dict(jaccard=round(J, 4), jaccard_rand=round(J0, 4),
                        ratio=jr, verdict=v3),
                V4=dict(five=round(five, 5), rand5_mean=round(
                    float(np.mean(r5)), 5), z=round(z4, 2), verdict=v4,
                        head_profile=head_prof['heads']),
                verdict=dict(V1=v1, V2=v2, V3=v3, V4=v4))
            res[tag] = body
            print(f'{tag} VERDICTS: V1={v1}(z_m={z_m:.2f},z_p={z_p:.2f}) '
                  f'V2={v2}(pos={ko_out["pos"]["ratio"]:.3f} '
                  f'rand_min={min(ratios_rand):.3f}) '
                  f'V3={v3}(r={jr}) V4={v4}(z={z4:.2f})', flush=True)
    finally:
        model.close()
    out = res['A'] if smoke else res
    (OUT / ('smoke_report.json' if smoke else 'report.json')).write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    return out


def selftest():
    rng = np.random.default_rng(5)
    m = rng.standard_normal(64)
    W = rng.standard_normal((64, 40)) * 0.1
    idx = [0, 1, 2, 3]
    W[:, idx] = m[:, None] + rng.standard_normal((64, 4)) * 0.01
    a_hi = cos_mean(m, W, idx)
    a_lo = cos_mean(m, W, list(range(4, 12)))
    assert a_hi > 0.9 and a_lo < 0.4, (a_hi, a_lo)
    # HH bins: monotone activation -> deciles respected
    hh = np.linspace(0, 1, 100)
    bins = hh_bins(hh)
    assert bins[0] == 0 and bins[99] == 9 and len(set(bins)) == 10
    s = hh_matched_set(hh, bins, [95, 96, 97], seed=3)
    assert all(bins[j] >= 8 for j in s), s
    # verdict gates
    assert verdict_v1(2.5, 0.5)[0] == 'READS-THROUGH-RECOVERY'
    assert verdict_v1(2.5, 2.5)[0] == 'READS-THROUGH-RECOVERY+HH-CONFOUND'
    assert verdict_v1(0.5, 2.5)[0] == 'HH-CONFOUND'
    assert verdict_v1(0.5, 0.5)[0] == 'NO-ALIGNMENT'
    # energy share: single dominant neuron -> top1 ~ 1
    hh = np.ones(100)
    m = np.zeros(64)
    W = np.zeros((64, 100))
    m[0] = 1.0
    W[0, 3] = 2.0
    sh, order = energy_share(hh, m, W)
    assert sh['top1'] == 1.0 and order[0] == 3, sh
    assert verdict_v2(0.4, [0.9, 0.95, 0.85]) == 'CARRIER-CONCENTRATED'
    assert verdict_v2(0.6, [0.9, 0.95, 0.85]) == 'PARTIAL-CARRIER'
    assert verdict_v2(0.85, [0.9, 0.95, 0.85]) == 'NOT-CARRIER'
    assert verdict_v3(0.3, 0.05)[0] == 'SAME-SET'
    assert verdict_v3(0.01, 0.05)[0] == 'DISTINCT-SETS'
    assert verdict_v3(0.1, 0.05)[0] == 'PARTIAL-OVERLAP'
    # z-score sanity: degenerate pool -> huge z; matched value -> z=0
    z = zscore(5.0, [1.0] * 20)
    assert z > 1e6, z
    z0 = zscore(1.0, [1.0, 0.9, 1.1])
    assert abs(z0) < 1e-6, z0
    assert p6x.ATTR_BLOCKS[0] == 4 and p6z.HEADS32 == (13, 4, 8, 26, 5)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
