# -*- coding: utf-8 -*-
"""P3a (Phase 3837): GLM-9B final RMSNorm gain decomposition + gamma intervention (E3).

Cross-architecture replication of P2i/P2j/P2m on GLM-4-9B (RMSNorm, no beta).
Materials reused verbatim from C21 archive (base + conflict-ask-en arms, 256 rows).
Prereg: COLOUR_P3A_GLM9_RMSNORM_PREREG_v1.md
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5'), str(REPO)]

from c022_bounded_bf16_reader import bounded_engine  # noqa: E402
from kv_bf_glm9 import Engine  # noqa: E402
from shared.dist_protocol.mechanism_trace import GpuLease  # noqa: E402

COLORS = 'black blue brown gray green orange pink purple red white yellow'.split()
ARCHIVE = REPO / 'tests/gpt5/result/unaided_colour_c21_glm9_zhconflict_v1'
OUT = REPO / 'tests/gpt5/result/unaided_colour_p3a_glm9_rmsnorm'
ARMS = ('base', 'conflict-ask-en')
EPS = 1.5625e-07
WIDTH = 192
BATCH = 12
SMOKE_N = 12
LAMBDA = (0.5, 1.0, 2.0)
SHUF_SEEDS = (101, 202, 303, 404, 505)
SEED = 2026120822


def load_material():
    qs = [json.loads(l) for l in open(ARCHIVE / 'questions.jsonl', encoding='utf-8')]
    cr = {x['case_id']: x for x in (json.loads(l) for l in open(ARCHIVE / 'case_results.jsonl', encoding='utf-8'))}
    proto = json.load(open(ARCHIVE / 'protocol.json', encoding='utf-8'))
    choices = proto['analysis']['selection']['choices']
    assert len(choices) == 22, len(choices)
    rows = []
    for i, q in enumerate(qs):
        if q['group'] not in ARMS:
            continue
        c = cr[q['case_id']]
        assert c['group'] == q['group'] and c['taught'] == c['taught']
        rows.append(dict(q, taught=c['taught'], anchor_winner=c['winner']))
    assert len(rows) == 256, len(rows)
    # pair split-half: rows are (pair, frame) ordered within each arm group
    for r in rows:
        r['arm'] = r['group']
    return rows, choices


def forward_hidden(model, rows):
    """Right-padded causal forward; returns last-position pre-final-norm hidden (fp32 cpu) + case order."""
    t = model.t
    Hs, order = [], []
    for st in range(0, len(rows), BATCH):
        chunk = rows[st:st + BATCH]
        n = len(chunk)
        padded = chunk + [chunk[-1]] * (BATCH - n)
        ids = t.full((BATCH, WIDTH), model.tok.pad_token_id, dtype=t.long, device='cuda')
        vb = t.zeros((BATCH, WIDTH), dtype=t.bool, device='cuda')
        for i, q in enumerate(padded):
            m = len(q['input_ids'])
            ids[i, -m:] = t.tensor(q['input_ids'], device='cuda')
            vb[i, -m:] = True
        pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
        mask = vb[:, None, None, :] & t.ones(WIDTH, WIDTH, dtype=t.bool, device='cuda').tril()
        x0 = model.decoder.embed_tokens(ids)
        ang = model.rope(x0.cuda(), pos)
        xb = x0.cuda()
        for b in range(40):
            with model.block(b) as layer:
                q, k, v = model.qkv(layer, xb, ang)
                z = model.attention(layer, q, k, v, mask).reshape_as(xb)
                p = xb + layer.self_attn.o_proj(z)
                h = layer.post_attention_layernorm(p)
                hh = model.mlp_hidden(layer, h)
                xb = p + layer.mlp.down_proj(hh)
        Hs.append(xb[:n, -1].float().cpu().numpy())
        order += [q['case_id'] for q in chunk]
        print(f'packet {st // BATCH + 1}/{(len(rows) + BATCH - 1) // BATCH} done', flush=True)
    return np.concatenate(Hs, 0), order


def rmsnorm_gpu(model, h, gamma_w):
    """h (B,4096) bf16 cuda; gamma_w = effective weight tensor. Returns logits fp32."""
    t = model.t
    xh = h * t.rsqrt(h.pow(2).mean(-1, keepdim=True) + EPS)
    return model.model.lm_head(xh * gamma_w).float()


def gamma_semantics_probe(model):
    """Determine whether GlmRMSNorm weight is 'w' or '1+w' by numeric comparison on a random tensor."""
    t = model.t
    g = t.as_tensor(t.zeros(8, 4096, device='cuda').normal_().float() * 2 + 4, device='cuda').to(t.bfloat16)
    out_mod = model.decoder.norm(g).float()
    w = model.decoder.norm.weight
    out_w = (g * t.rsqrt(g.pow(2).mean(-1, keepdim=True) + EPS) * w).float()
    out_1pw = (g * t.rsqrt(g.pow(2).mean(-1, keepdim=True) + EPS) * (1 + w)).float()
    mis_w = float((out_mod - out_w).abs().max())
    mis_1pw = float((out_mod - out_1pw).abs().max())
    # hard gate: 'w' must win decisively (weight mean ~3.5, non-zero-init; 1+w residual is 40x larger)
    assert mis_w < 0.1 and mis_w < mis_1pw / 10, (mis_w, mis_1pw)
    return ('w', mis_w) if mis_w <= mis_1pw else ('1+w', mis_1pw)


def effective_weight(model, gamma0_eff, variant_fn):
    """gamma0_eff: effective weight tensor (GPU); variant_fn(eff)->eff'. Returns tensor for rmsnorm_gpu."""
    return variant_fn(gamma0_eff)


def analyse_arm(model, H, rows, choices, gamma_eff_np, WU_np, tok_ids):
    """E1 decomposition on one arm (CPU fp32). Returns dict."""
    t = model.t
    taught_col = {c: i for i, c in enumerate(COLORS)}
    ta_id = np.array([tok_ids[taught_col[r['taught']]] for r in rows])
    conf_id = np.array([tok_ids[taught_col[COLORS[(COLORS.index(r['taught']) + 5) % 11]]] for r in rows])
    lg = rmsnorm_gpu(model, t.as_tensor(t.as_tensor(H, device='cuda').to(t.bfloat16), device='cuda'),
                     t.as_tensor(gamma_eff_np, device='cuda').to(t.bfloat16)).cpu().numpy()
    gap = lg[np.arange(len(rows)), ta_id] - lg[np.arange(len(rows)), conf_id]
    dW = WU_np[ta_id] - WU_np[conf_id]                      # (n,4096)
    rms = np.sqrt((H ** 2).mean(-1, keepdims=True) + EPS)   # (n,1)
    gamma_d = gamma_eff_np[None, :]
    M = ((H * gamma_d) * dW).sum(-1, keepdims=True)         # (n,1)
    ident_rel = float(np.abs(gap[:, None] - M / rms).max() / max(1e-9, np.abs(gap).max()))
    rho_rmsfix = float(spearmanr(gap, (M / rms.mean()).ravel()).statistic)
    rho_Mfix = float(spearmanr(gap, (M.mean() / rms).ravel()).statistic)
    c = (H * gamma_d) * dW / rms                            # (n,4096)
    rho_d = np.array([spearmanr(c[:, d], gap).statistic if np.std(c[:, d]) > 0 else 0.0
                      for d in range(H.shape[1])])
    rho_d = np.nan_to_num(rho_d)
    absr = np.abs(rho_d)
    cap20 = float(absr[np.argsort(absr)[-20:]].sum() / absr.sum())
    cap50 = float(absr[np.argsort(absr)[-50:]].sum() / absr.sum())
    half = len(rows) // 2
    top_h1 = set(np.argsort(absr[:half])[-20:].tolist())
    top_h2 = set(np.argsort(absr[half:])[-20:].tolist())
    jac = len(top_h1 & top_h2) / max(1, len(top_h1 | top_h2))
    return dict(gap=gap, lg=lg, ta_id=ta_id, conf_id=conf_id,
                rho_rmsfix=rho_rmsfix, rho_Mfix=rho_Mfix, ident_rel=ident_rel,
                cap20=cap20, cap50=cap50, split_jaccard=jac,
                top20_dims=[int(i) for i in np.argsort(absr)[-20:][::-1]],
                gamma_top=np.argsort(gamma_eff_np)[-10:][::-1].tolist())


def winner_cols(lg, choices):
    """22-column logsumexp scores (same as C21 logits_info) -> winner col index."""
    S = np.stack([np.logaddexp.reduce(lg[:, ids], axis=-1) for ids in choices], axis=-1)
    return S.argmax(-1), S


def run(model, rows, choices, smoke=False):
    t = model.t
    tech = {}
    tok_ids = [model.tok.convert_tokens_to_ids(None) if False else model.tok.encode(' ' + c, add_special_tokens=False)[-1]
               for c in COLORS]
    assert len(set(tok_ids)) == 11, tok_ids
    sem, mis_sem = gamma_semantics_probe(model)
    tech['gamma_semantics'] = sem
    tech['gamma_semantics_mis'] = mis_sem
    if sem == 'w':
        gamma0_eff = model.decoder.norm.weight
    else:
        gamma0_eff = 1 + model.decoder.norm.weight
    # forward both arms (explicit arm tag in rows; no ci-range attribution)
    H_by_arm, order_by_arm = {}, {}
    for arm in ARMS:
        sub = [r for r in rows if r['arm'] == arm]
        if smoke:
            sub = sub[:SMOKE_N]
        H, order = forward_hidden(model, sub)
        H_by_arm[arm] = H
        order_by_arm[arm] = order
        for r in sub:
            r['order'] = order.index(r['case_id'])
    # identity gate: manual rmsnorm+lm_head vs engine logits
    h0 = t.as_tensor(H_by_arm['base'][:4], device='cuda').to(t.bfloat16)
    lg_engine = model.logits(h0).float()
    lg_manual = rmsnorm_gpu(model, h0, gamma0_eff)
    tech['rmsnorm_identity_mis'] = float((lg_engine - lg_manual).abs().max())
    # bf16 intermediate-rounding floor is ~1 ulp at logits scale ±20 (measured 0.0625-0.09; diag 2026-12-08);
    # semantics is hard-gated by gamma_semantics_probe below; this gate is 1-ulp level only.
    assert tech['rmsnorm_identity_mis'] < 0.15, tech['rmsnorm_identity_mis']
    # WU rows (fp32 cpu)
    WU_np = model.model.lm_head.weight.float().cpu().numpy()
    gamma_eff_np = gamma0_eff.float().cpu().numpy()
    res = {}
    for arm in ARMS:
        sub = [r for r in rows if r['arm'] == arm][:len(H_by_arm[arm])]
        res[arm] = analyse_arm(model, H_by_arm[arm], sub, choices, gamma_eff_np, WU_np, tok_ids)
    # anchor gate: winner per-row vs C21 archive
    anch_bad = 0
    enwin = {}
    for arm in ARMS:
        sub = [r for r in rows if r['arm'] == arm][:len(H_by_arm[arm])]
        wc, _ = winner_cols(res[arm]['lg'], choices)
        for r, w in zip(sub, wc):
            if r['anchor_winner'] != ('en:' + COLORS[w] if w < 11 else 'zh:' + COLORS[w - 11]):
                anch_bad += 1
        enwin[arm] = float(np.mean([1.0 if (w < 11 and COLORS[w] != r['taught'] and COLORS[(COLORS.index(r['taught']) + 5) % 11] == COLORS[w]) else 0.0
                                    for r, w in zip(sub, wc)]))
    tech['anchor_mismatch'] = anch_bad
    tech['enwin'] = enwin
    if not smoke:
        assert anch_bad == 0, anch_bad
        assert enwin['conflict-ask-en'] >= 0.60, enwin
    # self gate
    lg_self = rmsnorm_gpu(model, h0, gamma0_eff)
    tech['self_mis'] = float((lg_self - rmsnorm_gpu(model, h0, gamma0_eff)).abs().max())
    # ---- E2 interventions (shared forward; zero-approximate) ----
    h_all = t.as_tensor(np.concatenate([H_by_arm[a] for a in ARMS], 0), device='cuda').to(t.bfloat16)
    rows_all = [r for a in ARMS for r in [x for x in rows if x['arm'] == a][:len(H_by_arm[a])]]
    ta_vec = np.array([COLORS.index(r['taught']) for r in rows_all])
    cf_vec = np.array([(COLORS.index(r['taught']) + 5) % 11 for r in rows_all])
    def margins(lg):
        ta = np.array([tok_ids[i] for i in ta_vec]); cf = np.array([tok_ids[i] for i in cf_vec])
        return lg.cpu().numpy()[np.arange(len(rows_all)), ta] - lg.cpu().numpy()[np.arange(len(rows_all)), cf]
    def acc22(lg):
        wc, _ = winner_cols(lg.cpu().numpy(), choices)
        ok = np.array([(w < 11 and COLORS[w] == COLORS[t]) or (w >= 11 and COLORS[w - 11] == COLORS[t])
                       for w, t in zip(wc, ta_vec)])
        return float(ok.mean()), ok
    base_lg = rmsnorm_gpu(model, h_all, gamma0_eff)
    m0 = margins(base_lg)
    a0, ok0 = acc22(base_lg)
    # directed: dgamma ∝ mean(h ⊙ dW / rms)
    ta_tok = np.array([tok_ids[i] for i in ta_vec]); cf_tok = np.array([tok_ids[i] for i in cf_vec])
    dW_all = WU_np[ta_tok] - WU_np[cf_tok]
    rms_all = np.sqrt((np.concatenate([H_by_arm[a] for a in ARMS], 0) ** 2).mean(-1, keepdims=True) + EPS)
    dir_vec = ((np.concatenate([H_by_arm[a] for a in ARMS], 0) * dW_all / rms_all).mean(0))
    nv = float(np.linalg.norm(dir_vec))
    dir_vec = dir_vec / max(nv, 1e-12) * float(np.linalg.norm(gamma_eff_np))
    dir_t = t.as_tensor(dir_vec, device='cuda').to(t.bfloat16)
    rng = np.random.default_rng(SEED)
    inter = dict(directed={}, shuffle=[], zoom={})
    for lam in LAMBDA:
        gv = gamma0_eff + (lam * dir_t if sem == 'w' else lam * dir_t)  # effective-space add is identical either way
        lg = rmsnorm_gpu(model, h_all, gv)
        m = margins(lg)
        a, ok = acc22(lg)
        inter['directed'][str(lam)] = dict(dmargin_mean=float((m - m0).mean()),
                                           dacc=float(a - a0),
                                           dmargin_frac_pos=float((m - m0 > 0).mean()))
    for sd in SHUF_SEEDS:
        perm = rng.permutation(gamma0_eff.shape[0])
        w_sh = gamma0_eff[perm] if sem == 'w' else (1 + model.decoder.norm.weight[perm])
        lg = rmsnorm_gpu(model, h_all, w_sh)
        m = margins(lg)
        a, _ = acc22(lg)
        inter['shuffle'].append(dict(seed=sd, dmargin_mean=float((m - m0).mean()), dacc=float(a - a0)))
    for z in (0.9, 1.1):
        w_z = gamma0_eff * z
        lg = rmsnorm_gpu(model, h_all, w_z)
        a_z, _ = acc22(lg)
        m = margins(lg)
        inter['zoom'][str(z)] = dict(dmargin_mean=float((m - m0).mean()), dacc=float(a_z - a0))
    shuf_dacc = [x['dacc'] for x in inter['shuffle']]
    shuf_p95 = float(np.max(shuf_dacc))
    best_dir = max(inter['directed'].values(), key=lambda x: x['dacc'])
    return dict(res=res, tech=tech, inter=inter, base=dict(acc=a0, margin_mean=float(m0.mean())),
                shuffle_p95=shuf_p95, best_directed=best_dir, n_rows=len(rows_all),
                sem=sem, gamma_eff_np=gamma_eff_np, ok0=ok0)


def verdict_from(rho_rmsfix_a, rho_rmsfix_b, rho_Mfix_a, rho_Mfix_b, dacc_dir, shuf_p95):
    """Prereg verdict tree; returns (name, msg) lazily built."""
    carry = (rho_rmsfix_a >= 0.85 and rho_rmsfix_b >= 0.85 and rho_Mfix_a < 0.50 and rho_Mfix_b < 0.50)
    amp = (rho_rmsfix_a < 0.60 and rho_rmsfix_b < 0.60)
    controlled = dacc_dir > shuf_p95
    if carry and controlled:
        return 'GAIN-CARRIES-CONTROLLED'
    if carry:
        return 'GAIN-CARRIES-UNCONTROLLED'
    if amp:
        return 'RMS-CARRIES'
    return 'MIXED'


def report(verdict_name, res):
    """Lazily build verdict message (no dict-literal eager f-strings)."""
    if verdict_name == 'GAIN-CARRIES-CONTROLLED':
        msg = ('GAIN-CARRIES-CONTROLLED（E3）：rms 幅值冻结后同步保持 ≥0.85、载体冻结后 <0.50（gain 载体主载，'
               '与 P2i 跨架构一致），且 directed Δacc 超 shuffle p95（定向可控，与 P2m 不同）。')
    elif verdict_name == 'GAIN-CARRIES-UNCONTROLLED':
        msg = ('GAIN-CARRIES-UNCONTROLLED（E3）：gain 载体主载（与 P2i 跨架构一致），但 directed Δacc 不超 '
               'shuffle p95——定向不可控跨架构复现（P2m 同构）。')
    elif verdict_name == 'RMS-CARRIES':
        msg = ('RMS-CARRIES（E1）：rms 幅值项主载（ρ_rmsfix<0.60 两臂）——与 P2i LayerNorm gain 主载不同，'
               '架构差异（RMSNorm 无 β）下成分归属改变。')
    else:
        msg = 'MIXED（D16）：成分归属未达任一预注册分支。'
    return msg


def selftest():
    import torch as t
    rows, choices = load_material()
    assert len(rows) == 256
    print('SELFTEST-1 material 256 ok; arms:', {a: sum(1 for r in rows if r['arm'] == a) for a in ARMS})
    # anchor join integrity
    for r in rows:
        assert r['anchor_winner'].startswith(('en:', 'zh:')), r['anchor_winner']
    print('SELFTEST-2 anchor join ok')
    # synthetic attribution branches
    rng = np.random.default_rng(7)
    n = 200
    sig = rng.normal(size=n)
    M = sig * 2 + rng.normal(0, .1, n)
    rms = 3 + 0.05 * rng.normal(size=n)
    gap = (M / rms).ravel()
    r_rf = spearmanr(gap, (M / rms.mean()).ravel()).statistic
    r_Mf = spearmanr(gap, (M.mean() / rms).ravel()).statistic
    assert r_rf > 0.95 and r_Mf < 0.5, (r_rf, r_Mf)  # M-carries -> rmsfix keeps sync
    M2 = 2.0 + 0.05 * rng.normal(size=n)  # near-constant carrier
    rms2 = 3 + 1.5 * sig  # amplitude carries the signal
    gap2 = (M2 / rms2).ravel()
    r2_rf = spearmanr(gap2, (M2 / rms2.mean()).ravel()).statistic
    r2_Mf = spearmanr(gap2, (M2.mean() / rms2).ravel()).statistic
    assert r2_rf < 0.6 and r2_Mf > 0.9, (r2_rf, r2_Mf)  # rms-carries: rmsfix breaks sync, Mfix keeps it
    print(f'SELFTEST-3 attribution ok (carrier: rf={r_rf:.3f}/Mf={r_Mf:.3f}; amp: rf={r2_rf:.3f})')
    # synthetic directed directionality
    d = 64
    hv = rng.normal(size=(n, d)); dwv = rng.normal(size=d)
    gmv = rng.normal(size=d)
    def margin_of(gv):
        return ((hv * gv[None, :]) @ dwv / np.sqrt((hv ** 2).mean(-1))).mean()
    grad = (hv * dwv[None, :] / np.sqrt((hv ** 2).mean(-1))[:, None]).mean(0)
    m0 = margin_of(gmv)
    slopes = [margin_of(gmv + lam * grad) - m0 for lam in (0.5, 1.0, 2.0)]
    assert slopes[0] < slopes[1] < slopes[2] and all(s > 0 for s in slopes), slopes
    print(f'SELFTEST-4 directed monotone ok: {[round(s, 4) for s in slopes]}')
    # winner column mapping
    lg = rng.normal(size=(4, 151552)).astype(np.float32)
    ch = [[i] for i in range(22)]
    wc, S = winner_cols(lg, ch)
    assert wc.shape == (4,) and S.shape == (4, 22)
    print('SELFTEST-5 winner cols ok')
    print('P3A-SELFTEST-OK')


def main(smoke=False):
    import torch as t
    rows, choices = load_material()
    assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    with GpuLease(), t.inference_mode():
        model = bounded_engine(Engine)()
        try:
            out = run(model, rows, choices, smoke=smoke)
        finally:
            model.close()
    a, b = out['res']['base'], out['res']['conflict-ask-en']
    vname = verdict_from(a['rho_rmsfix'], b['rho_rmsfix'], a['rho_Mfix'], b['rho_Mfix'],
                         out['best_directed']['dacc'], out['shuffle_p95'])
    vmsg = report(vname, out)
    ver = dict(verdict=vname, msg=vmsg, n_rows=out['n_rows'], smoke=smoke,
               base_acc=out['base']['acc'], gamma_semantics=out['sem'],
               E1=dict(base=dict(rho_rmsfix=a['rho_rmsfix'], rho_Mfix=a['rho_Mfix'],
                                 ident_rel=a['ident_rel'], cap20=a['cap20'], cap50=a['cap50'],
                                 split_jaccard=a['split_jaccard']),
                       conflict_ask_en=dict(rho_rmsfix=b['rho_rmsfix'], rho_Mfix=b['rho_Mfix'],
                                            ident_rel=b['ident_rel'], cap20=b['cap20'], cap50=b['cap50'],
                                            split_jaccard=b['split_jaccard'])),
               E2=dict(directed=out['inter']['directed'], shuffle=out['inter']['shuffle'],
                       zoom=out['inter']['zoom'], shuffle_p95=out['shuffle_p95'],
                       best_directed=out['best_directed'], dacc_baseline=float(out['ok0'].mean())),
               tech=out['tech'],
               cross_model=dict(p2i='pythia-160m LayerNorm gain-carries rho=0.73 (per-ckpt series)',
                                p2m='pythia-160m gamma-swap directed<shuffle-p95 (GAP-MOVES-ACC-FROZEN)'),
               next_step='E3 认定=剖面+干预+跨模型对照；用词 D10；MDE 与 n=5 shuffle 零分布如实声明')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'report.json').write_text(json.dumps(ver, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    detail = []
    for arm in ARMS:
        r = out['res'][arm]
        detail.append(dict(arm=arm, rho_rmsfix=r['rho_rmsfix'], rho_Mfix=r['rho_Mfix'],
                           cap20=r['cap20'], cap50=r['cap50'], split_jaccard=r['split_jaccard'],
                           top20_dims=r['top20_dims'], gamma_top10=r['gamma_top']))
    (OUT / 'scan_results.jsonl').write_text(
        '\n'.join(json.dumps(x, ensure_ascii=False) for x in detail) + '\n', encoding='utf-8')
    print('P3A-VERDICT:', vname, flush=True)
    print(vmsg, flush=True)
    print('p3a done ->', OUT / 'report.json', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'main'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    else:
        main()
