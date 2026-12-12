"""P3997 / D29: gradient-rank bins 33-256 (plateau cause) + functional
core -> GAIN3 per-unit mapping (per-unit grads + specificity arm).
Protocols reused verbatim from p3996 (core4, grad engine, frozen rng)."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, 'tests/glm5')
sys.path.insert(0, 'tests/gpt5')
from p3954_s3_bias_register import NEUTRAL, energy_order       # noqa: E402
import p6x_mlp_carrier as p6x                                  # noqa: E402
from p3964_d4_dose_hetero import pos0_states3                  # noqa: E402

OUT = Path('tests/gpt5/result/p3997_d29_bins_mapping')
GLM_ENGINE_SHA = ('85668be7527cf70de07027ae624e45009409cd5986bc716d5f2'
                  '679f99553045b')
PREREG_SHA = '4401e6e5728bec73'
GAIN3 = [4131, 1643, 12551]
AMP_LAYER = 37
HH_LAYER = 38
KO_LAYER = 4
HEAD_DIM = 128
ANCH_KO = -0.1078
ANCH_MIR = 1.7942
ANCH_TOP32_EFF = -0.8531
SEED = 20261212
BINS = [(33, 64), (65, 128), (129, 256)]
T0 = 0.0


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(a):
    return [np.asarray(x) for x in a]


def rand_units(k, top_set, inter, stream):
    rng = np.random.default_rng(SEED + stream)
    pool = [u for u in range(inter) if u not in top_set]
    perm = rng.permutation(len(pool))
    return sorted(pool[int(i)] for i in perm[:k])


def core4(model, prompts, ko_layer, ko_idx, off_layer, off_rows,
          fz_layer=None, fz_group=None, capture=False):
    """CE protocol; fz_group zeroed at fz_layer pos0 rows. = p3996."""
    import torch
    t = model.t
    n = len(prompts)
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    width = ((max(len(x) for x in enc) + 7) // 8) * 8
    B = p6x.BATCH
    tot_tok, tot_ce = 0, 0.0
    cap = None
    with t.no_grad():
        for st in range(0, n, B):
            chunk = list(range(st, min(st + B, n)))
            nn = len(chunk)
            ids = t.full((nn, width), model.tok.pad_token_id,
                         dtype=t.long, device='cuda')
            vb = t.zeros((nn, width), dtype=t.bool, device='cuda')
            for j, ci in enumerate(chunk):
                x = enc[ci]
                ids[j, -len(x):] = t.tensor(x, device='cuda')
                vb[j, -len(x):] = True
            pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
            is_p0 = (pos == 0) & vb
            p0r, p0c = is_p0.nonzero(as_tuple=True)
            mask = vb[:, None, None, :] & t.ones(
                width, width, dtype=t.bool, device='cuda').tril()
            orows = (np.stack([off_rows[ci] for ci in chunk])
                     if off_rows is not None else None)
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(len(model.decoder.layers)):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    if b == ko_layer and ko_idx is not None:
                        hh = hh.clone()
                        kidx = t.as_tensor(np.asarray(ko_idx),
                                           device=hh.device)
                        hh[:, :, kidx] = 0
                    if b == fz_layer and fz_group is not None:
                        hh = hh.clone()
                        uidx = t.as_tensor(fz_group, device=hh.device)
                        hh[p0r[:, None], p0c[:, None],
                           uidx[None, :]] = 0
                    xb = pp + layer.mlp.down_proj(hh)
                    if b == off_layer and orows is not None:
                        off_t = t.as_tensor(orows, dtype=xb.dtype,
                                            device=xb.device)
                        xb = xb.clone()
                        xb[p0r, p0c] += off_t
                    if capture and b == HH_LAYER:
                        c = hh[p0r, p0c].detach().cpu().float().numpy()
                        cap = c if cap is None else np.vstack([cap, c])
            if capture:
                continue
            lg = model.logits(xb).float()
            sh = vb[:, 1:] & vb[:, :-1]
            tgt = ids[:, 1:]
            ce = t.nn.functional.cross_entropy(
                lg[:, :-1].reshape(-1, lg.shape[-1]),
                tgt.reshape(-1), reduction='none').reshape(nn, width - 1)
            ce = ce * sh.float()
            tot_tok += int(sh.sum())
            tot_ce += float(ce.sum())
    if capture:
        assert cap is not None and cap.ndim == 2
        return cap
    return round(tot_ce / max(tot_tok, 1), 4)


def grad37_unit(model, prompts, ko_idx, off_rows, hh38_nat, unit=None,
                batch=8):
    """Gradient wrt hh@37 pos0 under MI@1. unit=None -> loss
    ||dhh38[GAIN3]||^2 (shared core, = p3996); unit=u -> scalar
    ||dhh38[u]||^2 (per-unit mapping)."""
    import torch
    t = model.t
    n = len(prompts)
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    width = ((max(len(x) for x in enc) + 7) // 8) * 8
    inter = model.decoder.layers[0].mlp.down_proj.in_features
    g_all = np.zeros((n, inter), dtype=np.float64)
    for st in range(0, n, batch):
        chunk = list(range(st, min(st + batch, n)))
        nn = len(chunk)
        ids = t.full((nn, width), model.tok.pad_token_id,
                     dtype=t.long, device='cuda')
        vb = t.zeros((nn, width), dtype=t.bool, device='cuda')
        for j, ci in enumerate(chunk):
            x = enc[ci]
            ids[j, -len(x):] = t.tensor(x, device='cuda')
            vb[j, -len(x):] = True
        pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
        is_p0 = (pos == 0) & vb
        p0r, p0c = is_p0.nonzero(as_tuple=True)
        mask = vb[:, None, None, :] & t.ones(
            width, width, dtype=t.bool, device='cuda').tril()
        orows = np.stack([off_rows[ci] for ci in chunk])
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        hh37 = None
        for b in range(len(model.decoder.layers)):
            with model.block(b) as layer:
                if b <= AMP_LAYER:
                    with t.no_grad():
                        q, k, v = model.qkv(layer, xb, ang)
                        z = model.attention(layer, q, k, v, mask)
                        z = z.reshape(nn, width, -1)
                        pp = xb + layer.self_attn.o_proj(z)
                        h = layer.post_attention_layernorm(pp)
                        hh = model.mlp_hidden(layer, h)
                        if b == KO_LAYER:
                            hh = hh.clone()
                            kidx = t.as_tensor(np.asarray(ko_idx),
                                               device=hh.device)
                            hh[:, :, kidx] = 0
                        pp = pp.detach()
                        if b == AMP_LAYER:
                            hh = hh.detach().requires_grad_(True)
                            hh37 = hh
                else:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                xb = pp + layer.mlp.down_proj(hh)
                if b == 36:
                    off_t = t.as_tensor(orows, dtype=xb.dtype,
                                        device=xb.device)
                    xb = xb.clone()
                    xb[p0r, p0c] = xb[p0r, p0c] + off_t
                if b == HH_LAYER:
                    hh38 = hh[p0r, p0c]
        if unit is None:
            nat = t.as_tensor(hh38_nat[chunk][:, GAIN3],
                              dtype=hh38.dtype, device=hh38.device)
            loss = ((hh38[:, GAIN3] - nat) ** 2).sum()
        else:
            nat = t.as_tensor(hh38_nat[chunk][:, unit],
                              dtype=hh38.dtype, device=hh38.device)
            loss = ((hh38[:, unit] - nat) ** 2).sum()
        g = torch.autograd.grad(loss, hh37)[0][p0r, p0c]
        g_all[chunk] = g.float().cpu().numpy()
        del loss, g, hh38, hh37
        model.decoder.zero_grad(set_to_none=True)
        t.cuda.empty_cache()
    return g_all


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    res = dict(mode='smoke' if smoke else 'main', n_mat=len(neutral),
               t_start=time.strftime('%Y-%m-%d %H:%M:%S'))
    sha_glm = sha256('tests/glm5/kv_bf_glm9.py')
    sha_p = sha256('research/glm5/docs/P3997_D29_BINS_MAPPING_'
                   'PREREG_v1.md')
    res['frozen'] = dict(script=sha256(__file__)[:16], glm=sha_glm[:16],
                         prereg=sha_p[:16])
    assert sha_glm == GLM_ENGINE_SHA, 'GLM engine drift'
    assert sha_p[:16] == PREREG_SHA, 'prereg drift'
    assert BINS == [(33, 64), (65, 128), (129, 256)]
    from kv_bf_glm9 import Engine as GEngine
    gm = GEngine()
    try:
        import p6c_isa_expanded as p6cA
        mat_iso = p6x.true_material(p6cA, gm, False)['iso']
        eo = energy_order(gm, mat_iso, 8833)
        top16g = [int(x) for x in eo[:16]]
        assert int(eo[0]) == 8833
        enc = [gm.tok.encode(s, add_special_tokens=False)
               for s in neutral]
        gnat = pos0_states3(gm, enc, len(gm.layers))
        gko = pos0_states3(gm, enc, len(gm.layers), ko_layer=KO_LAYER,
                           ko_idx=top16g)
        off36 = (gnat['out'][36] - gko['out'][36]).astype(np.float64)
        mi = -off36
        res['inj_norm'] = round(
            float(np.linalg.norm(mi, axis=1).mean()), 1)
        hh_nat0 = core4(gm, neutral, KO_LAYER, None, 36, None,
                        capture=True)
        inter = hh_nat0.shape[1]
        caps_mi = core4(gm, neutral, KO_LAYER, top16g, 36,
                        rows(1.0 * mi), capture=True)
        # shared-core grad (all GAIN3) for top32, then per-unit grads
        g_all = grad37_unit(gm, neutral, top16g, rows(1.0 * mi),
                            hh38_nat=caps_mi)
        score = np.abs(g_all).mean(axis=0)
        order = np.argsort(-score)
        top256 = [int(u) for u in order[:256]]
        top32 = top256[:32]
        per_top8 = {}
        for u in GAIN3:
            gu = grad37_unit(gm, neutral, top16g, rows(1.0 * mi),
                             hh38_nat=caps_mi, unit=u)
            su = np.abs(gu).mean(axis=0)
            per_top8[str(u)] = [int(x) for x in np.argsort(-su)[:8]]
        res['top32'] = top32
        res['per_top8'] = per_top8
        res['per_overlap'] = {
            f'{a}_{b}': len(set(per_top8[str(a)])
                            & set(per_top8[str(b)]))
            for ai, a in enumerate(GAIN3)
            for b in GAIN3[ai + 1:]}
        spec8 = per_top8['4131']
        rand8 = rand_units(8, set(spec8), inter, 5)
        res['spec8'] = spec8
        res['rand8'] = rand8
        print(f"grads done ({time.time() - T0:.0f}s)", flush=True)
        # ---------- CE arms ----------
        arms = [('NAT', None, None),
                ('KO16', top16g, None),
                ('ZERO', top16g, rows(0 * mi)),
                ('MI@1', top16g, rows(1.0 * mi)),
                ('TOP32', top16g, rows(1.0 * mi))]
        bin_arms = []
        for lo, hi in BINS:
            bin_arms.append((f'G{lo}_{hi}', top256[lo - 1:hi]))
            rnd = rand_units(hi - lo + 1, set(top256), inter,
                             1 + lo // 64)
            bin_arms.append((f'R{lo}_{hi}', rnd))
        for name, grp in bin_arms:
            arms.append((name, top16g, rows(1.0 * mi)))
        arms += [('SPEC8', top16g, rows(1.0 * mi)),
                 ('RAND8', top16g, rows(1.0 * mi))]
        res['d'] = {}
        for name, kidx, orows in arms:
            fz, grp = None, None
            if name == 'TOP32':
                fz, grp = AMP_LAYER, top32
            elif name in dict(bin_arms):
                fz, grp = AMP_LAYER, dict(bin_arms)[name]
            elif name == 'SPEC8':
                fz, grp = AMP_LAYER, spec8
            elif name == 'RAND8':
                fz, grp = AMP_LAYER, rand8
            loss = core4(gm, neutral, KO_LAYER, kidx, 36, orows,
                         fz_layer=fz, fz_group=grp)
            res[name] = loss
            print(f'A {name}: {loss:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        nat0 = res['NAT']
        res['d'] = {a: round(res[a] - nat0, 4) for a, *_ in arms}
        mir = res['d']['MI@1']
        watch = ['TOP32', 'SPEC8', 'RAND8'] + [n for n, _ in bin_arms]
        res['eff'] = {a: round(res['d'][a] - mir, 4) for a in watch}
        # ---------- captures: SPEC8 specificity ----------
        cap_spec = core4(gm, neutral, KO_LAYER, top16g, 36,
                         rows(1.0 * mi), fz_layer=AMP_LAYER,
                         fz_group=spec8, capture=True)
        dspec = cap_spec - hh_nat0
        dmi = caps_mi - hh_nat0
        res['dhh'] = {str(u): {
            'MI': round(float(np.linalg.norm(dmi[:, u], axis=0)
                              .mean()), 2),
            'SPEC8': round(float(np.linalg.norm(dspec[:, u], axis=0)
                                 .mean()), 2)} for u in GAIN3}
        dshr = {}
        for u in GAIN3:
            base = res['dhh'][str(u)]['MI']
            dshr[str(u)] = (round(1 - res['dhh'][str(u)]['SPEC8']
                                  / base, 4) if base > 1e-9 else None)
        res['dshr'] = dshr
        print(f"captures done ({time.time() - T0:.0f}s)", flush=True)
    finally:
        gm.close()
        import gc
        gc.collect()
        import torch
        torch.cuda.empty_cache()
    # ---------- verdicts ----------
    fails = res['fails'] = []
    res['wall_min'] = round((time.time() - T0) / 60, 1)
    if not smoke:
        res['anchor'] = dict(
            ok=(abs(res['d']['KO16'] - ANCH_KO) <= 0.02
                and abs(res['d']['MI@1'] - ANCH_MIR) <= 0.15
                and abs(res['d']['ZERO'] - res['d']['KO16']) <= 0.02))
        if not res['anchor']['ok']:
            fails.append('G-A')
        res['g_m0'] = dict(eff_top32=res['eff']['TOP32'],
                           ok=bool(abs(res['eff']['TOP32']
                                       - ANCH_TOP32_EFF) <= 0.02))
        if not res['g_m0']['ok']:
            fails.append('G-M0')
        ratios = {}
        for lo, hi in BINS:
            eg = abs(res['eff'][f'G{lo}_{hi}'])
            er = abs(res['eff'][f'R{lo}_{hi}'])
            ratios[f'{lo}_{hi}'] = (round(eg / er, 3) if er > 1e-9
                                    else None)
        res['g_n1'] = dict(ratios=ratios,
                           branch=('true_tail'
                                   if all(v >= 2 for v in
                                          ratios.values()) else
                                   'rank_failure'
                                   if all(v < 1.5 for v in
                                          ratios.values()) else
                                   'boundary_decay'))
        ds = res['dshr']
        s4131, s1643, s12551 = (ds['4131'] or 0), (ds['1643'] or 0), \
            (ds['12551'] or 0)
        denom = max(abs(s1643), abs(s12551), 1e-9)
        specr = abs(s4131) / denom if s4131 >= 0 else 0.0
        res['g_m1'] = dict(
            dshr=ds, spec_ratio=round(specr, 3),
            branch=('specific_mapping' if specr >= 3 else
                    'shared_relay' if specr < 1.5 else
                    'partial_specific'))
        if abs(res['eff']['RAND8']) >= 0.1:
            fails.append('G-M1-ctrl')
        res['verdict'] = ('ALL-PASS' if not fails
                          else 'FAILED [' + ', '.join(fails) + ']')
    else:
        res['verdict'] = 'SMOKE'
    res['t_end'] = time.strftime('%Y-%m-%d %H:%M:%S')
    (OUT / 'report.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    print('VERDICT:', res['verdict'], f'wall={res["wall_min"]}min',
          flush=True)
    return res


def selftest():
    # 1) bin slices: gradient rank order preserved
    score = np.arange(300, 0, -1)
    order = np.argsort(-score)
    b = order[32:64]
    assert b[0] == 32 and len(b) == 32
    b2 = order[128:256]
    assert b2[0] == 128 and b2[-1] == 255
    # 2) pos0-row zero regression (3985)
    a = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    c = a.copy()
    p0r, p0c = np.array([0]), np.array([1])
    uidx = np.array([2, 3])
    c[p0r[:, None], p0c[:, None], uidx[None, :]] = 0
    assert (c[0, 1, [2, 3]] == 0).all()
    assert (c[0, 0] == a[0, 0]).all()
    assert (c[1] == a[1]).all()
    # 3) rng stream determinism + exclusion
    r = rand_units(4, {0, 1, 2}, 16, 5)
    assert r == rand_units(4, {0, 1, 2}, 16, 5)
    assert not (set(r) & {0, 1, 2}) and len(set(r)) == 4
    # 4) spec ratio arithmetic
    assert abs(abs(0.3) / max(abs(0.1), abs(0.05), 1e-9) - 3.0) < 1e-9
    # 5) grad dual-mode selection arithmetic
    hh = np.arange(12, dtype=np.float64).reshape(2, 6)
    nat3 = hh[:, [0, 1, 2]]
    l_all = ((hh[:, [0, 1, 2]] - nat3) ** 2).sum()
    l_u = ((hh[:, 1] - nat3[:, 1]) ** 2).sum()
    assert l_all == 0 and l_u == 0
    hh2 = hh + 1
    assert ((hh2[:, 1] - nat3[:, 1]) ** 2).sum() == 2.0
    # 6) frozen constants
    assert BINS == [(33, 64), (65, 128), (129, 256)]
    assert GAIN3 == [4131, 1643, 12551]
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
