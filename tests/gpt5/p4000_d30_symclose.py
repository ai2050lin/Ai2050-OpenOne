"""P4000 / D30: relay-bundle symmetry closure + additivity + OPEN5 band
overlap. Protocols reused verbatim from p3997 (core4, grad engine, frozen
rng). Mirrors penalty line closure phase: after this, line frozen."""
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

OUT = Path('tests/gpt5/result/p4000_d30_symclose')
GLM_ENGINE_SHA = ('85668be7527cf70de07027ae624e45009409cd5986bc716d5f2'
                  '679f99553045b')
PREREG_SHA = '603c1c6c11000ccb'
GAIN3 = [4131, 1643, 12551]
OPEN5 = [7361, 13637, 11864, 722, 12551]
AMP_LAYER = 37
HH_LAYER = 38
KO_LAYER = 4
ANCH_KO = -0.1078
ANCH_MIR = 1.7942
ANCH_TOP32_EFF = -0.8531
ANCH_SPEC8_EFF = -0.1851
ANCH_DSHR_4131 = 0.1171
SEED = 20261212
# frozen per-top8 bundles from P3997 report.json (bit-exact replication)
FRZ_TOP32 = [552, 7392, 5878, 852, 5338, 4112, 7827, 7259, 698, 5277,
             7033, 6817, 7191, 13266, 8507, 10578, 486, 1141, 7221,
             2457, 10161, 6337, 11587, 6362, 7432, 13491, 5733, 1156,
             9003, 813, 1541, 11379]
FRZ_PER8 = {'4131': [552, 7392, 5878, 852, 5338, 4112, 7827, 7259],
            '1643': [8704, 10565, 10779, 7578, 5878, 4112, 9013, 7333],
            '12551': [2964, 13266, 7922, 2608, 8876, 899, 9700, 11260]}
FRZ_DHH_MI = {'4131': 5595.58, '1643': 929.73, '12551': 496.99}
SHARED2 = sorted(set(FRZ_PER8['4131']) & set(FRZ_PER8['1643']))
JOINT_4131_1643 = sorted(set(FRZ_PER8['4131'])
                         | set(FRZ_PER8['1643']))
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
    """CE protocol; fz_group zeroed at fz_layer pos0 rows. = p3997."""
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
    sha_p = sha256('research/glm5/docs/P4000_D30_SYMCLOSE_PREREG_v1.md')
    res['frozen'] = dict(script=sha256(__file__)[:16], glm=sha_glm[:16],
                         prereg=sha_p[:16])
    assert sha_glm == GLM_ENGINE_SHA, 'GLM engine drift'
    assert sha_p[:16] == PREREG_SHA, 'prereg drift'
    assert SHARED2 == [4112, 5878] and len(JOINT_4131_1643) == 14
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
        # shared-core grad (all GAIN3) for top256/band, then per-unit
        g_all = grad37_unit(gm, neutral, top16g, rows(1.0 * mi),
                            hh38_nat=caps_mi)
        score = np.abs(g_all).mean(axis=0)
        order = np.argsort(-score)
        top256 = [int(u) for u in order[:256]]
        top32 = top256[:32]
        if not smoke:
            assert top32 == FRZ_TOP32, 'top32 drift vs P3997'
        per_top8 = {}
        for u in GAIN3:
            gu = grad37_unit(gm, neutral, top16g, rows(1.0 * mi),
                             hh38_nat=caps_mi, unit=u)
            su = np.abs(gu).mean(axis=0)
            per_top8[str(u)] = [int(x) for x in np.argsort(-su)[:8]]
        if not smoke:
            assert per_top8 == FRZ_PER8, 'per_top8 drift vs P3997'
        # band overlap analysis (zero CE cost): ranks 33-128 x OPEN5
        band = top256[32:128]
        ov_band = sorted(set(band) & set(OPEN5))
        res['band_open5'] = dict(
            band_size=len(band), overlap=ov_band,
            n_overlap=len(ov_band),
            note='12551 dual membership GAIN3 x OPEN5 known')
        res['top32'] = top32
        res['per_top8'] = per_top8
        spec8 = per_top8['4131']
        b8_1643 = per_top8['1643']
        b8_12551 = per_top8['12551']
        union_all = set(spec8) | set(b8_1643) | set(b8_12551)
        rand8 = rand_units(8, set(spec8), inter, 5)
        rand8_b = rand_units(8, union_all, inter, 6)
        res['rand8'] = rand8
        res['rand8_b'] = rand8_b
        res['shared2'] = SHARED2
        res['joint_4131_1643'] = JOINT_4131_1643
        print(f"grads done ({time.time() - T0:.0f}s)", flush=True)
        # ---------- CE arms ----------
        arms = [('NAT', None, None),
                ('KO16', top16g, None),
                ('ZERO', top16g, rows(0 * mi)),
                ('MI@1', top16g, rows(1.0 * mi)),
                ('TOP32', top16g, rows(1.0 * mi)),
                ('SPEC8', top16g, rows(1.0 * mi)),
                ('RAND8', top16g, rows(1.0 * mi)),
                ('SPEC8_1643', top16g, rows(1.0 * mi)),
                ('SPEC8_12551', top16g, rows(1.0 * mi)),
                ('SHARED2', top16g, rows(1.0 * mi)),
                ('JOINT_4131_1643', top16g, rows(1.0 * mi)),
                ('RAND8_b', top16g, rows(1.0 * mi))]
        fz_map = {'TOP32': top32, 'SPEC8': spec8, 'RAND8': rand8,
                  'SPEC8_1643': b8_1643, 'SPEC8_12551': b8_12551,
                  'SHARED2': SHARED2, 'JOINT_4131_1643': JOINT_4131_1643,
                  'RAND8_b': rand8_b}
        res['d'] = {}
        for name, kidx, orows in arms:
            fz = fz_map.get(name)
            fz_layer = AMP_LAYER if fz is not None else None
            loss = core4(gm, neutral, KO_LAYER, kidx, 36, orows,
                         fz_layer=fz_layer, fz_group=fz)
            res[name] = loss
            print(f'A {name}: {loss:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        nat0 = res['NAT']
        res['d'] = {a: round(res[a] - nat0, 4) for a, *_ in arms}
        mir = res['d']['MI@1']
        watch = [a for a, *_ in arms
                 if a not in ('NAT', 'KO16', 'ZERO', 'MI@1')]
        res['eff'] = {a: round(res['d'][a] - mir, 4) for a in watch}
        # ---------- captures ----------
        cap_names = ['SPEC8', 'SPEC8_1643', 'SPEC8_12551', 'SHARED2',
                     'JOINT_4131_1643']
        caps = {}
        for nm in cap_names:
            caps[nm] = core4(gm, neutral, KO_LAYER, top16g, 36,
                             rows(1.0 * mi), fz_layer=AMP_LAYER,
                             fz_group=fz_map[nm], capture=True)
        dmi = caps_mi - hh_nat0
        dhh_base = {str(u): round(float(
            np.linalg.norm(dmi[:, u], axis=0).mean()), 2) for u in GAIN3}
        res['dhh_base'] = dhh_base
        shr = {}
        for nm in cap_names:
            dn = caps[nm] - hh_nat0
            shr[nm] = {}
            for u in GAIN3:
                base = dhh_base[str(u)]
                cur = float(np.linalg.norm(dn[:, u], axis=0).mean())
                shr[nm][str(u)] = round(1 - cur / base, 4)
        res['shr'] = shr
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
        res['g_m0'] = dict(
            ok=(abs(res['eff']['TOP32'] - ANCH_TOP32_EFF) <= 0.02
                and abs(res['eff']['SPEC8'] - ANCH_SPEC8_EFF) <= 0.02
                and abs(res['eff']['RAND8']) < 0.1))
        if not res['g_m0']['ok']:
            fails.append('G-M0')
        res['g_r0'] = dict(
            dshr_4131=res['shr']['SPEC8']['4131'],
            ok=bool(abs(res['shr']['SPEC8']['4131'] - ANCH_DSHR_4131)
                    <= 0.02))
        if not res['g_r0']['ok']:
            fails.append('G-R0')
        # G-S1 symmetry closure (branch judgement)
        sh = res['shr']
        own = dict(s1643=sh['SPEC8_1643']['1643'],
                   s12551=sh['SPEC8_12551']['12551'])
        cross = dict(
            s4131_at_1643=sh['SPEC8_1643']['4131'],
            s4131_at_12551=sh['SPEC8_12551']['4131'],
            s1643_at_12551=sh['SPEC8_12551']['1643'],
            s12551_at_1643=sh['SPEC8_1643']['12551'])
        sym_ok = (own['s1643'] >= 0.08 and own['s12551'] >= 0.08
                  and all(abs(v) <= 0.05 for v in cross.values()))
        res['g_s1'] = dict(own=own, cross=cross, branch=(
            'three_bundle_independent' if sym_ok else
            'bundle_coupling' if all(v >= 0.08
                                     for v in own.values()) else
            'weak_own_bundle'))
        if not sym_ok:
            fails.append('G-S1')
        # G-S2 additivity (branch record)
        e_spec = abs(res['eff']['SPEC8'])
        e_1643 = abs(res['eff']['SPEC8_1643'])
        e_joint = abs(res['eff']['JOINT_4131_1643'])
        denom = e_spec + e_1643
        r_ce = e_joint / denom if denom > 1e-9 else None
        b4131 = res['dhh_base']['4131']
        r_spec = (b4131 - float(np.linalg.norm(
            (caps['SPEC8'] - hh_nat0)[:, 4131], axis=0).mean()))
        r_1643 = (b4131 - float(np.linalg.norm(
            (caps['SPEC8_1643'] - hh_nat0)[:, 4131], axis=0).mean()))
        r_joint = (b4131 - float(np.linalg.norm(
            (caps['JOINT_4131_1643'] - hh_nat0)[:, 4131], axis=0).mean()))
        d_denom = r_spec + r_1643
        r_dhh = r_joint / d_denom if d_denom > 1e-9 else None
        res['g_s2'] = dict(r_ce=round(r_ce, 3) if r_ce is not None
                           else None,
                           r_dhh=round(r_dhh, 3) if r_dhh is not None
                           else None,
                           branch=('synergy' if (r_ce or 0) >= 1.5 else
                                   'redundancy' if (r_ce or 0) < 0.5
                                   else 'additive'))
        if abs(res['eff']['RAND8_b']) >= 0.1:
            fails.append('G-CTRL')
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
    # 1) bundle set arithmetic: union 8+8-2=14, shared2 inside spec8
    s8 = set(FRZ_PER8['4131'])
    b16 = set(FRZ_PER8['1643'])
    b12 = set(FRZ_PER8['12551'])
    assert SHARED2 == sorted(s8 & b16) == [4112, 5878]
    assert SHARED2[0] in s8 and set(SHARED2) <= s8
    assert len(s8 | b16) == 14 and len(JOINT_4131_1643) == 14
    assert len(s8 & b12) == 0 and len(b16 & b12) == 0
    # 2) shr/dshr arithmetic (3997 frozen values)
    base, cur = 5595.58, 4940.20
    assert abs(round(1 - cur / base, 4) - 0.1171) < 5e-4
    # 3) pos0-row zero regression (3985)
    a = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    c = a.copy()
    p0r, p0c = np.array([0]), np.array([1])
    uidx = np.array([2, 3])
    c[p0r[:, None], p0c[:, None], uidx[None, :]] = 0
    assert (c[0, 1, [2, 3]] == 0).all()
    assert (c[0, 0] == a[0, 0]).all()
    assert (c[1] == a[1]).all()
    # 4) rng stream determinism + exclusion
    r = rand_units(4, {0, 1, 2}, 16, 5)
    assert r == rand_units(4, {0, 1, 2}, 16, 5)
    assert not (set(r) & {0, 1, 2}) and len(set(r)) == 4
    rb = rand_units(4, set(range(8)), 16, 6)
    assert not (set(rb) & set(range(8))) and len(set(rb)) == 4
    # 5) cross-coupling shr sign arithmetic
    assert abs(round(1 - 0.95 * 929.73 / 929.73, 4) - 0.05) < 1e-9
    # 6) frozen constants
    assert GAIN3 == [4131, 1643, 12551]
    assert 12551 in OPEN5 and OPEN5 == [7361, 13637, 11864, 722, 12551]
    assert ANCH_DSHR_4131 == 0.1171
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
