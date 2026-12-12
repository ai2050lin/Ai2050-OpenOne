"""P3996 / D28: shr-k sweep on L37-MLP gradient top-k (k=32/64/128/256)
-> concentration vs long-tail form of harm relay; + THEORY v4.2 fixed
in same phase (zero-forward part, written after main).
Protocols reused verbatim from p3992 (core4, grad37_mlp, frozen rng)."""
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

OUT = Path('tests/gpt5/result/p3996_d28_shrk_v42')
GLM_ENGINE_SHA = ('85668be7527cf70de07027ae624e45009409cd5986bc716d5f2'
                  '679f99553045b')
PREREG_SHA = '7aa348800798a6f9'
GAIN3 = [4131, 1643, 12551]
AMP_LAYER = 37
HH_LAYER = 38
KO_LAYER = 4
HEAD_DIM = 128
ANCH_KO = -0.1078
ANCH_MIR = 1.7942
ANCH_TOP16_D = -0.272
ANCH_TOP16_SHR = 0.1151
ANCH_DHH_SHR4131 = 0.138
SEED = 20261212
KS = [32, 64, 128, 256]
T0 = 0.0


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(a):
    return [np.asarray(x) for x in a]


def rand_units(k, top_set, inter, stream):
    """Frozen rule: default_rng(SEED + stream); permutation of the pool
    excluding top_set; first k."""
    rng = np.random.default_rng(SEED + stream)
    pool = [u for u in range(inter) if u not in top_set]
    perm = rng.permutation(len(pool))
    return sorted(pool[int(i)] for i in perm[:k])


def core4(model, prompts, ko_layer, ko_idx, off_layer, off_rows,
          fz_layer=None, fz_group=None, capture=False):
    """CE protocol; fz_group = unit list zeroed at fz_layer pos0 rows.
    Same as p3992 (no head_cut needed here)."""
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


def grad37_mlp(model, prompts, ko_idx, off_rows, hh38_nat, batch=8):
    """Same as p3992: gradient of ||dhh38[GAIN3]||^2 wrt hh@37 pos0."""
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
        nat = t.as_tensor(hh38_nat[chunk][:, GAIN3],
                          dtype=hh38.dtype, device=hh38.device)
        loss = ((hh38[:, GAIN3] - nat) ** 2).sum()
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
    sha_p = sha256('research/glm5/docs/P3996_D28_SHRK_V42_PREREG_v1.md')
    res['frozen'] = dict(script=sha256(__file__)[:16], glm=sha_glm[:16],
                         prereg=sha_p[:16])
    assert sha_glm == GLM_ENGINE_SHA, 'GLM engine drift'
    assert sha_p[:16] == PREREG_SHA, 'prereg drift'
    assert KS == [32, 64, 128, 256]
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
        g37 = grad37_mlp(gm, neutral, top16g, rows(1.0 * mi),
                         hh38_nat=caps_mi)
        score = np.abs(g37).mean(axis=0)
        top256 = [int(u) for u in np.argsort(-score)[:256]]
        res['top256_head'] = top256[:8]
        print(f"grad37 done ({time.time() - T0:.0f}s)", flush=True)
        # ---------- CE arms ----------
        arms = [('NAT', None, None),
                ('KO16', top16g, None),
                ('ZERO', top16g, rows(0 * mi)),
                ('MI@1', top16g, rows(1.0 * mi)),
                ('TOP16', top16g, rows(1.0 * mi))]
        for k in KS:
            arms.append((f'K{k}', top16g, rows(1.0 * mi)))
        arms.append(('RAND256', top16g, rows(1.0 * mi)))
        res['d'] = {}
        for name, kidx, orows in arms:
            fz, grp = None, None
            if name == 'TOP16':
                fz, grp = AMP_LAYER, top256[:16]
            elif name[0] == 'K' and name[1:].isdigit():
                fz, grp = AMP_LAYER, top256[:int(name[1:])]
            elif name == 'RAND256':
                fz, grp = AMP_LAYER, rand_units(256, set(top256),
                                                inter, 1)
            loss = core4(gm, neutral, KO_LAYER, kidx, 36, orows,
                         fz_layer=fz, fz_group=grp)
            res[name] = loss
            print(f'A {name}: {loss:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        nat0 = res['NAT']
        res['d'] = {a: round(res[a] - nat0, 4) for a, *_ in arms}
        mir = res['d']['MI@1']
        res['eff'] = {a: round(res['d'][a] - mir, 4)
                      for a in ('TOP16', 'RAND256')}
        res['eff_k'] = {f'K{k}': round(res['d'][f'K{k}'] - mir, 4)
                        for k in KS}
        # ---------- captures: shr-k ----------
        shr = {}
        for name, grp in [('TOP16', top256[:16]),
                          ('K32', top256[:32]), ('K64', top256[:64]),
                          ('K128', top256[:128]), ('K256', top256)]:
            cap = core4(gm, neutral, KO_LAYER, top16g, 36,
                        rows(1.0 * mi), fz_layer=AMP_LAYER,
                        fz_group=grp, capture=True)
            d = cap - hh_nat0
            m4131 = float(np.linalg.norm(d[:, 4131], axis=0).mean())
            m = float(np.mean([float(np.linalg.norm(d[:, u], axis=0)
                                      .mean()) for u in GAIN3]))
            shr[name] = dict(m_g3=round(m, 2),
                             m_4131=round(m4131, 2))
        cap_mi = caps_mi - hh_nat0
        m_mi = float(np.mean([float(np.linalg.norm(cap_mi[:, u], axis=0)
                                    .mean()) for u in GAIN3]))
        m4131_mi = float(np.linalg.norm(cap_mi[:, 4131],
                                        axis=0).mean())
        res['dhh_mean'] = {'MI': round(m_mi, 2),
                           'MI_4131': round(m4131_mi, 2), **shr}
        res['shr_k'] = {k: round(1 - v['m_g3'] / m_mi, 4)
                        for k, v in shr.items()}
        res['shr4131_top16'] = round(
            1 - shr['TOP16']['m_4131'] / m4131_mi, 4)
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
        # G-L1: TOP16 replication via CE eff + dhh4131 shrink (3992)
        res['g_l1'] = dict(
            eff_top16=res['eff']['TOP16'],
            shr4131_top16=res['shr4131_top16'],
            ok=bool(abs(res['eff']['TOP16'] - ANCH_TOP16_D) <= 0.02
                    and abs(res['shr4131_top16']
                            - ANCH_DHH_SHR4131) <= 0.03))
        if not res['g_l1']['ok']:
            fails.append('G-L1')
        shr256 = res['shr_k']['K256']
        res['g_l2'] = dict(
            shr_k=res['shr_k'],
            branch=('concentrated' if shr256 >= 0.5 else
                    'long_tail' if shr256 < 0.3 else 'transition'))
        rand_d = res['d']['RAND256'] - res['d']['MI@1']
        res['rand256_eff'] = round(rand_d, 4)
        if abs(res['eff']['RAND256']) >= 0.1:
            fails.append('G-L2-ctrl')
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
    # 1) top-k truncation keeps order
    score = np.array([5.0, 1.0, 4.0, 2.0, 3.0])
    order = [int(u) for u in np.argsort(-score)]
    assert order[:2] == [0, 2] and order[:4] == [0, 2, 4, 3]
    # 2) pos0-row zero regression (3985)
    a = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    c = a.copy()
    p0r, p0c = np.array([0]), np.array([1])
    uidx = np.array([2, 3])
    c[p0r[:, None], p0c[:, None], uidx[None, :]] = 0
    assert (c[0, 1, [2, 3]] == 0).all()
    assert (c[0, 0] == a[0, 0]).all()
    assert (c[1] == a[1]).all()
    # 3) rng stream determinism, excludes top
    r1 = rand_units(4, {0, 1}, 16, 1)
    assert r1 == rand_units(4, {0, 1}, 16, 1)
    assert not (set(r1) & {0, 1}) and len(set(r1)) == 4
    # 4) shr arithmetic + curve shape classification
    assert abs((1 - 40.0 / 100.0) - 0.6) < 1e-9
    assert ('concentrated' if 0.6 >= 0.5 else 'x') == 'concentrated'
    assert ('long_tail' if 0.2 < 0.3 else 'x') == 'long_tail'
    assert KS == [32, 64, 128, 256]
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
