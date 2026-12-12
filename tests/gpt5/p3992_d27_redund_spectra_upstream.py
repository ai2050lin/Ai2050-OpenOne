"""P3992 / D27: head redundancy spectra (random 4-head subsets vs top5)
+ L37-MLP -> L38 GAIN3 upstream localization (grad37 leaf + top16 cut).
Protocols reused verbatim from p3985 (grad leaf), p3987 (head cut),
p3988 (core4 clamp/capture)."""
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

OUT = Path('tests/gpt5/result/p3992_d27_redund_spectra_upstream')
GLM_ENGINE_SHA = ('85668be7527cf70de07027ae624e45009409cd5986bc716d5f2'
                  '679f99553045b')
PREREG_SHA = '06e4d439f6eeed33'
GAIN3 = [4131, 1643, 12551]
TOP5_HEADS = [14, 4, 8, 5, 21]
AMP_LAYER = 37
HH_LAYER = 38
KO_LAYER = 4
HEAD_DIM = 128
ANCH_KO = -0.1078
ANCH_MIR = 1.7942
ANCH_H14_EFF = 0.0592
ANCH_TOP5_EFF = 0.1828
SEED = 20261212
T0 = 0.0


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(a):
    return [np.asarray(x) for x in a]


def rand4_subsets(k=12):
    """Frozen rule: default_rng(SEED); per subset, permutation(32)[:4]."""
    rng = np.random.default_rng(SEED)
    return [sorted(int(h) for h in rng.permutation(32)[:4])
            for _ in range(k)]


RAND4 = rand4_subsets()


def rand16_upstream(top16, inter):
    """Frozen rule: same rng stream advanced; sample from remaining
    units until 16 collected (no replacement, excludes top16)."""
    rng = np.random.default_rng(SEED + 1)
    pool = [u for u in range(inter) if u not in set(top16)]
    perm = rng.permutation(len(pool))
    return sorted(pool[int(i)] for i in perm[:16])


def core4(model, prompts, ko_layer, ko_idx, off_layer, off_rows,
          fz_layer=None, fz_groups=None, head_cut=None, capture=False):
    """CE protocol; head_cut=(layer,[heads]) pos0-row pre-o_proj cut;
    fz_groups pos0-row zero/clamp at fz_layer. Same as p3988."""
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
            groups = [(np.asarray(u), None) for u in (fz_groups or [])]
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(len(model.decoder.layers)):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    if head_cut is not None and b == head_cut[0]:
                        z = z.clone()
                        for h in head_cut[1]:
                            sl = slice(h * HEAD_DIM,
                                       (h + 1) * HEAD_DIM)
                            z[p0r, p0c, sl] = 0
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    if b == ko_layer and ko_idx is not None:
                        hh = hh.clone()
                        kidx = t.as_tensor(np.asarray(ko_idx),
                                           device=hh.device)
                        hh[:, :, kidx] = 0
                    if b == fz_layer and groups:
                        hh = hh.clone()
                        for u, _ in groups:
                            uidx = t.as_tensor(u, device=hh.device)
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
    """CE-free gradient of ||dhh38[GAIN3]||^2 wrt hh@37 pos0 rows under
    MI@1. L<=37 attention domain no_grad; hh@37 detached leaf; L38 run
    with grad. Returns g (n, inter) float64."""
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
    sha_p = sha256('research/glm5/docs/P3992_D27_REDUND_SPECTRA_'
                   'UPSTREAM_PREREG_v1.md')
    res['frozen'] = dict(script=sha256(__file__)[:16], glm=sha_glm[:16],
                         prereg=sha_p[:16])
    assert sha_glm == GLM_ENGINE_SHA, 'GLM engine drift'
    assert sha_p[:16] == PREREG_SHA, 'prereg drift'
    assert len(RAND4) == 12 and all(len(s) == 4 for s in RAND4)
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
        # ---------- gradient: L37 hh -> dhh38[GAIN3] ----------
        caps_mi_g = core4(gm, neutral, KO_LAYER, top16g, 36,
                          rows(1.0 * mi), capture=True)
        g37 = grad37_mlp(gm, neutral, top16g, rows(1.0 * mi),
                         hh38_nat=caps_mi_g)
        score = np.abs(g37).mean(axis=0)
        top16_37 = [int(u) for u in np.argsort(-score)[:16]]
        res['top16_37'] = top16_37
        res['g37_top_vals'] = {str(u): round(float(score[u]), 2)
                               for u in top16_37[:5]}
        rand16u = rand16_upstream(set(top16_37), inter)
        res['rand16u'] = rand16u
        print(f"grad37 done ({time.time() - T0:.0f}s)", flush=True)
        # ---------- CE arms ----------
        arms = [('NAT', None, None, None),
                ('KO16', top16g, None, None),
                ('ZERO', top16g, rows(0 * mi), None),
                ('MI@1', top16g, rows(1.0 * mi), None),
                ('H14_MI', top16g, rows(1.0 * mi), (AMP_LAYER, [14])),
                ('TOP5_MI', top16g, rows(1.0 * mi),
                 (AMP_LAYER, TOP5_HEADS))]
        for k, sub in enumerate(RAND4):
            arms.append((f'R4_{k:02d}', top16g, rows(1.0 * mi),
                         (AMP_LAYER, sub)))
        arms.append(('CUT37M16_MI', top16g, rows(1.0 * mi), None))
        arms.append(('RAND37M16_MI', top16g, rows(1.0 * mi), None))
        res['d'] = {}
        for name, kidx, orows, hc in arms:
            fz = None
            if name in ('CUT37M16_MI',):
                fz = AMP_LAYER
                loss = core4(gm, neutral, KO_LAYER, kidx, 36, orows,
                             fz_layer=fz, fz_groups=[top16_37],
                             head_cut=hc)
            elif name in ('RAND37M16_MI',):
                loss = core4(gm, neutral, KO_LAYER, kidx, 36, orows,
                             fz_layer=AMP_LAYER, fz_groups=[rand16u],
                             head_cut=hc)
            else:
                loss = core4(gm, neutral, KO_LAYER, kidx, 36, orows,
                             head_cut=hc)
            res[name] = loss
            print(f'A {name}: {loss:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        nat0 = res['NAT']
        res['d'] = {a: round(res[a] - nat0, 4)
                    for a, *_ in arms}
        mir = res['d']['MI@1']
        res['eff'] = {a: round(res['d'][a] - mir, 4)
                      for a in ('H14_MI', 'TOP5_MI', 'CUT37M16_MI',
                                'RAND37M16_MI')}
        r4eff = [round(res['d'][f'R4_{k:02d}'] - mir, 4)
                 for k in range(12)]
        res['r4_eff'] = r4eff
        # ---------- captures: dhh GAIN3 ----------
        caps = {}
        caps['MI'] = caps_mi_g
        caps['CUT37M16'] = core4(gm, neutral, KO_LAYER, top16g, 36,
                                 rows(1.0 * mi), fz_layer=AMP_LAYER,
                                 fz_groups=[top16_37], capture=True)
        caps['RAND37M16'] = core4(gm, neutral, KO_LAYER, top16g, 36,
                                  rows(1.0 * mi), fz_layer=AMP_LAYER,
                                  fz_groups=[rand16u], capture=True)
        d = {k: caps[k] - hh_nat0 for k in caps}
        res['dhh_gain3'] = {k: {str(u): round(
            float(np.linalg.norm(d[k][:, u], axis=0).mean()), 2)
            for u in GAIN3} for k in caps}
        m3 = {k: float(np.mean([res['dhh_gain3'][k][str(u)]
                                for u in GAIN3])) for k in caps}
        res['shr'] = {
            'CUT37M16': round(1 - m3['CUT37M16'] / m3['MI'], 4),
            'RAND37M16': round(1 - m3['RAND37M16'] / m3['MI'], 4)}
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
                and abs(res['d']['ZERO'] - res['d']['KO16']) <= 0.02
                and abs(res['eff']['H14_MI'] - ANCH_H14_EFF) <= 0.002
                and abs(res['eff']['TOP5_MI'] - ANCH_TOP5_EFF) <= 0.02))
        if not res['anchor']['ok']:
            fails.append('G-A')
        eff_t5 = res['eff']['TOP5_MI']
        ratio = float(np.mean([e / eff_t5 for e in res['r4_eff']
                               if e > 0])) if eff_t5 > 0 else None
        res['g_k1'] = dict(ratio=round(ratio, 4) if ratio else None,
                           branch=('redundant_strong'
                                   if ratio >= 0.5 else
                                   'top5_specific'
                                   if ratio < 0.25 else
                                   'moderate_skew'))
        shr_c = res['shr']['CUT37M16']
        shr_r = res['shr']['RAND37M16']
        res['g_k2'] = dict(
            shr_cut=shr_c, shr_rand=shr_r,
            specificity_ok=bool(shr_c - shr_r >= 0.15),
            branch=('upstream_concentrated' if shr_c >= 0.5 else
                    'upstream_distributed' if shr_c < 0.3 else
                    'transition'))
        if not res['g_k2']['specificity_ok']:
            fails.append('G-K2')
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
    # 1) head_cut slice toy (4 heads x 4 dims)
    a = np.arange(96, dtype=np.float64).reshape(2, 3, 16)
    b = a.copy()
    b[np.array([[0]]), np.array([[0]]), slice(4, 8)] = 0
    b[np.array([[0]]), np.array([[0]]), slice(12, 16)] = 0
    assert (b[0, 0, 0:4] == a[0, 0, 0:4]).all()
    assert (b[0, 0, 4:8] == 0).all()
    assert (b[1] == a[1]).all()
    # 2) L37 fz zero touches pos0 rows only (3985 regression)
    c = a.copy()
    p0r = np.array([0])
    p0c = np.array([1])
    uidx = np.array([2, 5])
    c[p0r[:, None], p0c[:, None], uidx[None, :]] = 0
    assert (c[0, 1, [2, 5]] == 0).all()
    assert (c[0, 0] == a[0, 0]).all()
    assert (c[1] == a[1]).all()
    # 3) rng subsets deterministic, 4 distinct heads in [0,32)
    s = rand4_subsets()
    assert s == rand4_subsets()
    assert all(len(set(x)) == 4 and all(0 <= h < 32 for h in x)
               for x in s)
    # 4) rand16 upstream excludes top16 and is deterministic
    t16 = list(range(16))
    r = rand16_upstream(set(t16), 64)
    assert r == rand16_upstream(set(t16), 64)
    assert not (set(r) & set(t16)) and len(set(r)) == 16
    # 5) shr arithmetic
    assert abs((1 - 40.0 / 100.0) - 0.6) < 1e-9
    # 6) frozen constants
    assert TOP5_HEADS == [14, 4, 8, 5, 21]
    assert GAIN3 == [4131, 1643, 12551]
    assert SEED == 20261212
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
