"""P3988 / D25: #4131 parameter-level endpoint + relation between
attention compensation and GAIN3 harm channel.

Arms (KO16+MI@1): NAT/KO16/ZERO/MI@1 anchors, FGAIN (repro 0.5476),
FGAIN_CUT5 (FGAIN + top5 compensatory heads cut@L37 pos0),
FGAIN_CUTR5 (FGAIN + 5 smallest-effect heads, prereg-fixed),
CUT5_MI. Captures: hh@38 pos0 under NAT/MI/FGAIN/FGAIN_CUT5.
Gates: G-A anchors; G-I1 |d_FGC5-d_FGAIN| >= 0.05 -> independent
channel else downstream cascade; G-I2 |d_FGCR5-d_FGAIN| < delta and
< 0.03. Part B: gate/up row 4131 head-block norm profile (descriptive).
Head lists frozen from p3987 report (do not edit).
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3954_s3_bias_register import NEUTRAL, energy_order       # noqa: E402
import p6x_mlp_carrier as p6x                                  # noqa: E402
from p3964_d4_dose_hetero import pos0_states3                  # noqa: E402

OUT = Path('tests/gpt5/result/p3988_d25_gain3_head_relation')
GLM_ENGINE_SHA = ('85668be7527cf70de07027ae624e45009409cd5986bc716d5f2'
                  '679f99553045b')
PREREG_SHA = '1a6df8ab4a2caaa2'
GAIN3 = [4131, 1643, 12551]
OPEN5 = [7361, 13637, 11864, 722, 12551]
TOP5_HEADS = [14, 4, 8, 5, 21]
RAND5_HEADS = [25, 17, 31, 23, 29]
AMP_LAYER = 37
HH_LAYER = 38
KO_LAYER = 4
HEAD_DIM = 128
ANCH_KO = -0.1078
ANCH_MIR = 1.7942
ANCH_FGAIN_D = 0.5476
ANCH_FGAIN_RATE = 0.6948
T0 = 0.0


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(a):
    return [np.asarray(x) for x in a]


def core4(model, prompts, ko_layer, ko_idx, off_layer, off_rows,
          fz_layer=None, fz_groups=None, head_cut=None, capture=False):
    """CE protocol; head_cut = (layer, [heads]) pos0-row pre-o_proj cut;
    fz_groups multi-group pos0-row clamp/zero at fz_layer."""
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
            groups = [(np.asarray(u),
                       None if v is None else
                       np.stack([v[ci] for ci in chunk]))
                      for u, v in (fz_groups or [])]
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
                            sl = slice(h * HEAD_DIM, (h + 1) * HEAD_DIM)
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
                        for u, vals in groups:
                            uidx = t.as_tensor(u, device=hh.device)
                            if vals is None:
                                hh[p0r[:, None], p0c[:, None],
                                   uidx[None, :]] = 0
                            else:
                                fv = t.as_tensor(
                                    vals, dtype=hh.dtype,
                                    device=hh.device)
                                hh[p0r[:, None], p0c[:, None],
                                   uidx[None, :]] = fv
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
        return cap
    return round(tot_ce / max(tot_tok, 1), 4)


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    res = dict(mode='smoke' if smoke else 'main', n_mat=len(neutral),
               t_start=time.strftime('%Y-%m-%d %H:%M:%S'))
    sha_glm = sha256('tests/glm5/kv_bf_glm9.py')
    sha_p = sha256('research/glm5/docs/P3988_D25_GAIN3_HEAD_RELATION_'
                   'PREREG_v1.md')
    res['frozen'] = dict(script=sha256(__file__)[:16], glm=sha_glm[:16],
                         prereg=sha_p[:16])
    assert sha_glm == GLM_ENGINE_SHA, 'GLM engine drift'
    assert sha_p[:16] == PREREG_SHA, 'prereg drift'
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
        rest = [u for u in range(inter) if u not in GAIN3]
        FG = [(GAIN3, hh_nat0[:, GAIN3])]
        arms = [
            ('NAT', None, None, None, None),
            ('KO16', top16g, None, None, None),
            ('ZERO', top16g, rows(0 * mi), None, None),
            ('MI@1', top16g, rows(1.0 * mi), None, None),
            ('FGAIN', top16g, rows(1.0 * mi), (HH_LAYER, FG), None),
            ('FGAIN_CUT5', top16g, rows(1.0 * mi), (HH_LAYER, FG),
             (AMP_LAYER, TOP5_HEADS)),
            ('FGAIN_CUTR5', top16g, rows(1.0 * mi), (HH_LAYER, FG),
             (AMP_LAYER, RAND5_HEADS)),
            ('CUT5_MI', top16g, rows(1.0 * mi), None,
             (AMP_LAYER, TOP5_HEADS)),
        ]
        res['d'] = {}
        for name, kidx, orows, fz, hc in arms:
            loss = core4(gm, neutral, KO_LAYER, kidx, 36, orows,
                         fz_layer=fz[0] if fz else None,
                         fz_groups=fz[1] if fz else None,
                         head_cut=hc)
            res[name] = loss
            res['d'][name] = round(loss - res.get('NAT', loss), 4)
            print(f'A {name}: d={res["d"][name]:+.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        nat0 = res['NAT']
        res['d'] = {a: round(res[a] - nat0, 4) for a, *_ in arms}
        mir = res['d']['MI@1']
        res['rate'] = {a: round((mir - res['d'][a]) / mir, 4)
                       for a in ('FGAIN', 'FGAIN_CUT5', 'FGAIN_CUTR5',
                                 'CUT5_MI')}
        # ---------- captures ----------
        caps = {}
        caps['MI'] = core4(gm, neutral, KO_LAYER, top16g, 36,
                           rows(1.0 * mi), capture=True)
        caps['FGAIN'] = core4(gm, neutral, KO_LAYER, top16g, 36,
                              rows(1.0 * mi), fz_layer=HH_LAYER,
                              fz_groups=FG, capture=True)
        caps['FGAIN_CUT5'] = core4(gm, neutral, KO_LAYER, top16g, 36,
                                   rows(1.0 * mi), fz_layer=HH_LAYER,
                                   fz_groups=FG, capture=True,
                                   head_cut=(AMP_LAYER, TOP5_HEADS))
        d = {k: caps[k] - hh_nat0 for k in caps}
        res['dhh_gain3'] = {k: {str(u): round(
            float(np.linalg.norm(d[k][:, u], axis=0).mean()), 2)
            for u in GAIN3} for k in caps}
        print(f"captures done ({time.time() - T0:.0f}s)", flush=True)
        # ---------- part B: weight profiles ----------
        with gm.block(HH_LAYER) as layer:
            W = layer.mlp.gate_up_proj.weight.detach().float() \
                .cpu().numpy()
        prof = {}
        for u in sorted(set(GAIN3 + [7361, 13637, 11864, 722])):
            wg = W[u]
            wu = W[inter + u]
            prof[str(u)] = dict(
                wg_norm=round(float(np.linalg.norm(wg)), 2),
                wu_norm=round(float(np.linalg.norm(wu)), 2),
                wg_head_top=[int(h) for h in np.argsort(
                    -np.linalg.norm(
                        wg.reshape(32, HEAD_DIM), axis=1))[:5]],
                wu_head_top=[int(h) for h in np.argsort(
                    -np.linalg.norm(
                        wu.reshape(32, HEAD_DIM), axis=1))[:5]])
        res['w_profiles'] = prof
        print(f'weights done ({time.time() - T0:.0f}s)', flush=True)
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
                and abs(res['d']['FGAIN'] - ANCH_FGAIN_D) <= 0.05
                and abs(res['rate']['FGAIN'] - ANCH_FGAIN_RATE) <= 0.03))
        if not res['anchor']['ok']:
            fails.append('G-A')
        delta = abs(res['d']['FGAIN_CUT5'] - res['d']['FGAIN'])
        res['g_i1'] = dict(delta=round(delta, 4),
                           independent=bool(delta >= 0.05),
                           ok=bool(delta < 0.05))
        # G-I1 ok when cascade (delta < 0.05); independent branch is a
        # finding, not a failure: verdict reports branch explicitly.
        r5 = abs(res['d']['FGAIN_CUTR5'] - res['d']['FGAIN'])
        res['g_i2'] = dict(delta_r5=round(r5, 4),
                           ok=bool(r5 < delta and r5 < 0.03))
        if not res['g_i2']['ok']:
            fails.append('G-I2')
        if not res['g_i1']['ok']:
            pass  # branch outcome, recorded not failed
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
    # head_cut slice touches only given head blocks of pos0 rows
    a = np.arange(96, dtype=np.float64).reshape(2, 3, 16)  # 4 heads x 4
    b = a.copy()
    b[np.array([[0]]), np.array([[0]]), slice(4, 8)] = 0      # head1
    b[np.array([[0]]), np.array([[0]]), slice(12, 16)] = 0    # head3
    assert (b[0, 0, 0:4] == a[0, 0, 0:4]).all()
    assert (b[0, 0, 4:8] == 0).all()
    assert (b[0, 0, 8:12] == a[0, 0, 8:12]).all()
    assert (b[0, 0, 12:] == 0).all()
    assert (b[1] == a[1]).all()
    # fused gate_up row mapping: row u = gate, row inter+u = up
    inter, hidden = 8, 16
    W = np.arange(inter * 2 * hidden, dtype=np.float64).reshape(
        inter * 2, hidden)
    assert (W[3] == W[:inter][3]).all()      # gate row
    assert (W[inter + 3] == W[inter:][3]).all()  # up row
    # delta arithmetic
    assert abs(abs(0.5476 - 0.3176) - 0.23) < 1e-9
    assert sorted(TOP5_HEADS) == sorted([14, 4, 8, 5, 21])
    assert sorted(RAND5_HEADS) == sorted([25, 17, 31, 23, 29])
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
