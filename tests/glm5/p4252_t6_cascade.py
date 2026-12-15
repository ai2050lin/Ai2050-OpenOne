"""P4252: T6 compensation cascade closure - MLP-domain cascade attribution
+ joint sufficiency of both compensation domains (MLP COMP4 + attention
top5 heads).

Arms: 8 anchor arms (P3988 frozen values) + 6 new arms (FC4/FC5P3/joint/
cascade/full/FC1) + 4 captures. Gates per PREREG_v1.md: G-A anchors,
G-C1 MLP comp exists, G-C2 MLP cascade, G-C3 cascade completeness,
G-C4 redundancy quant, G-C5 MLP distribution.
Discipline: collect -> save raw -> verdict -> save report (P4239 rule).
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

OUT = Path('tests/glm5/result/p4252_t6_cascade')
GLM_ENGINE_SHA = ('85668be7527cf70de07027ae624e45009409cd5986bc716d5f2'
                  '679f99553045b')
GAIN3 = [4131, 1643, 12551]
COMP4 = [7361, 13637, 11864, 722]
COMP5P3 = [7361, 62, 13637, 722, 1799]
TOP5_HEADS = [14, 4, 8, 5, 21]
RAND5_HEADS = [25, 17, 31, 23, 29]
AMP_LAYER = 37
HH_LAYER = 38
KO_LAYER = 4
HEAD_DIM = 128
# cross-process d-value anchors (P3988 main, core4 caliber)
ANCH = {'KO16': -0.1078, 'MI@1': 1.7942, 'FGAIN': 0.5475,
        'CUT5_MI': 1.9770, 'FGAIN_CUT5': 0.5440, 'FGAIN_CUTR5': 0.5486}
ANCH_FC5P3_D = 2.5560   # P3983 FOPEN (cross-protocol: tol 0.15)
TOL_D = 0.02
TOL_FC5P3 = 0.15
T0 = 0.0


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(a):
    return [np.asarray(x) for x in a]


def core4(model, prompts, ko_layer, ko_idx, off_layer, off_rows,
          fz_layer=None, fz_groups=None, head_cut=None, capture=False):
    """CE protocol verbatim from p3988 (pos0-row clamps/cuts)."""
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


def collect(gm, neutral, smoke):
    """Run all arms; return raw losses + captures (no verdict here)."""
    import p6c_isa_expanded as p6cA
    mat_iso = p6x.true_material(p6cA, gm, False)['iso']
    eo = energy_order(gm, mat_iso, 8833)
    top16g = [int(x) for x in eo[:16]]
    assert int(eo[0]) == 8833
    enc = [gm.tok.encode(s, add_special_tokens=False) for s in neutral]
    gnat = pos0_states3(gm, enc, len(gm.layers))
    gko = pos0_states3(gm, enc, len(gm.layers), ko_layer=KO_LAYER,
                       ko_idx=top16g)
    off36 = (gnat['out'][36] - gko['out'][36]).astype(np.float64)
    mi = -off36
    hh_nat0 = core4(gm, neutral, KO_LAYER, None, 36, None, capture=True)
    FG = [(GAIN3, hh_nat0[:, GAIN3])]
    FC4 = [(COMP4, hh_nat0[:, COMP4])]
    FC5P = [(COMP5P3, hh_nat0[:, COMP5P3])]
    FC1 = [([7361], hh_nat0[:, [7361]])]
    arms = [
        ('NAT', None, None, None, None),
        ('KO16', top16g, None, None, None),
        ('ZERO', top16g, rows(0 * mi), None, None),
        ('MI@1', top16g, rows(1.0 * mi), None, None),
        ('FGAIN', top16g, rows(1.0 * mi), (HH_LAYER, FG), None),
        ('CUT5_MI', top16g, rows(1.0 * mi), None,
         (AMP_LAYER, TOP5_HEADS)),
        ('FGAIN_CUT5', top16g, rows(1.0 * mi), (HH_LAYER, FG),
         (AMP_LAYER, TOP5_HEADS)),
        ('FGAIN_CUTR5', top16g, rows(1.0 * mi), (HH_LAYER, FG),
         (AMP_LAYER, RAND5_HEADS)),
        ('FC4_MI', top16g, rows(1.0 * mi), (HH_LAYER, FC4), None),
        ('FC5P3_MI', top16g, rows(1.0 * mi), (HH_LAYER, FC5P), None),
        ('FC4_CUT5_MI', top16g, rows(1.0 * mi), (HH_LAYER, FC4),
         (AMP_LAYER, TOP5_HEADS)),
        ('FGAIN_FC4', top16g, rows(1.0 * mi), (HH_LAYER, FG + FC4), None),
        ('FGAIN_FC4_CUT5', top16g, rows(1.0 * mi),
         (HH_LAYER, FG + FC4), (AMP_LAYER, TOP5_HEADS)),
        ('FC1_MI', top16g, rows(1.0 * mi), (HH_LAYER, FC1), None),
        ('MI_RERUN', top16g, rows(1.0 * mi), None, None),
    ]
    raw = {}
    for name, kidx, orows, fz, hc in arms:
        loss = core4(gm, neutral, KO_LAYER, kidx, 36, orows,
                     fz_layer=fz[0] if fz else None,
                     fz_groups=fz[1] if fz else None,
                     head_cut=hc)
        raw[name] = loss
        print(f'A {name}: CE={loss:.4f} ({time.time() - T0:.0f}s)',
              flush=True)
    caps = {}
    for name, fz, hc, inj in [
            ('MI', None, None, True),
            ('NAT', None, None, False),
            ('FC4_CUT5_MI', FC4, (AMP_LAYER, TOP5_HEADS), True),
            ('FGAIN_FC4_CUT5', FG + FC4, (AMP_LAYER, TOP5_HEADS), True)]:
        caps[name] = core4(gm, neutral, KO_LAYER,
                           None if not inj else top16g, 36,
                           rows(1.0 * mi) if inj else None,
                           fz_layer=HH_LAYER if fz else None,
                           fz_groups=fz, head_cut=hc, capture=True)
        print(f'C {name}: {caps[name].shape} '
              f'({time.time() - T0:.0f}s)', flush=True)
    meta = dict(inj_norm=round(float(np.linalg.norm(mi, axis=1).mean()), 1),
                top16g=top16g, n_mat=len(neutral), inter=int(hh_nat0.shape[1]))
    return raw, caps, meta


def verdict(raw, caps, meta):
    """Gates per PREREG v1 section 4. Assumes raw/caps already on disk."""
    d = {a: round(raw[a] - raw['NAT'], 4) for a in raw}
    rep = dict(anchors={}, gates={}, d=d, raw=raw, meta=meta)
    ok = True
    # G-A0 determinism
    g0 = float(abs(raw['MI@1'] - raw['MI_RERUN']))
    rep['anchors']['ga0_dev'] = g0
    ok &= (g0 == 0.0)
    # G-A anchors (cross-process tolerance; NAT free baseline)
    for k, v in ANCH.items():
        dev = abs(d[k] - v)
        rep['anchors'][k] = dict(d=d[k], anch=v, dev=round(dev, 4))
        ok &= (dev < TOL_D)
    dev5 = abs(d['FC5P3_MI'] - ANCH_FC5P3_D)
    rep['anchors']['FC5P3_MI'] = dict(d=d['FC5P3_MI'], anch=ANCH_FC5P3_D,
                                      dev=round(dev5, 4))
    ok &= (dev5 < TOL_FC5P3)
    # G-C1
    c1 = round(d['FC4_MI'] - d['MI@1'], 4)
    rep['gates']['gc1_comp4'] = c1
    g_c1 = bool(c1 >= 0.05)
    # G-C2 / G-C3
    c2 = round(abs(d['FGAIN_FC4'] - d['FGAIN']), 4)
    c3 = round(abs(d['FGAIN_FC4_CUT5'] - d['FGAIN']), 4)
    rep['gates']['gc2_delta'] = c2
    rep['gates']['gc3_delta'] = c3
    g_c2 = bool(c2 < 0.05)
    g_c3 = bool(c3 < 0.05)
    # G-C4 interaction
    comp_fc4 = d['FC4_MI'] - d['MI@1']
    comp_cut5 = d['CUT5_MI'] - d['MI@1']
    comp_joint = d['FC4_CUT5_MI'] - d['MI@1']
    inter = round(comp_joint - (comp_fc4 + comp_cut5), 4)
    rep['gates']['gc4_interaction'] = inter
    rep['gates']['comp'] = dict(fc4=round(comp_fc4, 4),
                                cut5=round(comp_cut5, 4),
                                joint=round(comp_joint, 4))
    # G-C5 distribution
    comp_fc1 = round(d['FC1_MI'] - d['MI@1'], 4)
    ratio = round(comp_fc1 / comp_fc4, 4) if abs(comp_fc4) > 1e-9 else None
    rep['gates']['gc5_fc1'] = dict(comp=comp_fc1, ratio=ratio)
    rep['ga_pass'] = bool(ok)
    rep['g_c1'] = g_c1
    rep['g_c2'] = g_c2
    rep['g_c3'] = g_c3
    if not ok:
        rep['verdict'] = 'ANCHOR_FAIL'
    elif g_c1 and g_c2 and g_c3:
        rep['verdict'] = 'T6_CLOSED_CASCADE_BOTH_DOMAINS'
    elif not g_c1 and g_c2 and g_c3:
        rep['verdict'] = ('T6_CLOSED_WITH_REFRAME_MLP_WIDEBAND')
    else:
        rep['verdict'] = 'T6_PARTIAL_STRENGTHENED'
    return rep


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    sha_glm = sha256('tests/glm5/kv_bf_glm9.py')
    assert sha_glm == GLM_ENGINE_SHA, 'GLM engine drift'
    from kv_bf_glm9 import Engine as GEngine
    gm = GEngine()
    stage = 'smoke' if smoke else 'main'
    try:
        raw, caps, meta = collect(gm, neutral, smoke)
    finally:
        del gm
        import torch
        torch.cuda.empty_cache()
    # save raw BEFORE verdict (P4239 discipline)
    np.savez_compressed(OUT / 'captures.npz', **caps)
    (OUT / f'raw_{stage}.json').write_text(
        json.dumps(dict(raw=raw, meta=meta), ensure_ascii=False, indent=1),
        encoding='utf-8')
    print('raw saved', flush=True)
    if smoke:
        print('smoke done (no verdict)', flush=True)
        return
    rep = verdict(raw, caps, meta)
    rep['frozen'] = dict(script=sha256(__file__)[:16], glm=sha_glm[:16])
    rep['t_end'] = time.strftime('%Y-%m-%d %H:%M:%S')
    (OUT / 'report_main.json').write_text(
        json.dumps(rep, ensure_ascii=False, indent=1), encoding='utf-8')
    print('VERDICT:', rep['verdict'], flush=True)
    print(json.dumps(rep['gates'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    arg = sys.argv[1] if len(sys.argv) > 1 else 'smoke'
    if arg == 'selftest':
        # pure-python checks
        assert sorted(GAIN3) == [1643, 4131, 12551]
        assert sorted(COMP4) == [722, 7361, 11864, 13637]
        assert not set(COMP4) & set(GAIN3), 'COMP4 must exclude GAIN3'
        assert sorted(COMP5P3) == [62, 722, 1799, 7361, 13637]
        assert sorted(TOP5_HEADS) == [4, 5, 8, 14, 21]
        # verdict math on toy numbers
        toy = dict(NAT=4.0, **{'MI@1': 5.8, 'MI_RERUN': 5.8}, KO16=3.9,
                   ZERO=3.9, FGAIN=4.55, CUT5_MI=5.98, FGAIN_CUT5=4.54,
                   FGAIN_CUTR5=4.55, FC4_MI=6.1, FC5P3_MI=6.5,
                   FC4_CUT5_MI=6.3, FGAIN_FC4=4.56, FGAIN_FC4_CUT5=4.57,
                   FC1_MI=5.95)
        r = verdict(toy, {}, {})
        assert r['ga_pass'], r['anchors']
        assert r['verdict'] == 'T6_CLOSED_CASCADE_BOTH_DOMAINS', r['verdict']
        # branch 2: FC4 comp below threshold
        toy2 = dict(toy, FC4_MI=5.82, FC4_CUT5_MI=6.0)
        r2 = verdict(toy2, {}, {})
        assert r2['verdict'] == ('T6_CLOSED_WITH_REFRAME_MLP_WIDEBAND'), \
            r2['verdict']
        # branch 3: cascade violated
        toy3 = dict(toy, FGAIN_FC4=5.2)
        r3 = verdict(toy3, {}, {})
        assert r3['verdict'] == 'T6_PARTIAL_STRENGTHENED'
        print('selftest OK')
    elif arg == 'smoke':
        main(smoke=True)
    elif arg == 'main':
        main(smoke=False)
    else:
        print('usage: p4252_t6_cascade.py [selftest|smoke|main]')
