"""P3986 / D23: settle the ~18% direct-pass-through channel.

Arms (NEUTRAL, n=32): 7 anchor/repro arms (NAT/KO16/ZERO/MI@1/FGAIN/
ZREST/FGAIN_ZREST, bit-identical protocol to 3985) + 5 new arms:
ZREST_NAT (load collateral c_load under NAT background),
CUT37_NAT (NAT + pos0-row L37 attention cut),
CUT37_MI (KO16+MI + cut37), CUT3738_MI (cut37+38),
CUT37_FGAIN (cut37 + GAIN3 pinned) -> joint closure.
Verdict gates: G-A anchors; G-D1 rate_direct=(d_FGZ-c_load)/mir >= 0.10;
G-D2 rate_cut37-rate_fgain >= 0.05; G-D3 rate_cut37_fgain >= 0.90.
Frozen lists from 3979/3983 (do not edit).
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
from p3974_d13_mirror_readout import rows, capture_hh_inj      # noqa: E402

OUT = Path('tests/gpt5/result/p3986_d23_direct_channel')
GLM_ENGINE_SHA = ('85668be7527cf70de07027ae624e45009409cd5986bc716d5f2'
                  '679f99553045b')
PREREG_SHA = 'd626ba3cde038925'
GAIN3 = [4131, 1643, 12551]
AMP_LAYER = 38
KO_LAYER = 4
ANCH_KO = -0.1078
ANCH_MIR = 1.7942
ANCH_FGAIN_RATE = 0.6948
ANCH_ZREST_D = 2.5871
ANCH_FGZ_D = 0.3175
T0 = 0.0


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def loss_freeze3(model, prompts, ko_layer, ko_idx, off_layer, off_rows,
                 fz_layer, fz_groups, attn_cut=None):
    """CE protocol; multi-group pos0-row clamp/zero at fz_layer +
    optional pos0-row attention-output cut at attn_cut layers."""
    import torch
    t = model.t
    n = len(prompts)
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    width = ((max(len(x) for x in enc) + 7) // 8) * 8
    B = p6x.BATCH
    tot_tok, tot_ce = 0, 0.0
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
                      for u, v in fz_groups]
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(len(model.decoder.layers)):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    if attn_cut is not None and b in attn_cut:
                        z = z.clone()
                        z[p0r, p0c] = 0
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    if b == ko_layer and ko_idx is not None:
                        hh = hh.clone()
                        kidx = t.as_tensor(np.asarray(ko_idx),
                                           device=hh.device)
                        hh[:, :, kidx] = 0
                    if b == fz_layer and fz_groups:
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
            lg = model.logits(xb).float()
            sh = vb[:, 1:] & vb[:, :-1]
            tgt = ids[:, 1:]
            ce = t.nn.functional.cross_entropy(
                lg[:, :-1].reshape(-1, lg.shape[-1]),
                tgt.reshape(-1), reduction='none').reshape(nn, width - 1)
            ce = ce * sh.float()
            tot_tok += int(sh.sum())
            tot_ce += float(ce.sum())
    return dict(loss=round(tot_ce / max(tot_tok, 1), 4))


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    n_mat = len(neutral)
    res = dict(mode='smoke' if smoke else 'main', n_mat=n_mat,
               t_start=time.strftime('%Y-%m-%d %H:%M:%S'))
    sha_glm = sha256('tests/glm5/kv_bf_glm9.py')
    sha_p = sha256('research/glm5/docs/P3986_D23_DIRECT_CHANNEL_PREREG_'
                   'v1.md')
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
        hh_nat = capture_hh_inj(gm, neutral, AMP_LAYER)
        inter = hh_nat.shape[1]
        rest = [u for u in range(inter) if u not in GAIN3]
        KO = (KO_LAYER, top16g)
        MI_OFF = (36, rows(1.0 * mi))
        NO_OFF = (36, None)
        arms = [
            # name, ko_idx, off_rows, fz_groups, attn_cut
            ('NAT', None, None, [], None),
            ('KO16', top16g, None, [], None),
            ('ZERO', top16g, rows(0 * mi), [], None),
            ('MI@1', top16g, rows(1.0 * mi), [], None),
            ('FGAIN', top16g, rows(1.0 * mi),
             [(GAIN3, hh_nat[:, GAIN3])], None),
            ('ZREST', top16g, rows(1.0 * mi), [(rest, None)], None),
            ('FGAIN_ZREST', top16g, rows(1.0 * mi),
             [(GAIN3, hh_nat[:, GAIN3]), (rest, None)], None),
            ('ZREST_NAT', None, None, [(rest, None)], None),
            ('CUT37_NAT', None, None, [], [37]),
            ('CUT37_MI', top16g, rows(1.0 * mi), [], [37]),
            ('CUT3738_MI', top16g, rows(1.0 * mi), [], [37, 38]),
            ('CUT37_FGAIN', top16g, rows(1.0 * mi),
             [(GAIN3, hh_nat[:, GAIN3])], [37]),
        ]
        res['d'] = {}
        for a, kidx, orows, gr, acut in arms:
            lr = loss_freeze3(gm, neutral, KO[0], kidx,
                              MI_OFF[0] if orows is not None else 36,
                              orows, AMP_LAYER, gr, attn_cut=acut)
            res[a] = lr['loss']
            res['d'][a] = round(lr['loss'] - res['NAT'], 4)
            print(f'A {a}: d={res["d"][a]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        natg = res['d']['NAT']
        mir = res['d']['MI@1'] - natg
        for a in ('FGAIN', 'ZREST', 'FGAIN_ZREST', 'CUT37_MI',
                  'CUT3738_MI', 'CUT37_FGAIN'):
            res[f'rate_{a}'] = round((mir - res['d'][a]) / mir, 4) \
                if abs(mir) > 1e-9 else None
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
            ko16=res['d']['KO16'], mi1=res['d']['MI@1'],
            zero=res['d']['ZERO'],
            ok=(abs(res['d']['KO16'] - ANCH_KO) <= 0.02
                and abs(res['d']['MI@1'] - ANCH_MIR) <= 0.15
                and abs(res['d']['ZERO'] - res['d']['KO16']) <= 0.02
                and abs(res['rate_FGAIN'] - ANCH_FGAIN_RATE) <= 0.03
                and abs(res['d']['ZREST'] - ANCH_ZREST_D) <= 0.05
                and abs(res['d']['FGAIN_ZREST'] - ANCH_FGZ_D) <= 0.02))
        if not res['anchor']['ok']:
            fails.append('G-A')
        c_load = res['d']['ZREST_NAT']
        res['c_load'] = c_load
        r_direct = (res['d']['FGAIN_ZREST'] - c_load) / mir
        res['rate_direct'] = round(r_direct, 4)
        res['g_d1'] = dict(c_load=c_load, rate_direct=res['rate_direct'],
                           ok=bool(r_direct >= 0.10))
        if not res['g_d1']['ok']:
            fails.append('G-D1')
        d2 = res['rate_CUT37_MI'] - res['rate_FGAIN']
        res['g_d2'] = dict(delta=round(d2, 4),
                           ok=bool(d2 >= 0.05))
        if not res['g_d2']['ok']:
            fails.append('G-D2')
        r3 = res['rate_CUT37_FGAIN']
        res['g_d3'] = dict(rate=r3, ok=bool(r3 is not None
                                            and r3 >= 0.90))
        if not res['g_d3']['ok']:
            fails.append('G-D3')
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
    import numpy as np
    # attn_cut must touch pos0 row only (toy (2,3,4); p0r=[0], p0c=[0])
    a = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    b = a.copy()
    b[np.array([[0]]), np.array([[0]]), :] = 0
    assert b[0, 0].sum() == 0, 'pos0 row attention slice must be zeroed'
    assert (b[0, 1:] == a[0, 1:]).all(), 'other pos-row cols untouched'
    assert (b[1] == a[1]).all(), 'non-pos rows must be untouched'
    # zero-branch clamp semantics (3985 regression)
    c = a.copy()
    c[np.array([[0]]), np.array([[0]]),
      np.array([[0, 1, 2]])] = 0
    assert (c[1] == a[1]).all()
    assert c[0, 0, 0] == 0 and c[0, 0, 3] == 3
    # rate arithmetic
    mir, d_fgz, c_load = 1.7942, 0.3175, 0.10
    r_direct = (d_fgz - c_load) / mir
    assert abs(r_direct - 0.1211) < 1e-3
    assert (0.7448 - 0.6948) >= 0.05 - 1e-9
    assert sorted(GAIN3) == sorted([4131, 1643, 12551])
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
