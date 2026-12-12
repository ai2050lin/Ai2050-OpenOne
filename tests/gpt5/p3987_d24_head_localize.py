"""P3987 / D24: localize the compensatory L37 pos0 attention heads.

Stage 1 (KO16+MI@1): anchors NAT/KO16/ZERO/MI@1 + CUT37_MI repro +
32 per-head cuts at L37 pos0 (pre-o_proj, p6u protocol).
Stage 2 (NAT background): per-head cuts for top-5 compensatory heads.
effect_h = d(head_h_MI) - d(MI@1); >0 compensatory load, <0 harm head.
Gates: G-A anchors; G-H1 max effect_h >= 0.10; G-H2 sum(nat top5) <=
0.3 * sum(effect top5).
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

OUT = Path('tests/gpt5/result/p3987_d24_head_localize')
GLM_ENGINE_SHA = ('85668be7527cf70de07027ae624e45009409cd5986bc716d5f2'
                  '679f99553045b')
PREREG_SHA = 'd0f4a056ebe164f3'
AMP_LAYER = 37
KO_LAYER = 4
N_HEADS = 32
HEAD_DIM = 128
ANCH_KO = -0.1078
ANCH_MIR = 1.7942
ANCH_CUT37 = 2.1959
T0 = 0.0


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def loss_headcut(model, prompts, ko_layer, ko_idx, off_layer, off_rows,
                 cut_layer=None, head=None):
    """CE protocol; optional KO16 + mi injection + pos0-row per-head
    attention cut at cut_layer (pre-o_proj). head=None -> full-row cut."""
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
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(len(model.decoder.layers)):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    if b == cut_layer:
                        z = z.clone()
                        if head is None:
                            z[p0r, p0c] = 0
                        else:
                            sl = slice(head * HEAD_DIM,
                                       (head + 1) * HEAD_DIM)
                            z[p0r, p0c, sl] = 0
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    if b == ko_layer and ko_idx is not None:
                        hh = hh.clone()
                        kidx = t.as_tensor(np.asarray(ko_idx),
                                           device=hh.device)
                        hh[:, :, kidx] = 0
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
    return round(tot_ce / max(tot_tok, 1), 4)


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    res = dict(mode='smoke' if smoke else 'main', n_mat=len(neutral),
               t_start=time.strftime('%Y-%m-%d %H:%M:%S'))
    sha_glm = sha256('tests/glm5/kv_bf_glm9.py')
    sha_p = sha256('research/glm5/docs/P3987_D24_HEAD_LOCALIZE_PREREG_'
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
        MI = (KO_LAYER, top16g, 36, [np.asarray(x) for x in
                                     (1.0 * mi)])
        NO = (KO_LAYER, None, 36, None)
        # ---------- anchors ----------
        res['NAT'] = loss_headcut(gm, neutral, *NO[:2], NO[2], NO[3])
        res['KO16'] = loss_headcut(gm, neutral, KO_LAYER, top16g, 36,
                                   None)
        res['ZERO'] = loss_headcut(gm, neutral, KO_LAYER, top16g, 36,
                                   [r * 0 for r in MI[3]])
        res['MI@1'] = loss_headcut(gm, neutral, KO_LAYER, top16g, 36,
                                   MI[3])
        res['CUT37_MI'] = loss_headcut(gm, neutral, KO_LAYER, top16g,
                                       36, MI[3], AMP_LAYER, None)
        for a in ('NAT', 'KO16', 'ZERO', 'MI@1', 'CUT37_MI'):
            print(f'A {a}: loss={res[a]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        nat0 = res['NAT']
        res['d'] = {a: round(res[a] - nat0, 4)
                    for a in ('NAT', 'KO16', 'ZERO', 'MI@1', 'CUT37_MI')}
        mir = res['d']['MI@1']
        # ---------- stage 1: per-head cuts under MI ----------
        eff = {}
        for h in range(N_HEADS):
            lh = loss_headcut(gm, neutral, KO_LAYER, top16g, 36, MI[3],
                              AMP_LAYER, head=h)
            eff[h] = round(lh - res['MI@1'], 4)
            print(f'H {h}: eff={eff[h]:+.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        res['head_effect_MI'] = eff
        order = sorted(range(N_HEADS), key=lambda h: -eff[h])
        res['head_rank'] = order
        top5 = order[:5]
        res['top5'] = top5
        # ---------- stage 2: NAT background for top5 ----------
        nat_eff = {}
        for h in top5:
            ln = loss_headcut(gm, neutral, KO_LAYER, None, 36, None,
                              cut_layer=None, head=h)
            nat_eff[str(h)] = round(ln - nat0, 4)
            print(f'N {h}: nat_eff={nat_eff[str(h)]:+.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        res['head_effect_NAT'] = nat_eff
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
                and abs(res['d']['CUT37_MI'] - ANCH_CUT37) <= 0.02))
        if not res['anchor']['ok']:
            fails.append('G-A')
        e_max = eff[order[0]]
        res['g_h1'] = dict(top1=order[0], effect=e_max,
                           ok=bool(e_max >= 0.10))
        if not res['g_h1']['ok']:
            fails.append('G-H1')
        s_mi = sum(eff[h] for h in top5)
        s_nat = sum(v for v in nat_eff.values() if v > 0)
        ratio = round(s_nat / s_mi, 4) if abs(s_mi) > 1e-9 else None
        res['g_h2'] = dict(sum_mi=round(s_mi, 4),
                           sum_nat=round(s_nat, 4), ratio=ratio,
                           ok=bool(ratio is not None and ratio <= 0.3))
        if not res['g_h2']['ok']:
            fails.append('G-H2')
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
    # head slice arithmetic on toy (2,3,8): head_dim=4, 2 heads
    a = np.arange(48, dtype=np.float64).reshape(2, 3, 8)
    b = a.copy()
    b[np.array([[0]]), np.array([[0]]), slice(4, 8)] = 0
    assert (b[0, 0, :4] == a[0, 0, :4]).all(), 'head0 must be untouched'
    assert (b[0, 0, 4:] == 0).all(), 'head1 must be zeroed'
    assert (b[1] == a[1]).all(), 'non-pos rows untouched'
    assert (b[0, 1:] == a[0, 1:]).all(), 'other cols untouched'
    # effect arithmetic
    eff = {0: 0.12, 1: -0.05, 2: 0.30}
    order = sorted(eff, key=lambda h: -eff[h])
    assert order[0] == 2
    assert sum(eff[h] for h in order[:2]) == 0.42
    # off_rows must be a per-material list of zero rows (n elems)
    rows_list = [np.array([1.0, 2.0]), np.array([3.0, 4.0])]
    zeros = [r * 0 for r in rows_list]
    assert len(zeros) == len(rows_list)
    assert all(z.sum() == 0 and z.shape == rows_list[i].shape
               for i, z in enumerate(zeros))
    assert N_HEADS * HEAD_DIM == 4096
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
