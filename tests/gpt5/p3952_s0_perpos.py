# -*- coding: utf-8 -*-
"""P3952 (S0): per-position verdict on the position-0 mega-activation
confound. Captures #8833 + family top-16 L4 MLP-hidden values at EVERY
column (not span-mean) on frozen arms ISO0/FULL/xtask for vocabs A/B,
then evaluates preregistered gate G1:
  G1a  ISO0 pos0 median in [0.9V, 1.1V]
  G1b  real positions >=1 quiet (median|v|<0.05V, q90|v|<0.25V) in all 6 arms
  G1c  FULL pos0 median in [0.9V, 1.1V]  (content-independence)
Prereg: research/glm5/docs/P3952_S0_PERPOS_PREREG_v1.md
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from kv_bf_glm9 import Engine                                    # noqa: E402
import p6x_mlp_carrier as p6x                                    # noqa: E402
import p6c_isa_expanded as p6cA                                  # noqa: E402
import p6h_seed_replication as p6hB                              # noqa: E402
import p6k_gap_attention as p6k                                  # noqa: E402

OUT = Path('tests/gpt5/result/p3952_s0_perpos')
L4 = 4
V_A, V_B = 556.7, 552.6
TOL_LO, TOL_HI = 0.9, 1.1
QUIET_MED, QUIET_Q90 = 0.05, 0.25
VOCABS = (('A', p6cA, V_A), ('B', p6hB, V_B))


def load_family():
    d = json.loads(Path('tests/gpt5/result/p6af_megamode_identity/'
                        'report.json').read_text(encoding='utf-8'))
    fam, n8833 = {}, None
    for k in ('A', 'B'):
        top = [int(i) for i in d[k]['V2']['concentration']['top_idx'][:16]]
        assert 8833 in top
        fam[k] = top
        n8833 = top.index(8833) if k == 'A' else n8833
        assert fam[k][0] == 8833
    return fam, n8833


def capture(model, prompts, neurons):
    """Per-column capture of hh[:, :, neurons] at block L4.
    Returns values (n, width, K) float32, valid (n, width) bool,
    lpos (n, width) int32 logical rope position."""
    t = model.t
    n = len(prompts)
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    widths = [len(x) for x in enc]
    width = ((max(widths) + 7) // 8) * 8
    K = len(neurons)
    vals = np.zeros((n, width, K), dtype=np.float32)
    valid = np.zeros((n, width), dtype=bool)
    lpos = np.zeros((n, width), dtype=np.int32)
    with t.no_grad():
        for st in range(0, n, p6x.BATCH):
            chunk = list(range(st, min(st + p6x.BATCH, n)))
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
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(L4 + 1):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    if b == L4:
                        vals[chunk] = hh[:, :, neurons].detach(
                            ).float().cpu().numpy()
                    xb = pp + layer.mlp.down_proj(hh)
            vb_np = vb.cpu().numpy()
            valid[chunk] = vb_np
            lpos[chunk] = pos.cpu().numpy()
    return vals, valid, lpos, width


def arm_stats(vals, valid, lpos, v_ref):
    """pos0 / pos>=1 real / pad columns stats for neuron column 0."""
    # pos0 column per row = first real column (left padding)
    first = valid.argmax(1)
    n = vals.shape[0]
    v0 = np.array([vals[i, first[i], 0] for i in range(n)], dtype=np.float64)
    # real positions >=1
    ge1 = []
    for i in range(n):
        cols = np.where(valid[i])[0]
        ge1.append(vals[i, cols[1:], 0])
    ge1 = np.concatenate(ge1) if ge1 else np.array([np.nan])
    pad = vals[~valid, 0].astype(np.float64)
    # family (columns 1..K-1) pos0 medians
    fam0 = {int(j): round(float(np.median(
        [vals[i, first[i], j] for i in range(n)])), 4)
        for j in range(1, vals.shape[2])}
    return dict(
        n_rows=int(n),
        pos0_median=round(float(np.median(v0)), 4),
        pos0_mean=round(float(v0.mean()), 4),
        pos0_q10=round(float(np.percentile(v0, 10)), 4),
        pos0_q90=round(float(np.percentile(v0, 90)), 4),
        ge1_median_abs=round(float(np.median(np.abs(ge1))), 4),
        ge1_q90_abs=round(float(np.percentile(np.abs(ge1), 90)), 4),
        ge1_max_abs=round(float(np.abs(ge1).max()), 4),
        ge1_frac_over_5V=round(float(np.mean(
            np.abs(ge1) > QUIET_MED * v_ref)), 5),
        pad_median=round(float(np.median(pad)) if pad.size else None, 4),
        pad_q90_abs=round(float(np.percentile(np.abs(pad), 90))
                          if pad.size else None, 4),
        family_pos0_median=fam0,
        pos0_first_token_sample=None)          # filled by caller (FULL arm)


def gate_g1a(m, V):
    return TOL_LO * V <= m['pos0_median'] <= TOL_HI * V


def gate_g1b(m, V):
    return (m['ge1_median_abs'] < QUIET_MED * V
            and m['ge1_q90_abs'] < QUIET_Q90 * V)


def gate_g1c(m, V):
    return TOL_LO * V <= m['pos0_median'] <= TOL_HI * V


def verdict_g1(res):
    """G1 verdict from per-vocab arm stats. Returns (verdict, detail)."""
    ok_a = all(gate_g1a(res[v]['ISO0'], res[v]['V']) for v in ('A', 'B'))
    ok_b = all(gate_g1b(res[v][arm], res[v]['V'])
               for v in ('A', 'B')
               for arm in ('ISO0', 'FULL', 'XTASK'))
    ok_c = all(gate_g1c(res[v]['FULL'], res[v]['V']) for v in ('A', 'B'))
    parts = []
    if not ok_a:
        parts.append('G1a')
    if not ok_b:
        parts.append('G1b')
    if not ok_c:
        parts.append('G1c')
    if not parts:
        return 'G1-PASS', parts
    if ok_a or ok_b or ok_c:
        return 'G1-PARTIAL', parts
    return 'G1-FAIL', parts


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    fam, _ = load_family()
    print(f'family A={fam["A"][:4]}... B={fam["B"][:4]}...', flush=True)
    model = Engine()
    res = {v: dict(V=V, family16=fam[v]) for v, _, V in VOCABS}
    try:
        for tag, mod, V in VOCABS:
            if smoke and tag == 'B':
                continue
            mat = p6x.true_material(mod, model, smoke)
            krows = [r for r in p6k.build_rows(False) if r['arm'] == 'STD']
            if smoke:
                krows = krows[:8]
            arms = [('ISO0', mat['iso']), ('FULL', mat['prompts']),
                    ('XTASK', [r['prompt'] for r in krows])]
            for aname, prompts in arms:
                neurons = fam[tag]
                vals, valid, lpos, width = capture(model, prompts, neurons)
                st = arm_stats(vals, valid, lpos, V)
                if aname == 'FULL':
                    enc0 = model.tok.encode(prompts[0],
                                            add_special_tokens=False)
                    st['pos0_first_token_sample'] = model.tok.decode(
                        [enc0[0]])
                    st['prompt_len_min'] = int(min(
                        len(model.tok.encode(p, add_special_tokens=False))
                        for p in prompts))
                res[tag][aname] = st
                print(f'{tag} {aname}: pos0_med={st["pos0_median"]} '
                      f'ge1_med|v|={st["ge1_median_abs"]} '
                      f'ge1_q90|v|={st["ge1_q90_abs"]} '
                      f'pad_med={st["pad_median"]}', flush=True)
    finally:
        model.close()
    if not smoke:
        v, parts = verdict_g1(res)
        res['verdict'] = dict(g1=v, failed_parts=parts)
        print(f'G1 verdict: {v} failed={parts}', flush=True)
    else:
        res['verdict'] = dict(g1='SMOKE-SKIP', failed_parts=[])
    name = 'smoke_report.json' if smoke else 'report.json'
    OUT.joinpath(name).write_text(json.dumps(res, ensure_ascii=False,
                                             indent=1), encoding='utf-8')
    return res


def selftest():
    assert L4 == 4 and abs(V_A - 556.7) < 1e-9 and abs(V_B - 552.6) < 1e-9
    fam, n = load_family()
    assert n == 0 and fam['A'][0] == 8833 and fam['B'][0] == 8833
    assert len(fam['A']) == 16 and len(fam['B']) == 16
    # gate functions on synthetic stats
    ok = dict(pos0_median=V_A, ge1_median_abs=1.0, ge1_q90_abs=2.0)
    bad_lo = dict(ok, pos0_median=0.5 * V_A)
    bad_hi = dict(ok, pos0_median=1.2 * V_A)
    assert gate_g1a(ok, V_A) and not gate_g1a(bad_lo, V_A) \
        and not gate_g1a(bad_hi, V_A)
    assert gate_g1c(ok, V_A)
    quiet = dict(ok)
    assert gate_g1b(quiet, V_A)
    loud = dict(ok, ge1_median_abs=0.06 * V_A)
    assert not gate_g1b(loud, V_A)
    loud2 = dict(ok, ge1_q90_abs=0.3 * V_A)
    assert not gate_g1b(loud2, V_A)
    # verdict aggregation
    V = 550.0
    mk = lambda p0, g1m, g90: dict(pos0_median=p0, ge1_median_abs=g1m,
                                   ge1_q90_abs=g90)
    res = {v: dict(V=V, ISO0=mk(V, 1, 2), FULL=mk(V, 1, 2),
                   XTASK=mk(V, 1, 2)) for v in ('A', 'B')}
    vd, parts = verdict_g1(res)
    assert vd == 'G1-PASS' and parts == [], (vd, parts)
    res2 = json.loads(json.dumps(res))
    res2['B']['FULL'] = mk(0.5 * V, 1, 2)      # G1c fails on B only
    vd, parts = verdict_g1(res2)
    assert vd == 'G1-PARTIAL' and parts == ['G1c'], (vd, parts)
    res3 = json.loads(json.dumps(res))
    for v in ('A', 'B'):
        res3[v]['ISO0'] = mk(1.5 * V, 1, 2)    # G1a fails both
        res3[v]['FULL'] = mk(0.1 * V, 1, 2)    # G1c fails both
    vd, parts = verdict_g1(res3)
    assert vd == 'G1-PARTIAL' and parts == ['G1a', 'G1c'], (vd, parts)
    res4 = json.loads(json.dumps(res))
    for v in ('A', 'B'):
        res4[v]['ISO0'] = mk(1.5 * V, 0.5 * V, 2)
        res4[v]['FULL'] = mk(0.1 * V, 1, 2)
        res4[v]['XTASK'] = mk(V, 1, 0.3 * V)
    vd, parts = verdict_g1(res4)
    assert vd == 'G1-FAIL' and parts == ['G1a', 'G1b', 'G1c'], (vd, parts)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
