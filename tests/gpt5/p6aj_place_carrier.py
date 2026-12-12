# -*- coding: utf-8 -*-
"""P6aj (3948): place-readout carrier heads — causal necessity + dissociation
from the P6s GAP-READ set. 3943 per_head_fixed already gives the per-head
place decode profile (descriptive scan NOT redone); carrier sets are
derived from that report by a prereg-fixed rule:
  PLACE12 = heads with per-head place NC acc >= 0.99 (all =1.0)
  BOTTOM5 = 5 lowest place accs, ties -> lower head index
New layer = causal: KO PLACE12 (p6u protocol, pre-o_proj zeroing) vs
KO SPEC5 (3947 anchor, d=+0.1371) vs KO BOTTOM5 vs 3x random-12, on P6k
320 rows; gates on d_signed, P6ab margin, post-KO place decodability.
Prereg: research/glm5/docs/P6AJ_PLACE_CARRIER_PREREG_v1.md
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from kv_bf_glm9 import Engine                                    # noqa: E402
import p6k_gap_attention as p6k                                  # noqa: E402
import p6z_read_decode as p6z                                    # noqa: E402
import p6u_head_ko as p6u                                        # noqa: E402

OUT = Path('tests/gpt5/result/p6aj_place_carrier')
PHASE = 3948
SEED = 39480
RAND_SEEDS = (39481, 39482, 39483)
SPEC5 = list(p6u.SPEC5)                    # {13,4,8,26,5}
BOOST2 = [8, 26]                           # P6ai answer-support
KO_DROP = 0.05
RAND_BAND = 0.08
DECODE_DROP = 0.25
REPRO_ANCHOR = 0.1371
REPRO_TOL = 0.05
PREREG = 'research/glm5/docs/P6AJ_PLACE_CARRIER_PREREG_v1.md'


def derive_sets():
    """Prereg-fixed rule on the 3943 per-head profile (deterministic)."""
    rep = json.loads(Path(
        'tests/gpt5/result/p6z_recheck/report.json'
    ).read_text(encoding='utf-8'))
    ph = rep['per_head_fixed']
    pa = {int(k): float(v['place']) for k, v in ph.items()}
    place12 = sorted(h for h, a in pa.items() if a >= 0.99)
    bottom5 = sorted(pa, key=lambda h: (pa[h], h))[:5]
    assert place12 == [0, 1, 2, 7, 11, 14, 16, 17, 22, 24, 25, 27], place12
    assert bottom5 == [4, 8, 29, 5, 20], bottom5
    assert not (set(place12) & set(SPEC5)), 'prereg fact violated'
    assert not (set(place12) & set(BOOST2)), 'prereg fact violated'
    return place12, bottom5, pa


# ------------------------------------------------------------- verdicts
def verdict_p1(d, rands):
    if d < -KO_DROP and d < min(rands):
        return 'CAUSAL-NECESSARY'
    if d > KO_DROP and d > max(rands):
        return 'PARADOXICAL-BOOST'
    return 'NEUTRAL-SPARED'


def verdict_p2(d_place, d_spec):
    return ('CARRIER-DISSOCIATION' if d_place < d_spec - KO_DROP
            else 'NO-DISSOCIATION')


def verdict_p3(acc_nat, acc_ko):
    return ('FOCAL-NECESSARY' if acc_nat - acc_ko >= DECODE_DROP
            else 'REDUNDANT')


def verdict_p4(d_bottom):
    return 'CLEAN-CONTROL' if abs(d_bottom) <= RAND_BAND \
        else 'UNEXPECTED-ROLE'


# ------------------------------------------------------------- forward
def forward_ko_light(model, prompts, ko):
    """p6u-protocol KO (pre-o_proj zeroing, all positions). Light capture:
    final-position logits (n, vocab) f32, post-KO per-head z at L32
    (n, H, hd) f32 (zeroed heads read 0), and o_proj weight snapshot."""
    t = model.t
    n = len(prompts)
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    width = ((max(len(x) for x in enc) + 7) // 8) * 8
    ko = {b: sorted(h) for b, h in ko.items()}
    HD = p6k.HEAD_DIM
    H = model.heads
    LG = np.zeros((n, int(model.model.lm_head.weight.shape[0])), np.float32)
    Z32 = np.zeros((n, H, HD), np.float32)
    Wo32 = None
    ap = -1
    with t.no_grad():
        for st in range(0, n, p6u.BATCH):
            chunk = list(range(st, min(st + p6u.BATCH, n)))
            nn = len(chunk)
            ids = t.full((nn, width), model.tok.pad_token_id,
                         dtype=t.long, device='cuda')
            vb = t.zeros((nn, width), dtype=t.bool, device='cuda')
            for i, x in enumerate([enc[i] for i in chunk]):
                ids[i, -len(x):] = t.tensor(x, device='cuda')
                vb[i, -len(x):] = True
            assert bool(vb[:, -1].all()), 'left-pad layout broken'
            pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
            mask = vb[:, None, None, :] & t.ones(
                width, width, dtype=t.bool, device='cuda').tril()
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(40):
                with model.block(b) as layer:
                    if b == 32 and Wo32 is None:
                        Wo32 = layer.self_attn.o_proj.weight.detach(
                            ).float().cpu().numpy()
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    if b in ko:
                        z[:, :, ko[b]] = 0
                    if b == 32:
                        Z32[st:st + nn] = z[:, ap].detach().float() \
                            .cpu().numpy()
                    zo = z.reshape(nn, width, H * HD)
                    ao = layer.self_attn.o_proj(zo)
                    pp = xb + ao
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    xb = pp + layer.mlp.down_proj(hh)
            lg = model.model.lm_head(model.decoder.norm(xb))
            LG[st:st + nn] = lg[:, ap].detach().float().cpu().numpy()
            print(f'packet {st // p6u.BATCH + 1}/'
                  f'{(n + p6u.BATCH - 1) // p6u.BATCH}', flush=True)
    return LG, Z32, Wo32


def margins(LG, rows, ans_ids):
    """P6ab protocol: ans minus best other subject token."""
    out = []
    for i, r in enumerate(rows):
        oth = [ans_ids[w] for w in p6k.SUBJ if w != r['ans']]
        out.append(float(LG[i, ans_ids[r['ans']]] - max(LG[i, oth])))
    return np.array(out)


# ------------------------------------------------------------- main
def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    place12, bottom5, pa = derive_sets()
    rows = p6k.build_rows(smoke)
    prompts = [r['prompt'] for r in rows]
    n = len(rows)
    idx_std = [i for i, r in enumerate(rows) if r['arm'] == 'STD']
    labels = p6z.fact_labels(rows)
    y_place = [labels[i]['place'] for i in idx_std]
    fs = p6z.folds_strat([rows[i] for i in idx_std])
    rng = np.random.default_rng(SEED)
    rand_sets = {}
    if not smoke:
        pool = [h for h in range(32) if h not in place12]
        for s in RAND_SEEDS:
            rand_sets[s] = sorted(
                int(h) for h in rng.choice(pool, len(place12),
                                           replace=False))
    arms = {'NAT': {}, 'KO_PLACE12': {32: place12},
            'KO_SPEC5': {32: SPEC5}, 'KO_BOTTOM5': {32: bottom5}}
    arms.update({f'KO_R{s}': {32: hh} for s, hh in rand_sets.items()})
    LGs, Zs = {}, {}
    Wo32 = None
    model = Engine()
    try:
        tok = model.tok
        for w in p6k.SUBJ:
            assert len(tok.encode(w, add_special_tokens=False)) == 1, w
        ans_ids = {w: int(tok.encode(w, add_special_tokens=False)[0])
                   for w in p6k.SUBJ}
        ans_tok = np.array([ans_ids[r['ans']] for r in rows])
        for name, ko in arms.items():
            LG, Z32, W32 = forward_ko_light(model, prompts, ko)
            LGs[name], Zs[name] = LG, Z32
            if name == 'NAT':
                Wo32 = W32
            print(f'{name} done', flush=True)
    finally:
        model.close()
    # ---- KO arm dlogit / margin
    arm_res = {}
    aidx = np.arange(n)
    for name in arms:
        d = LGs[name][aidx, ans_tok] - LGs['NAT'][aidx, ans_tok]
        d_std = float(np.mean([d[i] for i in idx_std]))
        arm_res[name] = dict(
            d_signed=round(float(np.mean(d)), 4),
            d_std=round(d_std, 4),
            margin=round(float(np.mean(margins(LGs[name], rows, ans_ids))),
                         4))
    # ---- place decodability: NAT all-32 vs post-KO all-32 (STD rows)
    assert Wo32 is not None and np.asarray(Wo32).ndim == 2, \
        f'Wo32 capture broken: {None if Wo32 is None else np.asarray(Wo32).shape}'
    X_nat = p6z.read_vecs({32: Zs['NAT'][idx_std]}, {32: Wo32},
                          list(range(32)))
    X_ko = p6z.read_vecs({32: Zs['KO_PLACE12'][idx_std]}, {32: Wo32},
                         list(range(32)))
    acc_nat, p_nat = p6z.nc_decode(X_nat, y_place, fs, SEED)
    acc_ko, p_ko = p6z.nc_decode(X_ko, y_place, fs, SEED)
    # ---- verdicts
    d_place = arm_res['KO_PLACE12']['d_signed']
    d_spec = arm_res['KO_SPEC5']['d_signed']
    d_bottom = arm_res['KO_BOTTOM5']['d_signed']
    if rand_sets:
        rands = [arm_res[f'KO_R{s}']['d_signed'] for s in RAND_SEEDS]
        v1 = verdict_p1(d_place, rands)
        v4 = verdict_p4(d_bottom)
    else:
        rands = []
        v1 = v4 = 'SMOKE-SKIP'
    v2 = verdict_p2(d_place, d_spec)
    v3 = verdict_p3(acc_nat, acc_ko)
    repro = 'REPRO-OK' if abs(d_spec - REPRO_ANCHOR) <= REPRO_TOL \
        else 'REPRO-FAIL'
    p5 = dict(
        carrier='PLACE-GAP-DISJOINT',
        place12=place12, bottom5=bottom5, spec5=SPEC5, boost2=BOOST2,
        spec5_place_acc={h: pa[h] for h in SPEC5},
        boost2_place_acc={h: pa[h] for h in BOOST2},
        overlap_place12_spec5=sorted(set(place12) & set(SPEC5)),
        overlap_place12_boost2=sorted(set(place12) & set(BOOST2)))
    body = dict(
        phase=PHASE, smoke=smoke, n_rows=n,
        prereg=PREREG,
        sets=dict(place12=place12, bottom5=bottom5, spec5=SPEC5,
                  rand12={s: rand_sets[s] for s in RAND_SEEDS
                          if s in rand_sets}),
        arms=arm_res,
        decode=dict(acc_nat_all32=round(acc_nat, 4),
                    p_nat=round(p_nat, 4),
                    acc_ko_all32=round(acc_ko, 4),
                    p_ko=round(p_ko, 4)),
        verdict=dict(P1=v1, P2=v2, P3=v3, P4=v4, repro=repro, P5=p5))
    (OUT / ('smoke_report.json' if smoke else 'report.json')).write_text(
        json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
    print('VERDICTS', v1, v2, v3, v4, repro, flush=True)
    return body


def selftest():
    place12, bottom5, pa = derive_sets()
    assert len(place12) == 12 and len(bottom5) == 5
    assert set(SPEC5) & set(place12) == set()
    # verdict gates
    assert verdict_p1(-0.20, [-0.05, 0.02, 0.03]) == 'CAUSAL-NECESSARY'
    assert verdict_p1(-0.03, [-0.05, 0.02]) == 'NEUTRAL-SPARED'
    assert verdict_p1(-0.20, [-0.30, 0.0]) == 'NEUTRAL-SPARED'  # not < min
    assert verdict_p1(0.20, [-0.05, 0.02]) == 'PARADOXICAL-BOOST'
    assert verdict_p2(-0.30, 0.1371) == 'CARRIER-DISSOCIATION'
    assert verdict_p2(0.10, 0.1371) == 'NO-DISSOCIATION'  # 0.10 > 0.0871
    assert verdict_p3(1.0, 0.6) == 'FOCAL-NECESSARY'
    assert verdict_p3(1.0, 0.9) == 'REDUNDANT'
    assert verdict_p4(0.02) == 'CLEAN-CONTROL'
    assert verdict_p4(-0.30) == 'UNEXPECTED-ROLE'
    # rand arm naming roundtrip (KO_RR regression guard)
    rs = {s: [1, 2] for s in RAND_SEEDS}
    arms2 = {}
    arms2.update({f'KO_R{s}': {32: hh} for s, hh in rs.items()})
    assert all(f'KO_R{s}' in arms2 for s in RAND_SEEDS), sorted(arms2)
    # capture index: post-KO zeroing lands at answer position, all heads
    nn, width, H, hd = 2, 16, 4, 2
    z = np.arange(nn * width * H * hd, dtype=np.float64).reshape(
        nn, width, H, hd)
    zko = z.copy()
    zko[:, :, [1, 3], :] = 0
    zf = zko[np.arange(nn), width - 1, :, :]
    assert zf.shape == (nn, H, hd)
    assert np.all(zf[:, 1, :] == 0) and np.all(zf[:, 3, :] == 0)
    assert not np.all(zf[:, 0, :] == 0)
    # margins protocol
    class R(dict):
        pass
    rows = [R(ans='A'), R(ans='B')]
    ans_ids = {'A': 5, 'B': 6, 'C': 7}
    LG = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 9.0, 8.0, 0.0],
                   [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.5, 0.0]])
    import p6k_gap_attention as _pk
    real_subj, _pk.SUBJ = _pk.SUBJ, ['A', 'B', 'C']
    try:
        m = margins(LG, rows, ans_ids)
    finally:
        _pk.SUBJ = real_subj
    assert m[0] == 9.0 - 8.0 and m[1] == 1.5 - 1.0, m
    # nc_decode sanity
    rng = np.random.default_rng(3)
    y = [0, 1] * 20
    X = np.stack([(rng.standard_normal(8) * 0.1
                   + np.eye(8)[yy] * 3.0) for yy in y])
    folds = p6z.folds_two([i // 2 for i in range(40)])
    acc, p = p6z.nc_decode(X, y, folds, 7)
    assert acc == 1.0 and p <= 0.01, (acc, p)
    print('selftest OK', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
