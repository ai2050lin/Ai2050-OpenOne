# -*- coding: utf-8 -*-
"""P5i (Phase 3870): early write-band scan — span V replacement at L4-L18.

P5e (3865) verdict WRITE-NEUTRALIZED killed the L20-30 V-transport hypothesis.
Its revised prediction: if colour content is written EARLY (<L20), early-span
V replacement must produce source-specific flips. If early windows are also
flat, the write-band concept is restructured as residual-stream direct access
(span H carries content; deeper blocks read it by position).
Verdicts (frozen): EARLY-WRITE-CONFIRMED / EARLY-WRITE-ABSENT /
EARLY-WRITE-PARTIAL.
Prereg: COLOUR_P5I_GLM9_EARLYWRITE_PREREG_v1.md
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

import unaided_colour_p5e_glm9_vtransport as P5E  # noqa: E402
from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import (  # noqa: E402
    gen_rows, prepare, forward_blocks, BATCH)

OUT = REPO / 'tests/gpt5/result/unaided_colour_p5i_glm9_earlywrite'
SEED = 38691
WINDOWS = (4, 8, 12, 16)
SMOKE_WINDOWS = (8,)
ADJ_GATE = 3.0
FLIP_MIN = 0.1


def gate_early(sc_V, sc_mism):
    adj = round((sc_V['median'] - sc_mism['median']) /
                max(sc_mism['sd'], 1e-12), 3)
    passed = bool(adj >= ADJ_GATE and sc_V['flip'] > sc_mism['flip'] and
                  sc_V['flip'] >= FLIP_MIN)
    return passed, adj


def verdict_from(per_win):
    """Frozen tree over windows {4,8,12,16}."""
    hits = [w for w in sorted(per_win) if per_win[w]['pass_V']]
    if hits:
        return 'EARLY-WRITE-CONFIRMED', hits[0]
    if all(per_win[w]['flip_V'] < FLIP_MIN and per_win[w]['adj_V'] < ADJ_GATE
           for w in per_win):
        return 'EARLY-WRITE-ABSENT', None
    return 'EARLY-WRITE-PARTIAL', None


def report(vname, first_hit, per_win, smoke):
    msgs = {
        'EARLY-WRITE-CONFIRMED':
            ('EARLY-WRITE-CONFIRMED（E2）：早期块（L%d 前）span V 搬运产生真源特异 '
             'flip——写入段在早期，v5 写入段修订版成立。'),
        'EARLY-WRITE-ABSENT':
            ('EARLY-WRITE-ABSENT（E2）：L4-L16 早期 V 搬运同样全无效应——注意力 V '
             '通道在所有层都不是颜色内容载体；写入段概念重构为残差流直连：span 位置 '
             '的 H 本身携带内容，深层注意力按位置读出，无需「写入」过程。'),
        'EARLY-WRITE-PARTIAL':
            ('EARLY-WRITE-PARTIAL（E2）：早期 V 搬运有边缘效应未达冻结门，如实并列。'),
    }
    msg = msgs[vname] % first_hit if vname == 'EARLY-WRITE-CONFIRMED' else \
        msgs[vname]
    return dict(verdict=vname, e_class='E2', msg=msg, smoke=smoke,
                phase=3870, prereg='COLOUR_P5I_GLM9_EARLYWRITE_PREREG_v1.md',
                first_hit=first_hit,
                per_win={str(k): v for k, v in per_win.items()})


def selftest():
    # 1) gate arithmetic
    p, adj = gate_early(dict(median=1.0, flip=0.4),
                        dict(median=0.0, sd=0.1, flip=0.05))
    assert p and adj >= 3
    p2, _ = gate_early(dict(median=0.2, flip=0.05),
                       dict(median=0.0, sd=0.1, flip=0.04))
    assert not p2
    p3, _ = gate_early(dict(median=1.0, flip=0.05),
                       dict(median=0.0, sd=0.1, flip=0.04))
    assert not p3   # adj ok but flip below FLIP_MIN
    print('SELFTEST-1 gate ok', flush=True)
    # 2) verdict tree
    W = lambda pv, fv, av: dict(pass_V=pv, flip_V=fv, adj_V=av)
    v1, h1 = verdict_from({4: W(False, 0.0, 0.1), 8: W(True, 0.3, 4.0),
                           12: W(False, 0.0, 0.0)})
    assert v1 == 'EARLY-WRITE-CONFIRMED' and h1 == 8
    v2, _ = verdict_from({4: W(False, 0.02, 0.5), 8: W(False, 0.0, 0.2)})
    assert v2 == 'EARLY-WRITE-ABSENT'
    v3, _ = verdict_from({4: W(False, 0.15, 2.0)})
    assert v3 == 'EARLY-WRITE-PARTIAL'   # flip>=0.1 but adj<3
    assert isinstance(report('EARLY-WRITE-ABSENT', None, {}, True), dict)
    print('SELFTEST-2 verdict tree ok', flush=True)
    # 3) P5E machinery import + material regression
    assert hasattr(P5E, 'run_v_patch') and hasattr(P5E, 'capture_v_kv')
    items, orig, src = gen_rows()
    assert len(orig) == 66 and len(src) == 198
    print('SELFTEST-3 P5E machinery + material ok', flush=True)
    print('P5I-SELFTEST-OK', flush=True)


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    windows = SMOKE_WINDOWS if smoke else WINDOWS
    items, orig, src = gen_rows()
    if smoke:
        keep = {orig[i]['item_id'] for i in (0, 23, 45)}
        orig = [r for r in orig if r['item_id'] in keep]
        src = [r for r in src if r['item_id'] in keep]
    model = Engine()
    try:
        tok_ids = [model.tok.encode(' ' + w, add_special_tokens=False) for w in
                   ['black', 'white', 'red', 'green', 'blue', 'yellow', 'purple',
                    'orange', 'brown', 'pink', 'gray']]
        assert all(len(x) == 1 for x in tok_ids)
        tok_ids_np = np.array([x[0] for x in tok_ids])
        p_orig = [r['prompt'] for r in orig]
        p_src = [r['prompt'] for r in src]
        pairs = []
        for si, s in enumerate(src):
            i = next(j for j, r in enumerate(orig) if r['item_id'] == s['item_id'])
            pairs.append(dict(i=i, si=si, ci=s['ci'], cj=s['cj']))
        pC = [p_orig[pd['i']] for pd in pairs]

        cols_orig = P5E.ground_color_spans(pC)
        cols_src = P5E.ground_color_spans(p_src)
        nt_C = P5E.n_tokens(pC)
        nt_S = P5E.n_tokens(p_src)
        rng = np.random.default_rng(SEED + 1)
        perm_global = rng.permutation(len(src))

        # base logits
        LG_base = []
        with model.t.no_grad():
            for st in range(0, len(pC), BATCH):
                xb, ang, mask = prepare(model, pC[st:st + BATCH])
                xb = forward_blocks(model, xb, ang, mask, 0, 39)
                lg = model.model.lm_head(model.decoder.norm(xb))
                LG_base.append(lg[:, -1].detach().cpu().float().numpy())
        LG_base = np.concatenate(LG_base, 0)
        LG_base_c = LG_base[:, tok_ids_np]

        per_win = {}
        for w in windows:
            print(f'== window L{w} ==', flush=True)
            V_src, K_src = P5E.capture_v_kv(model, p_src, w, cols_src, nt_S)
            LG = P5E.run_v_patch(model, pC, w, cols_orig, nt_C, V_src, K_src,
                                 'v', pairs, src_perm=None)
            arms_V = P5E.score_arm(LG, LG_base_c, tok_ids_np, pairs)
            LG = P5E.run_v_patch(model, pC, w, cols_orig, nt_C, V_src, K_src,
                                 'v', pairs, src_perm=perm_global)
            arms_m = P5E.score_arm(LG, LG_base_c, tok_ids_np, pairs)
            pV, aV = gate_early(arms_V, arms_m)
            per_win[w] = dict(pass_V=pV, adj_V=aV, flip_V=arms_V['flip'],
                              flip_mism=arms_m['flip'], med_V=arms_V['median'],
                              med_mism=arms_m['median'])
            print(f"L{w}: V med {arms_V['median']:.3f} flip {arms_V['flip']:.3f} "
                  f"adj {aV} | mism flip {arms_m['flip']:.3f}", flush=True)
            if w == 12 and not smoke:
                LG = P5E.run_v_patch(model, pC, w, cols_orig, nt_C, V_src, K_src,
                                     'kv', pairs, src_perm=None)
                arms_kv = P5E.score_arm(LG, LG_base_c, tok_ids_np, pairs)
                per_win[w]['flip_KV'] = arms_kv['flip']
                per_win[w]['med_KV'] = arms_kv['median']
                print(f"L12 KV flip {arms_kv['flip']:.3f}", flush=True)

        vname, first_hit = verdict_from(per_win)
        body = report(vname, first_hit, per_win, smoke)
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print(f"GATES: V_pass={[w for w in per_win if per_win[w]['pass_V']]}",
              flush=True)
        return body
    finally:
        model.close()
        gc.collect()


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'main'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    else:
        main()
