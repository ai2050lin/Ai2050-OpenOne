# -*- coding: utf-8 -*-
"""P5ag (Phase 3894): per-sample onset-window distribution, two domains.

P5ad showed retrieval-domain flips are absorbing (withdraw=0) and
proposed the testable corollary: the macro-kinematics difference
(arith GRADUAL vs retrieval STEP) may be a projection of per-sample
onset-window distributions. This phase measures per-sample flip across
the fine-window grids of both domains and compares distribution shape.

Arith domain:   P5y protocol (seed 38671, windows 26..32, ones-subspace).
Retrieval:      P5ac/P5ad protocol (seed 38681, windows 24..32, colours).
onset = first window with flip=1 (None if never).

Prereg: P5AG_GLM9_ONSETDIST_PREREG_v1.md (gates frozen).
Verdicts: ONSET-NARROW-SUBSET / ONSET-SHAPE-SIMILAR / ONSET-SHAPE-MIXED /
REPLICATION-DRIFT / MACHINERY-FAIL.
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

import arith_p5f_glm9_bandmap as P5F  # noqa: E402  (forward_src_last)
import arith_p5g_glm9_arithfloor as P5G  # noqa: E402
import arith_p5h_glm9_twoobj as P5H  # noqa: E402
import unaided_colour_p5c_glm9_attn_face as P5C  # noqa: E402
from kv_bf_glm9 import Engine  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import (  # noqa: E402
    prepare, forward_blocks, colour_space, flip_rate, run_patch_at, BATCH)

OUT = REPO / 'tests/gpt5/result/arith_p5ag_glm9_onsetdist'
P5AD_REPORT = REPO / ('tests/gpt5/result/arith_p5ad_glm9_stepanatomy/'
                       'report.json')
N = 200
SMOKE_N = 24
N_BLOCKS = 40
ARITH_WINDOWS = (26, 28, 29, 30, 31, 32)
RETR_WINDOWS = (24, 26, 28, 29, 30, 31, 32)
SMOKE_WINDOWS_A = (26, 32)
SMOKE_WINDOWS_R = (31, 32)
ANCHOR_A32 = 0.550
ANCHOR_TOL = 0.15
FLOOR_GATE = 0.8
NARROW_GATE = 0.6
SIMILAR_GATE = 0.85


def verdict_from(anchor_ok, err_churn, spread_ratio):
    if not anchor_ok:
        return 'REPLICATION-DRIFT'
    if err_churn >= 0.05:
        return 'ONSET-SHAPE-MIXED'   # churn too large for clean shape read
    if spread_ratio <= NARROW_GATE:
        return 'ONSET-NARROW-SUBSET'
    if spread_ratio >= SIMILAR_GATE:
        return 'ONSET-SHAPE-SIMILAR'
    return 'ONSET-SHAPE-MIXED'


def report(vname, dom, stats, floor, sanity, smoke):
    msgs = {
        'ONSET-NARROW-SUBSET':
            ('ONSET-NARROW-SUBSET（E2）：检索域逐样本开启窗分布显著更窄'
             '（span 归一化 σ 比值 ≤0.6）——宏观 STEP 是窄分布的统计投影，'
             '与算术域渐进开启共享同一「吸收态子集扩张」机制，域差异在'
             '分布形状不在机制本质。'),
        'ONSET-SHAPE-SIMILAR':
            ('ONSET-SHAPE-SIMILAR（E2）：两域逐样本开启窗分布形状同构'
             '（σ 比值 ≥0.85）——宏观 GRADUAL vs STEP 差异主要来自窗采样'
             '粒度与分布位置，开启运动学跨域同构候选成立。'),
        'ONSET-SHAPE-MIXED':
            ('ONSET-SHAPE-MIXED（E2）：两域分布形状差异中等或 churn 过大'
             '（err≥0.05）——无法单义归因，需窗加密或 churn 修正后再判。'),
        'REPLICATION-DRIFT':
            ('REPLICATION-DRIFT：锚未复现——判决不进账本。'),
        'MACHINERY-FAIL': ('MACHINERY-FAIL：捕获自检未过，判决不进账本。'),
    }
    return dict(verdict=vname, e_class='E1+E2', msg=msgs[vname], smoke=smoke,
                phase=3894, prereg='P5AG_GLM9_ONSETDIST_PREREG_v1.md',
                domains=dom, stats=stats, floor=floor, capture=sanity)


def capture_domain(model, prompts, windows):
    Hw = {w: [] for w in windows}
    with model.t.no_grad():
        for st in range(0, len(prompts), BATCH):
            xb, ang, mask = prepare(model, prompts[st:st + BATCH])
            for b in range(N_BLOCKS):
                xb = forward_blocks(model, xb, ang, mask, b, b + 1)
                if b in windows:
                    Hw[b].append(xb[:, -1].float().cpu().numpy())
    return {w: np.concatenate(v, 0) for w, v in Hw.items()}


def scan_domain(model, prompts, windows, Hw, src_prompts, src_index_key,
                tgt_index_key, class_idx, classes, logits_cols):
    """Per-window per-sample flip + cap + margin (colour-space patch 1.0).

    class_idx: per-row class value index; logits_cols: vocab columns.
    Returns per-window dict(flip per-sample list, cap, margin_med)."""
    prof = {}
    for w in windows:
        Hout_src = P5F.forward_src_last(model, src_prompts, w)
        V = colour_space(Hw[w], class_idx, classes=classes)
        d_all = [Hout_src[pd[src_index_key]] - Hw[w][pd[tgt_index_key]]
                 for pd in PAIRS_REF[0]]
        cap = float(np.mean([np.linalg.norm(V @ (V.T @ d)) /
                             max(np.linalg.norm(d), 1e-12)
                             for d in d_all]))
        D = [V @ (V.T @ d) for d in d_all]
        LG = run_patch_at(model, prompts, Hw[w], D, 1.0, PAIRS_REF[0], w)
        fls = [flip_rate(LG[row, logits_cols], class_idx[row],
                         CJ_REF[0][row])
               for row in range(len(PAIRS_REF[0]))]
        import torch
        norm_mod = model.decoder.norm
        p = next(norm_mod.parameters())
        xb_t = torch.from_numpy(np.ascontiguousarray(Hw[w])).to(
            p.device, dtype=p.dtype)
        with model.t.no_grad():
            lg = model.model.lm_head(norm_mod(xb_t))
        lg = lg.detach().cpu().float().numpy()[:, logits_cols]
        mgs = [float(lg[row, class_idx[row]] - lg[row, CJ_REF[0][row]])
               for row in range(len(PAIRS_REF[0]))]
        prof[str(w)] = dict(flip=[int(x) for x in fls], cap=round(cap, 4),
                            margin_med=round(float(np.median(mgs)), 4))
        print(f'-- L{w}: flip {np.mean(fls):.3f} cap {cap:.3f}', flush=True)
    return prof


PAIRS_REF = [None]
CJ_REF = [None]


def onset_stats(windows, prof):
    """onset per sample (window value or None), churn error, sigma_norm.

    prof: {str(w): dict(flip=[per-sample 0/1], ...)}."""
    per_flip = {str(w): prof[str(w)]['flip'] for w in windows}
    n = len(per_flip[str(windows[0])])
    onset = []
    for i in range(n):
        val = None
        for w in windows:
            if per_flip[str(w)][i]:
                val = w
                break
        onset.append(val)
    flips = {str(w): np.asarray(per_flip[str(w)], dtype=bool)
             for w in windows}
    err = 0.0
    for w in windows:
        cdf = float(np.mean([o is not None and o <= w for o in onset]))
        err = max(err, abs(cdf - float(np.mean(flips[str(w)]))))
    started = [o for o in onset if o is not None]
    if started:
        arr = np.asarray(started, dtype=float)
        span = float(windows[-1] - windows[0])
        sigma = float(arr.std()) / span if span > 0 else 0.0
    else:
        sigma = 0.0
    hist = {}
    for o in onset:
        key = str(o) if o is not None else 'never'
        hist[key] = hist.get(key, 0) + 1
    return dict(onset=onset, churn_err=round(float(err), 4),
                sigma_norm=round(sigma, 4), start_rate=round(
                    len(started) / n, 4), hist=hist)


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    n = SMOKE_N if smoke else N
    w_a = SMOKE_WINDOWS_A if smoke else ARITH_WINDOWS
    w_r = SMOKE_WINDOWS_R if smoke else RETR_WINDOWS
    model = Engine()
    try:
        # ---- arith domain ----
        rows_a, src_a, pairs_a = P5G.gen_add_fewshot(n, seed=38671)
        tok_tab, tok_arr = P5G.digit_token_table(model)
        p_a = [r['prompt'] for r in rows_a]
        PAIRS_REF[0] = pairs_a
        CJ_REF[0] = [pd['cj'] for pd in pairs_a]
        print('== arith domain ==', flush=True)
        Hwa = capture_domain(model, p_a, w_a)
        sanity = {}
        for w, H in list(Hwa.items())[:1]:
            sd = float(np.std(H, axis=0).max())
            nm = float(np.linalg.norm(H, axis=1).mean())
            sanity[f'arith_L{w}'] = dict(std=round(sd, 4), norm=round(nm, 2))
            assert sd > 0 and nm > 5
        units = [r['units'] for r in rows_a]
        prof_a = scan_domain(model, p_a, w_a, Hwa, [r['prompt'] for r in src_a],
                             'si', 'i', units, sorted(set(units)), tok_arr)
        ok_nat = [int(np.argmax(lg_row[tok_arr]) == rows_a[i]['ci'])
                  for i, lg_row in enumerate(_nat_logits(model, p_a))]
        floor_a = round(float(np.mean(ok_nat)), 4)
        print(f'floor arith: {floor_a}', flush=True)

        # ---- retrieval domain ----
        rows_o, rows_s, pairs_r = P5H.gen_twoobj(n, seed=38681)
        PAIRS_REF[0] = pairs_r
        CJ_REF[0] = [P5C.COLORS.index(pd['cj']) for pd in pairs_r]
        p_o = [r['prompt'] for r in rows_o]
        print('== retrieval domain ==', flush=True)
        Hwr = capture_domain(model, p_o, w_r)
        sd = float(np.std(Hwr[w_r[0]], axis=0).max())
        nm = float(np.linalg.norm(Hwr[w_r[0]], axis=1).mean())
        sanity[f'retr_L{w_r[0]}'] = dict(std=round(sd, 4), norm=round(nm, 2))
        assert sd > 0 and nm > 5
        ci_idx = [P5C.COLORS.index(r['ci']) for r in rows_o]
        cids = np.array([model.tok.encode(' ' + c,
                                          add_special_tokens=False)[0]
                         for c in P5C.COLORS])
        prof_r = scan_domain(model, p_o, w_r, Hwr,
                             [r['prompt'] for r in rows_s],
                             'si', 'i', ci_idx, sorted(set(ci_idx)), cids)
        floor = P5H.colour_floor(model, rows_o, model.tok)
        floor_r = floor['acc'] if isinstance(floor, dict) else float(floor)
        print(f'floor retrieval: {floor_r}', flush=True)

        # ---- anchors ----
        anchor_ok = True
        if not smoke:
            f_a32 = float(np.mean(prof_a['32']['flip']))
            if abs(f_a32 - ANCHOR_A32) > ANCHOR_TOL:
                anchor_ok = False
            p5ad = json.loads(P5AD_REPORT.read_text(encoding='utf-8'))
            for w in ('31', '32'):
                if prof_r[w]['flip'] != p5ad['per_sample_flip'][w]:
                    anchor_ok = False
                    print(f'-- P5ad anchor mismatch at L{w}', flush=True)
        anchor_ok = anchor_ok and floor_a >= FLOOR_GATE \
            and floor_r >= FLOOR_GATE

        st_a = onset_stats(w_a, prof_a)
        st_r = onset_stats(w_r, prof_r)
        ratio = (st_r['sigma_norm'] / st_a['sigma_norm']
                 if st_a['sigma_norm'] > 0 else 99.0)
        stats = dict(
            arith=dict(sigma_norm=st_a['sigma_norm'],
                       start_rate=st_a['start_rate'], hist=st_a['hist']),
            retrieval=dict(sigma_norm=st_r['sigma_norm'],
                           start_rate=st_r['start_rate'], hist=st_r['hist']),
            spread_ratio=round(float(ratio), 4),
            churn_err=max(st_a['churn_err'], st_r['churn_err']))
        print(f'-- stats {json.dumps(stats)}', flush=True)

        vname = verdict_from(anchor_ok, stats['churn_err'],
                             stats['spread_ratio'])
        body = report(vname,
                      dict(arith={k: dict(cap=v['cap'],
                                          margin_med=v['margin_med'],
                                          flip_mean=round(
                                              float(np.mean(v['flip'])), 4))
                                  for k, v in prof_a.items()},
                           retrieval={k: dict(cap=v['cap'],
                                              margin_med=v['margin_med'],
                                              flip_mean=round(
                                                  float(np.mean(v['flip'])),
                                                  4))
                                      for k, v in prof_r.items()}),
                      stats, dict(arith=floor_a, retrieval=floor_r),
                      sanity, smoke)
        body['per_sample_flip'] = dict(arith={k: v['flip']
                                              for k, v in prof_a.items()},
                                       retrieval={k: v['flip']
                                                  for k, v in prof_r.items()})
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print('GATES: anchor=%s churn=%.3f spread_ratio=%.3f' % (
            anchor_ok, stats['churn_err'], stats['spread_ratio']),
            flush=True)
        return body
    finally:
        model.close()
        gc.collect()


def _nat_logits(model, prompts):
    out = []
    with model.t.no_grad():
        for st in range(0, len(prompts), BATCH):
            xb, ang, mask = prepare(model, prompts[st:st + BATCH])
            xb = forward_blocks(model, xb, ang, mask, 0, N_BLOCKS)
            lg = model.model.lm_head(model.decoder.norm(xb))
            out.append(lg[:, -1].detach().cpu().float().numpy())
    return np.concatenate(out, 0)


def selftest():
    # 1) onset stats: absorbing subset expansion
    windows = (28, 29, 30, 31, 32)
    raw = {'28': [0] * 10, '29': [1] * 3 + [0] * 7,
           '30': [1] * 9 + [0] * 1, '31': [1] * 10, '32': [1] * 10}
    per = {k: dict(flip=v) for k, v in raw.items()}
    st = onset_stats(windows, per)
    assert st['start_rate'] == 1.0 and st['churn_err'] == 0.0
    assert st['hist']['29'] == 3 and st['hist']['30'] == 6 \
        and st['hist']['31'] == 1
    # 2) churn: sample flips at 29 but not at 30
    raw2 = {'28': [0] * 2, '29': [1, 0], '30': [0, 1],
            '31': [1, 1], '32': [1, 1]}
    st2 = onset_stats(windows, {k: dict(flip=v) for k, v in raw2.items()})
    # sample0 onset=29: cdf(30)=1.0 vs flip30 mean=0.5 -> err=0.5
    assert st2['churn_err'] >= 0.4
    # 3) never-started
    st3 = onset_stats(windows, {str(w): dict(flip=[0] * 4)
                                for w in windows})
    assert st3['start_rate'] == 0.0 and st3['sigma_norm'] == 0.0
    # 4) verdict tree
    assert verdict_from(True, 0.0, 0.5) == 'ONSET-NARROW-SUBSET'
    assert verdict_from(True, 0.0, 0.9) == 'ONSET-SHAPE-SIMILAR'
    assert verdict_from(True, 0.0, 0.7) == 'ONSET-SHAPE-MIXED'
    assert verdict_from(True, 0.06, 0.5) == 'ONSET-SHAPE-MIXED'
    assert verdict_from(False, 0.0, 0.5) == 'REPLICATION-DRIFT'
    # 5) report shape
    assert isinstance(report('ONSET-SHAPE-SIMILAR', {}, {}, {}, {}, True),
                      dict)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    elif mode == 'main':
        main(smoke=False)
