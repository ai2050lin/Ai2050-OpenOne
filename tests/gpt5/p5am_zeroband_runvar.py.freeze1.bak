# -*- coding: utf-8 -*-
"""P5am (Phase 3906): zero-band run-to-run variance delimitation.

P5ag (3894) observed that flip in the margin-zero band (onset climbing
region) is sensitive to bf16 cross-process numerical paths (+-0.05) while
far-from-band windows reproduce bit-exact. This phase quantifies it:
R independent processes each run the full capture+patch protocol on the
retrieval onset windows, recording per-window flip and margin; the
jitter band is delimited by cross-run ranges.

One process = one run (invoked with `run`); `merge` aggregates all runs.

Prereg: research/glm5/docs/P5AM_ZEROBAND_RUNVAR_PREREG_v1.md
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

import arith_p5f_glm9_bandmap as P5F   # noqa: E402  (forward_src_last)
import arith_p5h_glm9_twoobj as P5H    # noqa: E402  (gen_twoobj, colour_floor)
import arith_p5x_glm9_dualwin as P5X   # noqa: E402  (capture_nat)
from unaided_colour_p5c_glm9_attn_face import COLORS  # noqa: E402
from unaided_colour_p3m_glm9_patchwin import (  # noqa: E402
    colour_space, prepare, forward_blocks, BATCH)
from kv_bf_glm9 import Engine  # noqa: E402

OUT = REPO / 'tests/gpt5/result/p5am_zeroband_runvar'
SEED = 38681
N = 200
N_BLOCKS = 40
WINDOWS = (24, 26, 28, 29, 30, 31, 32)
FLOOR_GATE = 0.8
STABLE_RANGE = 0.01
JITTER_RANGE = 0.02
R_RUNS = 5


def run_pass(run_id):
    OUT.mkdir(parents=True, exist_ok=True)
    rows_o, rows_s, pairs = P5H.gen_twoobj(N, seed=SEED)
    model = Engine()
    try:
        tok = model.tok
        p_orig = [r['prompt'] for r in rows_o]
        p_src = [r['prompt'] for r in rows_s]
        ci_idx = [COLORS.index(r['ci']) for r in rows_o]
        cids = np.array([tok.encode(' ' + c, add_special_tokens=False)[0]
                         for c in COLORS])

        Hn, LG_nat = P5X.capture_nat(model, p_orig, WINDOWS)
        for w in WINDOWS:
            sd = float(np.std(Hn[w], axis=0).max())
            nm = float(np.linalg.norm(Hn[w], axis=1).mean())
            assert sd > 0 and nm > 5, (w, sd, nm)
        floor = P5H.colour_floor(model, rows_o, tok)
        f_acc = floor['acc'] if isinstance(floor, dict) else float(floor)
        assert f_acc >= FLOOR_GATE, f_acc

        Hsrc = {w: P5F.forward_src_last(model, p_src, w) for w in WINDOWS}
        V_by_w = {w: colour_space(Hn[w], ci_idx, classes=sorted(set(ci_idx)))
                  for w in WINDOWS}

        def flip_margin_at(w, D=None):
            import torch
            if D is None:
                V = V_by_w[w]
                D = np.stack([V @ (V.T @ (Hsrc[w][pd['si']]
                                          - Hn[w][pd['i']]))
                              for pd in pairs])
            LG = []
            with model.t.no_grad():
                for st in range(0, len(p_orig), BATCH):
                    xb, ang, mask = prepare(
                        model, p_orig[st:st + BATCH])
                    xb = forward_blocks(model, xb, ang, mask, 0, w + 1)
                    # patch last position per row
                    for row in range(xb.shape[0]):
                        gi = st + row
                        dv = torch.tensor(
                            np.asarray(D[gi], dtype=np.float32),
                            dtype=xb.dtype, device='cuda')
                        xb[row, -1] = xb[row, -1] + dv
                    xb = forward_blocks(model, xb, ang, mask, w + 1,
                                        N_BLOCKS)
                    lg = model.model.lm_head(model.decoder.norm(xb))
                    LG.append(lg[:, -1].detach().cpu().float().numpy())
            LG = np.concatenate(LG, 0)
            fls, mgs = [], []
            for row, pd in enumerate(pairs):
                sub = LG[row, cids]
                a, b = COLORS.index(pd['ci']), COLORS.index(pd['cj'])
                fls.append(int(int(np.argmax(sub)) == b))
                mgs.append(float(sub[a] - sub[b]))
            return (round(float(np.mean(fls)), 6),
                    round(float(np.median(mgs)), 4), LG)

        res = {'floor': round(f_acc, 4), 'windows': {}}
        for w in WINDOWS:
            f, m, _ = flip_margin_at(w)
            res['windows'][str(w)] = dict(flip=f, margin=m)
            print(f'-- L{w}: flip {f:.4f} margin {m:.4f}', flush=True)
        # within-process determinism check on L30
        f2, m2, _ = flip_margin_at(30)
        res['repeat_L30'] = dict(flip=f2, margin=m2,
                                 identical=(f2 == res['windows']['30']['flip']
                                            and m2 == res['windows']
                                            ['30']['margin']))
        print(f'-- repeat L30 identical={res["repeat_L30"]["identical"]}',
              flush=True)
        (OUT / f'run{run_id}.json').write_text(
            json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
        return res
    finally:
        model.close()
        gc.collect()


def merge():
    runs = []
    for k in range(R_RUNS):
        p = OUT / f'run{k}.json'
        assert p.exists(), p
        runs.append(json.loads(p.read_text(encoding='utf-8')))
    flips = {w: [r['windows'][w]['flip'] for r in runs] for w in
             map(str, WINDOWS)}
    margins = {w: [r['windows'][w]['margin'] for r in runs] for w in
               map(str, WINDOWS)}
    table = {}
    for w in map(str, WINDOWS):
        rng = max(flips[w]) - min(flips[w])
        table[w] = dict(flip_mean=round(float(np.mean(flips[w])), 4),
                        flip_min=min(flips[w]), flip_max=max(flips[w]),
                        range=round(rng, 4),
                        margin_mean=round(float(np.mean(margins[w])), 4),
                        jitter='STABLE' if rng <= STABLE_RANGE
                        else ('JITTER' if rng > JITTER_RANGE else 'GRAY'))
    det = all(r['repeat_L30']['identical'] for r in runs)
    band = [w for w, v in table.items() if v['jitter'] == 'JITTER']
    verdict = ('MACHINERY-FAIL' if not det else
               'BAND-LOCALIZED' if len(band) < len(table)
               and all(table[str(w)]['jitter'] in ('STABLE', 'GRAY')
                       for w in (24, 32)) else 'JITTER-GLOBAL')
    body = dict(verdict=verdict, phase=3906, runs=R_RUNS,
                prereg='P5AM_ZEROBAND_RUNVAR_PREREG_v1.md',
                table=table, jitter_windows=band,
                within_process_deterministic=det)
    (OUT / 'report.json').write_text(
        json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(table, indent=1), flush=True)
    print(f'jitter windows: {band}', flush=True)
    print(f'VERDICT: {verdict}', flush=True)
    return body


def selftest():
    # verdict logic
    det = True
    tab = {'24': {'jitter': 'STABLE'}, '32': {'jitter': 'STABLE'},
           '29': {'jitter': 'JITTER'}, '30': {'jitter': 'JITTER'},
           '26': {'jitter': 'STABLE'}, '28': {'jitter': 'STABLE'},
           '31': {'jitter': 'STABLE'}}
    band = [w for w, v in tab.items() if v['jitter'] == 'JITTER']
    assert det and len(band) < len(tab) and all(
        tab[w]['jitter'] in ('STABLE', 'GRAY') for w in ('24', '32'))
    # range classification
    assert (max([0.15, 0.16, 0.14]) - min([0.15, 0.16, 0.14])) <= 0.02
    assert (max([0.15, 0.26]) - min([0.15, 0.26])) > 0.02
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'merge':
        merge()
    elif mode.startswith('run'):
        rid = int(mode.split(':')[1]) if ':' in mode else 0
        run_pass(rid)
    else:
        raise SystemExit(f'unknown mode {mode}')
