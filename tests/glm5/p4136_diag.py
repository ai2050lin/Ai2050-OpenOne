"""P4136 diagnostic annex: why did operator transfer fail?

Runs after the frozen main (verdict OPERATOR_TRANSFER_FAIL). Captures the
same 352 sentences with states saved, then:
  D1. in-sample operator fit quality (cos(op(h)-h, delta_i) on seen rows)
  D2. leave-one-out transfer within the seen set
  D3. delta h-dependence: pairwise cos of per-base deltas per operator
  D4. fitting-free behavioral additivity on lockbox:
      cos(delta_composed_act, delta_single1_act + delta_single2_act)
  D5. delta norm vs state norm ratios.
Model: qwen3-14b (same engine/capture as frozen main).
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.getcwd(), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4136_d2_exam as M

RES = M.RES
ROW = M.ROW_MAIN
log = M.log


def cos(a, b):
    return M.cos(a, b)


def main():
    from kv_bf_qwen14 import Engine
    t0 = time.time()
    model = Engine()
    mat = M.build_materials(model.tok)
    M.ALLOWED_MID = M._init_allowed(mat)
    fails = M.check_frames(model.tok, mat)
    assert not fails

    seen_keys = ('base_sg', 'base_pl', 'pol_sg', 'pol_pl', 'tense_sg',
                 'tense_pl', 'disc_sg', 'disc_pl', 'num')
    seen_texts, seen_idx = [], {}
    for k in seen_keys:
        seen_idx[k] = list(range(len(seen_texts),
                                 len(seen_texts) + len(mat['seen'][k])))
        seen_texts += mat['seen'][k]
    lock_texts, lock_idx = [], []
    for item in mat['lockbox']:
        start = len(lock_texts)
        for k in ('base', 'single_r1', 'single_r2', 'composed'):
            lock_texts.append(item['texts'][k])
        lock_idx.append({'base': start, 'single_r1': start + 1,
                         'single_r2': start + 2, 'composed': start + 3})
    st = M.capture(model, seen_texts + lock_texts, batch=16)
    np.save(os.path.join(RES, 'states_diag.npy'),
            st.astype(np.float16))
    log(f'capture done {time.time() - t0:.0f}s; states saved')

    S = st[:, ROW]

    # fit operators exactly as frozen main
    ops = {}
    base_sg, base_pl = seen_idx['base_sg'], seen_idx['base_pl']
    Xs = S[base_sg]
    ops['NUM'] = M.fit_operator(Xs, S[seen_idx['num']] - Xs)
    for name in ('POL', 'TENSE', 'DISC'):
        idx_x = base_sg[:16] + base_pl
        key = name.lower()
        idx_y = seen_idx[f'{key}_sg'][:16] + seen_idx[f'{key}_pl']
        Xs = S[idx_x]
        ops[name] = M.fit_operator(Xs, S[idx_y] - Xs)

    diag = {'row': ROW}
    # D1/D2: in-sample and LOO fit quality per operator
    def fit_pairs(name):
        if name == 'NUM':
            return base_sg, seen_idx['num']
        key = name.lower()
        return (base_sg[:16] + base_pl,
                seen_idx[f'{key}_sg'][:16] + seen_idx[f'{key}_pl'])
    for name in ('POL', 'TENSE', 'NUM', 'DISC'):
        ix, iy = fit_pairs(name)
        X, D = S[ix], S[iy] - S[ix]
        n = len(ix)
        ins = [cos(ops[name](S[i]) - S[i], D[k]) for k, i in enumerate(ix)]
        loo = []
        for k in range(n):
            m = [j for j in range(n) if j != k]
            op_k = M.fit_operator(X[m], D[m])
            loo.append(cos(op_k(S[ix[k]]) - S[ix[k]], D[k]))
        # delta cross-similarity (h-dependence)
        dn = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-12)
        cc = dn @ dn.T
        pw = cc[np.triu_indices(n, 1)]
        diag[f'D1_{name}'] = {'in_sample_cos_med': float(np.median(ins)),
                              'loo_cos_med': float(np.median(loo)),
                              'delta_pairwise_cos_med':
                                  float(np.median(pw)),
                              'delta_pairwise_cos_q90':
                                  float(np.quantile(pw, 0.90)),
                              'delta_norm_med':
                                  float(np.median(np.linalg.norm(D, axis=1))),
                              'state_norm_med':
                                  float(np.median(np.linalg.norm(
                                      S[ix], axis=1)))}
        log(f"D1[{name}] in-sample={np.median(ins):.3f} "
            f"LOO={np.median(loo):.3f} "
            f"delta-pw-cos={np.median(pw):.3f}")
    # D4: fitting-free additivity on lockbox
    d4 = []
    for item, ix in zip(mat['lockbox'], lock_idx):
        h0 = S[ix['base']]
        d1 = S[ix['single_r1']] - h0
        d2 = S[ix['single_r2']] - h0
        dc = S[ix['composed']] - h0
        d4.append({'noun': item['noun'], 'r1': item['r1'], 'r2': item['r2'],
                   'cos_act_add': cos(dc, d1 + d2),
                   'cos_act_d1': cos(dc, d1), 'cos_act_d2': cos(dc, d2),
                   'cos_d1_d2': cos(d1, d2),
                   'norm_ratio': float(np.linalg.norm(dc)
                                       / (np.linalg.norm(d1)
                                          + np.linalg.norm(d2) + 1e-9))})
    a = np.array([x['cos_act_add'] for x in d4])
    diag['D4_free_additivity'] = {
        'cos_med': float(np.median(a)), 'cos_mean': float(a.mean()),
        'sign_agree': float((np.array([x['cos_act_add'] for x in d4])
                             > 0).mean()),
        'd1_d2_cos_med': float(np.median([x['cos_d1_d2'] for x in d4])),
        'norm_ratio_med': float(np.median(
            [x['norm_ratio'] for x in d4])),
        'per_item': d4}
    log(f"D4 free additivity: cos_med={np.median(a):.3f} "
        f"agree={(a > 0).mean():.3f} "
        f"d1_d2_cos={np.median([x['cos_d1_d2'] for x in d4]):.3f}")
    with open(os.path.join(RES, 'report_diag.json'), 'w',
              encoding='utf-8') as f:
        json.dump(diag, f, ensure_ascii=False, indent=1)
    log('diag report saved')


if __name__ == '__main__':
    main()
    with open(os.path.join(RES, 'run_log_diag.txt'), 'w',
              encoding='utf-8') as f:
        f.write('\n'.join(log_lines))
