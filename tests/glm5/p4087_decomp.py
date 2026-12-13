# P4087 去轴增益分解正式化（P4085 post-hoc 的预注册化）
# gemma-3-4b / P4077-P4085 冻结臂重放 / P-C1 重尾 P-C2 真类词抬升 P-C3 类词常量
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4087_decomp')
A0_ANCHOR = -1.8731522494       # P4077 frozen
DM_ANCHOR = 0.5486492647065057  # P4085 report dm mean
DECILE_SHARE = 0.5              # P-C1
SIGN_GAP = 0.3                  # P-C3
SIGN_MIN = 5                    # of 7 classwords


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(4087)
    # trap-C: synthetic decile share + sign rate
    x = np.concatenate([np.full(9, 1.0), np.zeros(91)])
    pos = x[x > 0]
    k = max(1, int(np.ceil(0.1 * len(x))))
    top = np.sort(x)[-k:]
    share = top.sum() / pos.sum()
    assert abs(share - 1.0) < 1e-9, f'trap-C share {share}'
    sr = (np.array([0.0, 1.0, 0.5, 0.9, 0.1, 0.5, 0.5]) - 0.5)
    n_bimodal = int((np.abs(sr) >= SIGN_GAP).sum())
    assert n_bimodal == 4, f'trap-C sign {n_bimodal}'
    # trap-B: decomposition identity (synthetic, per-row candidate scores)
    lt0 = rng.standard_normal((10, 7))
    ltA = lt0 + rng.standard_normal((10, 7)) * 0.3

    def lsm(L):
        mx = L.max(axis=1, keepdims=True)
        lse = np.log(np.exp(L - mx).sum(axis=1)) + mx[:, 0]
        return L - lse[:, None]

    lp0, lpA = lsm(lt0), lsm(ltA)
    ci = rng.integers(0, 7, 10)
    m0 = np.empty(10)
    mA = np.empty(10)
    ct = np.empty(10)
    cw = np.empty(10)
    for i in range(10):
        s0, sA = lp0[i, ci[i]], lpA[i, ci[i]]
        o0 = np.concatenate([lp0[i, :ci[i]], lp0[i, ci[i] + 1:]])
        oA = np.concatenate([lpA[i, :ci[i]], lpA[i, ci[i] + 1:]])
        l0 = np.log(np.exp(o0 - o0.max()).sum()) + o0.max()
        lA = np.log(np.exp(oA - oA.max()).sum()) + oA.max()
        m0[i], mA[i] = s0 - l0, sA - lA
        ct[i], cw[i] = sA - s0, -(lA - l0)
    assert np.allclose(mA - m0, ct + cw, atol=1e-10), 'trap-B identity'
    log('trap-B/C PASS')
    # trap-A: anchors from frozen reports (no GPU needed)
    import p4085_gmech as P85
    import p4077_gemmascale as P77
    model, prompts_meta, es_rows, u31, Wc, cids = P85.build()
    L0, _, _, _ = P85.run_arm_states(model, prompts_meta, 'none',
                                     None, 0.0, 31)
    mb36 = P77.cloze_margins(L0, es_rows, None)
    log(f'trap-A A0 margin mean={float(np.mean(mb36)):.10f} '
        f'vs {A0_ANCHOR}')
    assert abs(float(np.mean(mb36)) - A0_ANCHOR) < 1e-3, 'trap-A A0'
    model.close()
    log('selftest ALL PASS (trap-A GPU check embedded)')


def run_main():
    log('main begin (gemma replay, 2 arms)')
    import p4085_gmech as P85
    import p4077_gemmascale as P77
    model, prompts_meta, es_rows, u31, Wc, cids = P85.build()
    L0, _, _, hfin0 = P85.run_arm_states(model, prompts_meta, 'none',
                                         None, 0.0, 31)
    LA, _, _, hfinA = P85.run_arm_states(model, prompts_meta, 'axis',
                                         u31, 0.4, 31)
    model.close()
    mb = P77.cloze_margins(L0, es_rows, None)
    ma = P77.cloze_margins(LA, es_rows, None)
    dm = ma - mb
    dm_mean = float(np.mean(dm))
    log(f'dm mean={dm_mean:.10f}')
    assert abs(dm_mean - DM_ANCHOR) < 1e-3, 'dm anchor'
    assert abs(float(np.mean(mb)) - A0_ANCHOR) < 1e-3, 'A0 anchor'

    ci_of = np.array([P77.PARENTS.index(r['g_true'])
                      for r in es_rows for _ in r['rows']])
    rows_flat = np.array([row for r in es_rows for row in r['rows']])
    ent_of = np.array([i for i, r in enumerate(es_rows)
                       for _ in r['rows']])
    cand = np.array(cids)

    def lsm_full(Lrows):
        mx = Lrows.max(axis=1, keepdims=True)
        lse = np.log(np.exp(Lrows - mx).sum(axis=1)) + mx[:, 0]
        return Lrows - lse[:, None]

    # log-softmax over FULL vocab per row (P77 cloze_margins 口径),
    # then per-entity margin from its 7 per-row candidate scores
    lp0 = lsm_full(L0[rows_flat])[:, cand]
    lpA = lsm_full(LA[rows_flat])[:, cand]

    comp_true = np.zeros(len(rows_flat))
    comp_wrong = np.zeros(len(rows_flat))
    for ei, r in enumerate(es_rows):
        j0 = ei * 7
        ci = P77.PARENTS.index(r['g_true'])
        oidx = [k for k in range(7) if k != ci]
        s0 = lp0[j0 + ci, ci]
        sA = lpA[j0 + ci, ci]
        o0 = lp0[[j0 + k for k in oidx], oidx]
        oA = lpA[[j0 + k for k in oidx], oidx]
        l0 = np.log(np.exp(o0 - o0.max()).sum()) + o0.max()
        lA = np.log(np.exp(oA - oA.max()).sum()) + oA.max()
        comp_true[j0:j0 + 7] = sA - s0
        comp_wrong[j0:j0 + 7] = -(lA - l0)
    dm_prompt = dm[ent_of]
    assert np.allclose(dm_prompt, comp_true + comp_wrong, atol=1e-6), \
        'trap-B identity (main)'
    # P-C1 heavy tail
    pos = dm_prompt[dm_prompt > 0]
    k = max(1, int(np.ceil(0.1 * len(dm_prompt))))
    top = np.sort(dm_prompt)[-k:]
    share = float(top.sum() / pos.sum()) if pos.sum() > 0 else 0.0
    med = float(np.median(dm_prompt))
    p_c1 = bool(med <= 0 and share >= DECILE_SHARE)
    # P-C2 true uplift in gained group
    gained = dm_prompt > 0
    ct_g = float(comp_true[gained].mean())
    cw_g = float(comp_wrong[gained].mean())
    p_c2 = bool(ct_g > 0 and abs(ct_g) > abs(cw_g))
    # P-C3 classword-constant displacement
    dh = hfinA.astype(np.float64) - hfin0.astype(np.float64)
    Wc64 = Wc.astype(np.float64)
    Wc64 = Wc64 / np.linalg.norm(Wc64, axis=1, keepdims=True)
    pr = dh[rows_flat] @ Wc64.T
    sign_rates = [(g, float((pr[:, j] > 0).mean()))
                  for j, g in enumerate(P77.PARENTS)]
    n_bim = int(sum(abs(sr - 0.5) >= SIGN_GAP for _, sr in sign_rates))
    p_c3 = bool(n_bim >= SIGN_MIN)
    if p_c1 and p_c2 and p_c3:
        verdict = 'HEAVYTAIL_TRUE_UPLIFT'
    elif p_c1:
        verdict = 'HEAVYTAIL_MIXED'
    else:
        verdict = 'GAIN_BROAD'
    report = {
        'meta': {'phase': 4087, 'model': 'gemma-3-4b-it',
                 'arms': ['none', 'axis@0.4@L31'], 'n_prompts': 252},
        'anchors': {'a0_mean': float(np.mean(mb)),
                    'dm_mean': dm_mean},
        'pc1': {'median_dm': med, 'decile_share': share, 'gate': p_c1,
                'n_gained': int(gained.sum())},
        'pc2': {'true_part_gained': ct_g, 'wrong_sep_gained': cw_g,
                'gate': p_c2},
        'pc3': {'sign_rates': sign_rates, 'n_bimodal': n_bim,
                'gate': p_c3},
        'verdict': verdict}
    json.dump(report, open(os.path.join(RES, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'P-C1={p_c1} (med={med:+.4f} share={share:.2f}) '
        f'P-C2={p_c2} (true={ct_g:+.3f} wrong={cw_g:+.3f}) '
        f'P-C3={p_c3} (n_bim={n_bim}/7)')
    log(f'VERDICT: {verdict}')


if __name__ == '__main__':
    os.makedirs(RES, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        run_selftest()
    else:
        run_main()
