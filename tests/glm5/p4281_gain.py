# -*- coding: utf-8 -*-
"""P4281 末层传播算子对 PC0 轴的增益谱(剂量扫描,GPU 5 臂).

GPU: A0 + pc0rm@L33 entry dose{0.25,0.5,1.0} + rand4278rem@d1.
离线: pred_ro(gamma) = margins(hf0 - gamma*(hf0@pc0)pc0) - margins(hf0)
(P4275 hfA0 + P4271 readout 机器);gain = GPU/pred_ro.
PREREG: tests/glm5/result/p4281_gain/PREREG_v1.md (sha 71bd1741...)
"""
import os, sys, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]
RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4281_gain')
P4275D = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4275_collateral')
P4277D = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4277_residual')
P4278D = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4278_pcarrier')

FAMS = ['家电', '乐器', '服装']
DOSES = [0.25, 0.5, 1.0]
A0_1215 = -1.8955500721931458
PC0_FROZEN_D1 = {'家电': -7.882, '乐器': 0.6941, '服装': -4.8644}
LOGF = os.path.join(RES, 'run_log.txt')

def log(msg):
    line = '[%s] %s' % (time.strftime('%H:%M:%S'), msg)
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')

def offline_pred_ro():
    """pred_ro(gamma, fam) from frozen P4275 hfA0 + P4271 machinery."""
    import p4271_signature as P71
    import p4077_gemmascale as P77
    _, e2g, es = P77.cloze_rows()
    W7, norm_w, eps, cids = P71.load_model_arrays()
    rows, gcol = P71.gold_index_vector(es, e2g)
    hf0 = np.load(os.path.join(P4275D, 'states_final.npz'))[
        'hfA0'].astype(np.float64)
    fam = {g: np.array([e2g[e] == g for e in es]) for g in FAMS}
    pc0 = np.load(os.path.join(P4277D, 'pc0.npy')).astype(np.float64)
    m0 = P71.margins_from_h(hf0[rows], W7, norm_w, eps, gcol)
    out = {}
    for a in DOSES:
        h1 = hf0[rows] - a * ((hf0[rows] @ pc0)[:, None] * pc0[None, :])
        m1 = P71.margins_from_h(h1, W7, norm_w, eps, gcol)
        dm = m1 - m0
        out[a] = {g: float(dm[fam[g]].mean()) for g in FAMS}
    return out

# ---------------- selftest ----------------
def run_selftest():
    log('selftest start')
    # trap-A: gate behavior on synthetic dose-response — monotone gate
    # accepts monotone |dm|, rejects non-monotone
    def mono(v):
        return all(v[i + 1] >= v[i] for i in range(len(v) - 1))
    assert mono([1.0, 2.0, 4.0]) and not mono([1.0, 3.0, 2.0]), 'trap-A'

    # trap-B: gain arithmetic — gain = GPU/pred, sign preserved
    gpu, pred = -4.0, -0.8
    assert abs(gpu / pred - 5.0) < 1e-12, 'trap-B gain sign/magnitude'

    # trap-C: pred_ro dose1 服装 reproduces P4278 preview prior −0.91±0.05
    pred = offline_pred_ro()
    log('pred_ro: ' + json.dumps({str(a): {g: round(v, 3) for g, v in
        pred[a].items()} for a in DOSES}, ensure_ascii=False))
    assert abs(pred[1.0]['服装'] - (-0.91)) < 0.05, \
        f'trap-C pred_ro clothing {pred[1.0]["服装"]}'
    # prior gain check: -4.8644 / pred_ro ≈ 5.34 within [3,8]
    g1 = PC0_FROZEN_D1['服装'] / pred[1.0]['服装']
    assert 3.0 <= g1 <= 8.0, f'trap-C prior gain {g1}'

    # trap-D: seed/vector determinism — rand4278.npy frozen reuse
    vr = np.load(os.path.join(P4278D, 'rand4278.npy'))
    assert vr.shape == (2560,) and abs(
        np.linalg.norm(vr) - 1.0) < 1e-6, 'trap-D rand vector'

    # trap-E: frozen reproducibility constant from P4278 report
    r78 = json.load(open(os.path.join(P4278D, 'report_main.json'),
                         encoding='utf-8'))
    a78 = r78['results']['arms']['pc0rm']
    for g in FAMS:
        assert abs(a78[g] - PC0_FROZEN_D1[g]) < 5e-4, \
            f'trap-E {g}'  # PREREG constants rounded to 4 decimals
    log('selftest ALL PASS')

# ---------------- main ----------------
def run_main():
    t0 = time.time()
    import torch
    from kv_bf_gemma3 import Engine
    import p4269_gainscan as P69
    import p4266_reset as P66
    import p4278_pcarrier as P78
    model = Engine()
    pm, ent_seq, e2g, cids = P66.build_cloze(model)
    pc0 = np.load(os.path.join(P4277D, 'pc0.npy')).astype(np.float64)
    vr = np.load(os.path.join(P4278D, 'rand4278.npy')).astype(np.float64)

    L0, _ = P78.forward_dual(model, pm, [])
    m0, ents = P69.margins_of(L0, pm, cids, e2g)
    a0 = float(np.mean(m0))
    dev = abs(a0 - A0_1215)
    log(f'anchor: a0={a0:.10f} dev_vs_1215={dev:.2e}')
    fam_mask = {g: np.array([e2g[e] == g for e in ents]) for g in FAMS}

    arms = {'pc0rm@%s' % a: [(33, pc0, a)] for a in DOSES}
    arms['randrm@1.0'] = [(33, vr, 1.0)]
    results = {'a0': a0, 'dev_vs_1215': dev, 'arms': {}}
    for an, il in arms.items():
        La, _ = P78.forward_dual(model, pm, il)
        ma, _ = P69.margins_of(La, pm, cids, e2g)
        dm = ma - m0
        results['arms'][an] = {
            'dm': dm.tolist(),
            **{g: float(dm[fam_mask[g]].mean()) for g in FAMS}}
        log(f'{an}: ' + ' '.join(
            f'{g}={results["arms"][an][g]:+.4f}' for g in FAMS))
    model.close()
    json.dump({'meta': {'phase': 'p4281'}, 'results': results},
              open(os.path.join(RES, 'report_raw.json'), 'w',
                   encoding='utf-8'), ensure_ascii=False, indent=1)
    log('raw saved')

    # ---- offline gains
    pred = offline_pred_ro()
    gains = {}
    for a in DOSES:
        g_gpu = results['arms'][f'pc0rm@{a}']
        gains[a] = {g: (g_gpu[g] / pred[a][g]
                        if abs(pred[a][g]) > 1e-9 else None)
                    for g in FAMS}
        log(f'gain@{a}: ' + ' '.join(
            f'{g}={gains[a][g]:+.2f}' for g in FAMS))

    # ---- gates
    a1 = results['arms']['pc0rm@1.0']
    repro = max(abs(a1[g] - PC0_FROZEN_D1[g]) for g in FAMS)
    g_anchor = bool(dev < 1e-4 and repro <= 0.5)
    log(f'G_ANCHOR ok={g_anchor} repro_max={repro:.4f}')
    g_gain = bool(3.0 <= gains[1.0]['服装'] <= 8.0)
    log(f'G_GAIN_D1 ok={g_gain} gain={gains[1.0]["服装"]:+.2f}')
    mono_v = [abs(results['arms'][f'pc0rm@{a}']['服装']) for a in DOSES]
    g_mono = bool(all(mono_v[i + 1] >= mono_v[i]
                      for i in range(len(mono_v) - 1)))
    log(f'G_MONO ok={g_mono} |dm|={["%.3f" % v for v in mono_v]}')
    rr = abs(results['arms']['randrm@1.0']['服装'])
    g_rand = bool(rr <= 0.25 * abs(a1['服装']))
    log(f'G_RANDSPEC ok={g_rand} rand={rr:.4f} '
        f'pc0={abs(a1["服装"]):.4f}')

    if not g_anchor:
        verdict = 'REPRO_FAIL'
    elif not g_gain:
        verdict = 'AXIS_GAIN_NONLINEAR'
    elif not g_mono:
        verdict = 'AXIS_GAIN_NONMONOTONIC'
    elif not g_rand:
        verdict = 'GAIN_NOT_AXIS_SPECIFIC'
    else:
        verdict = 'ENTRY_AXIS_LINEAR_GAIN'
    log(f'verdict: {verdict} elapsed={time.time() - t0:.1f}s')

    json.dump({'meta': {'phase': 'p4281',
                        'prereg': 'PREREG_v1.md sha 71bd17412f5451f5'},
               'gates': {'G_ANCHOR': g_anchor, 'G_GAIN_D1': g_gain,
                         'G_MONO': g_mono, 'G_RANDSPEC': g_rand},
               'pred_ro': {str(a): pred[a] for a in DOSES},
               'gains': {str(a): gains[a] for a in DOSES},
               'results': results, 'verdict': verdict,
               'elapsed': time.time() - t0},
              open(os.path.join(RES, 'report_main.json'), 'w',
                   encoding='utf-8'), ensure_ascii=False, indent=1)
    log('report written')

if __name__ == '__main__':
    os.makedirs(RES, exist_ok=True)
    stage = sys.argv[sys.argv.index('--stage') + 1] \
        if '--stage' in sys.argv else 'selftest'
    if stage == 'selftest':
        run_selftest()
    elif stage == 'main':
        run_main()
