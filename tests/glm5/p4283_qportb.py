# -*- coding: utf-8 -*-
"""P4283 跨模型移植 Stage B:qwen 盲预测 GPU 检验(5 前向).

盲预测(P4282 冻结): Vsh2 pred_rem 乐器 +1.140 / pred_inj 乐器 -1.104;
rand0 惰性对照. PREREG sha 488a60a4.
"""
import os, sys, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]
RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4283_qportb')
P4282D = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4282_qport')
FAMS = ['家电', '乐器', '服装']
SEED = 4283
A0_4282 = 4.9000184535980225
LOGF = os.path.join(RES, 'run_log.txt')

def log(msg):
    line = '[%s] %s' % (time.strftime('%H:%M:%S'), msg)
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')

def run_selftest():
    log('selftest start')
    rng = np.random.default_rng(SEED)
    # trap-A: sign gate on synthetic
    pred = {'a': 1.0, 'b': -2.0}
    obs = {'a': 0.8, 'b': -1.5}
    assert all(np.sign(obs[k]) == np.sign(pred[k]) for k in pred), \
        'trap-A sign'
    # trap-B: ratio window arithmetic
    assert 0.5 <= abs(0.8 / 1.0) <= 2.0 and abs(0.7 / 2.0) < 0.5, \
        'trap-B ratio'
    # trap-C: frozen blind predictions intact
    bl = json.load(open(os.path.join(P4282D, 'blind_predictions.json'),
                        encoding='utf-8'))
    assert bl['u_star'] == 'Vsh2'
    assert abs(bl['pred_rem']['乐器'] - 1.140) < 5e-3 and \
        abs(bl['S_inj']['乐器'] - (-1.104)) < 5e-3, 'trap-C blind'
    # trap-D: census rand0 strongest cell matches PREREG
    r = json.load(open(os.path.join(P4282D, 'report_main.json'),
                       encoding='utf-8'))
    assert abs(r['census']['rand0_inj']['乐器'] - 0.036596) < 1e-4, \
        'trap-D rand cell'
    # trap-E: dose-0 identity is covered by A0 arm (anchor); here
    # intervention operator sanity: removing a unit vector from its own
    # span yields zero projection remainder (algebraic)
    v = rng.standard_normal(32)
    v /= np.linalg.norm(v)
    h = rng.standard_normal(32)
    h2 = h - (h @ v) * v
    assert abs(h2 @ v) < 1e-12, 'trap-E projection'
    log('selftest ALL PASS')

def run_main():
    t0 = time.time()
    import torch
    from kv_bf_qwen14 import Engine
    import p4266_reset as P66
    import p4269_gainscan as P69
    import p4282_qport as P82
    model = Engine()
    pm, ent_seq, e2g, cids = P66.build_cloze(model)
    # directions: Vsh2 from bank; rand0 must match P4282 seed
    Vsh = np.load(os.path.join(P4282D, 'bank_Vsh.npy'))
    rng = np.random.default_rng(4282)
    rands = []
    for i in range(6):
        v = rng.standard_normal(5120)
        rands.append(v / np.linalg.norm(v))
    u = Vsh[2]
    vr = rands[0]
    arms = {
        'rem_Vsh2': [(36, u, 1.0)],
        'inj_Vsh2': [(36, u, -1.0)],
        'rem_rand0': [(36, vr, 1.0)],
        'inj_rand0': [(36, vr, -1.0)],
    }
    L0, _, _ = P82.forward_qwen_capture(model, pm, [])
    m0, ents = P69.margins_of(L0, pm, cids, e2g)
    a0 = float(np.mean(m0))
    dev = abs(a0 - A0_4282)
    log(f'anchor: a0={a0:.10f} dev_vs_4282={dev:.2e}')
    fam_mask = {g: np.array([e2g[e] == g for e in ents]) for g in FAMS}
    results = {'a0': a0, 'dev_vs_4282': dev, 'arms': {}}
    for an, il in arms.items():
        La, _, _ = P82.forward_qwen_capture(model, pm, il)
        ma, _ = P69.margins_of(La, pm, cids, e2g)
        dm = ma - m0
        results['arms'][an] = {
            g: float(dm[fam_mask[g]].mean()) for g in FAMS}
        log(f'{an}: ' + ' '.join(
            f'{g}={results["arms"][an][g]:+.4f}' for g in FAMS))
    model.close()
    json.dump({'meta': {'phase': 'p4283'}, 'results': results},
              open(os.path.join(RES, 'report_raw.json'), 'w',
                   encoding='utf-8'), ensure_ascii=False, indent=1)
    log('raw saved')

    bl = json.load(open(os.path.join(P4282D, 'blind_predictions.json'),
                        encoding='utf-8'))
    pred_rem, pred_inj = bl['pred_rem'], bl['S_inj']
    rem, inj = results['arms']['rem_Vsh2'], results['arms']['inj_Vsh2']
    g_anchor = bool(dev < 1e-6)
    g_sign = bool(all(np.sign(rem[g]) == np.sign(pred_rem[g]) and
                      np.sign(inj[g]) == np.sign(pred_inj[g])
                      for g in FAMS))
    ratio_rem = rem['乐器'] / pred_rem['乐器']
    ratio_inj = inj['乐器'] / pred_inj['乐器']
    g_ratio = bool(0.5 <= abs(ratio_rem) <= 2.0 and
                   0.5 <= abs(ratio_inj) <= 2.0)
    rr = max(abs(results['arms']['rem_rand0']['乐器']),
             abs(results['arms']['inj_rand0']['乐器']))
    g_rand = bool(rr <= 0.3 * abs(rem['乐器']))
    log(f'ratios: rem={ratio_rem:.3f} inj={ratio_inj:.3f} '
        f'rand/pc0={rr / max(abs(rem["乐器"]), 1e-9):.3f}')
    if not g_anchor:
        verdict = 'REPRO_FAIL'
    elif not g_sign:
        verdict = 'QPORT_FAIL'
    elif not g_ratio:
        verdict = 'QPORT_SIGN_ONLY'
    elif not g_rand:
        verdict = 'QPORT_RAND_ACTIVE'
    else:
        verdict = 'QPORT_BLIND_CLOSED'
    log(f'verdict: {verdict} elapsed={time.time() - t0:.1f}s')
    json.dump({'meta': {'phase': 'p4283',
                        'prereg': 'PREREG_v1.md sha 488a60a4ca4b997e'},
               'gates': {'G_ANCHOR': g_anchor, 'G_SIGN': g_sign,
                         'G_RATIO': g_ratio, 'G_RAND': g_rand},
               'ratio_rem': float(ratio_rem),
               'ratio_inj': float(ratio_inj),
               'rand_vs_pc0': float(rr / max(abs(rem['乐器']), 1e-9)),
               'pred': {'rem': pred_rem, 'inj': pred_inj},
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
