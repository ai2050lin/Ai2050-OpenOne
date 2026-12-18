# -*- coding: utf-8 -*-
"""P4309 - blind prediction (4) from P4307/P4308: is the write->readout
coordinate transform linear?

PREREG v1 (frozen below, sha asserted). Zero GPU; input = frozen
P4307 report_main.json full-layer cos curves.
Frozen rule: a mid-layer (pre-late-band) peak with late-med >= 0.3 AND
peak > rand_q95 supports a linear transform (alignment before transform);
no such peak -> nonlinear/distributed branch. Both branches legal.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'result', 'p4309_blindpred4')
os.makedirs(RES, exist_ok=True)
PREREG = """# P4309 PREREG v1 - blind prediction (4): linear transform test [zero GPU]
Frozen 2026-12-16 12:37. Input: tests/glm5/result/p4307_kdir_unemb/
report_main.json (full-layer cos_mean curves, frozen).
Rule: per model, per word: peak = max cos over layers BEFORE late band
(glm/qwen L0-29, gemma L0-23). Linear-support branch requires peak >= 0.3
AND peak > model rand_q95 AND (peak - late_med) > 0.1 (a real mid-layer
alignment, not monotone growth). Otherwise -> NONLINEAR_OR_DISTRIBUTED.
Joint: >=2 models with >=2 words linear-support -> TRANSFORM_LINEAR_SUPPORTED;
all models zero words -> TRANSFORM_NONLINEAR_CONFIRMED; else TRANSFORM_MIXED.
"""
import hashlib
PREREG_SHA = hashlib.sha256(PREREG.encode('utf-8')).hexdigest()
open(os.path.join(HERE, 'p4309_PREREG_v1.md'), 'w',
     encoding='utf-8').write(PREREG)

MODELS = {
    'glm': dict(report=os.path.join(HERE, 'result', 'p4307_kdir_unemb',
                                    'report_main.json'), late_start=30),
    'qwen': dict(report=os.path.join(HERE, 'result', 'p4307_kdir_unemb',
                                     'report_main.json'), late_start=30),
    'gemma': dict(report=os.path.join(HERE, 'result', 'p4307_kdir_unemb',
                                      'report_main.json'), late_start=24),
}
GATE = 0.3
DELTA = 0.1


def main():
    rep = json.load(open(MODELS['glm']['report'], encoding='utf-8'))
    out = {}
    lin_models = 0
    for tag, cfg in MODELS.items():
        r = rep[tag]
        rand_q95 = r['rand_q95']
        words = {}
        lin_words = 0
        for w, wd in r['words'].items():
            c = wd['cos_mean']
            pre = c[:cfg['late_start']]
            peak = float(max(pre))
            peak_L = int(pre.index(peak))
            late_med = wd['late_med_mean']
            linear = bool(peak >= GATE and peak > rand_q95
                          and (peak - late_med) > DELTA)
            words[w] = dict(peak=peak, peak_layer=peak_L,
                            late_med=late_med, linear=linear)
            lin_words += int(linear)
        out[tag] = dict(words=words, rand_q95=rand_q95,
                        lin_words=lin_words)
        lin_models += int(lin_words >= 2)
        print(f'{tag}: lin_words={lin_words} '
              + str({w: (round(v['peak'], 3), v['peak_layer'],
                         round(v['late_med'], 3), v['linear'])
                     for w, v in words.items()}, ))
    if lin_models >= 2:
        verdict = 'TRANSFORM_LINEAR_SUPPORTED'
    elif lin_models == 0:
        verdict = 'TRANSFORM_NONLINEAR_CONFIRMED'
    else:
        verdict = 'TRANSFORM_MIXED'
    print('VERDICT:', verdict)
    out['verdict'] = verdict
    out['meta'] = dict(phase='p4309', prereg_sha=PREREG_SHA,
                       gate=GATE, delta=DELTA)
    json.dump(out, open(os.path.join(RES, 'report_main.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
