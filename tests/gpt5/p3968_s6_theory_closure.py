# -*- coding: utf-8 -*-
"""P3968 (S6/Stage-D): theory closure — cross-model coefficient master
table. Reads all D-line report.json artifacts, cross-checks anchor
invariants, emits MASTER_TABLE (json+md). CPU only, no GPU.
Prereg: research/glm5/docs/P3968_S6_THEORY_CLOSURE_PREREG_v1.md
"""
import json
import sys
from pathlib import Path

sys.path[:0] = ['tests/gpt5']
R = Path('tests/gpt5/result')
OUT = R / 'p3968_s6_theory_closure'


def load(name):
    return json.loads((R / name / 'report.json').read_text(
        encoding='utf-8'))


def round4(x):
    return round(float(x), 4)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    r54 = load('p3954_s3_bias_register')
    r55 = load('p3955_s35_value_precision')
    r59 = load('p3959_s4_stagec')
    r62 = load('p3962_d2_qwen14_cross')
    r63 = load('p3963_d3_compensation')
    r64 = load('p3964_d4_dose_hetero')
    r65 = load('p3965_d5_offset_inject')
    r66 = load('p3966_d6_sent_offset')
    r67 = load('p3967_d7_direction_terrain')

    checks = []
    # ---- anchor invariants ----
    g_nat = round4(r54['A']['neutral']['NAT']['loss'])
    checks.append(('S6a1 GLM NAT frozen', g_nat, abs(g_nat - 4.0336) < 5e-4))
    g_d54 = round4(r54['A']['neutral']['KO16']['loss'] - g_nat)
    checks.append(('S6a2 GLM d(KO16)@3954', g_d54, abs(g_d54 + 0.1078) < 5e-4))
    g_d55 = round4(r55['B']['verdict']['d_ko_a'])
    checks.append(('S6a3 GLM d(KO16)@3955', g_d55, abs(g_d55 + 0.1078) < 5e-4))
    g_d63 = round4(r63['G_loss']['d'])
    checks.append(('S6a4 GLM d(KO16)@3963', g_d63, abs(g_d63 + 0.1078) < 5e-4))
    g_d67 = round4(r67['G_d']['KO16'])
    checks.append(('S6a5 GLM d(KO16)@3967', g_d67, abs(g_d67 + 0.1078) < 5e-4))
    q_d65 = round4(r65['Q_d']['KO16'])
    q_d66 = round4(r66['Q_d']['KO16'])
    q_d67 = round4(r67['Q_d']['KO16'])
    checks.append(('S6b1 Qwen d(KO16) 3965/66/67 consistent',
                   [q_d65, q_d66, q_d67],
                   max(q_d65, q_d66, q_d67) - min(q_d65, q_d66, q_d67)
                   < 5e-4))
    # ---- master table rows ----
    T = {}
    T['R01_pos0_hh'] = dict(glm_l4=round4(r54['A']['V']),
                            qwen_l6=8128.0,
                            src_glm='3954 A.V', src_qwen='3962 P1 diag')
    n54 = r54['A']['neutral']
    T['R02_glm_dose'] = {k: round4(n54[k]['loss'] - g_nat)
                         for k in ('KO1', 'KO4', 'KO16', 'KO64',
                                   'KO16-RAND')}
    T['R03_qwen_dose'] = {k: round4(r64['Q_d'][k])
                          for k in ('KO1', 'KO2', 'KO4', 'KO8', 'KO16',
                                    'KO32', 'R17_32', 'KO16RAND')}
    T['R04_top4_share'] = dict(glm=round4(r59['A']['d_top4']),
                               qwen_top1=round4(r64['Q_d']['KOr1']))
    T['R05_singles_neg'] = dict(qwen_neg=r64['Q_neg_singles'],
                                S4=round4(r64['Q_S4']))
    comp = r63['Q_comp']
    T['R06_disp_curve'] = dict(
        glm_late=round4(r63['G_comp']['D_KO16'][-1]),
        glm_peak=round4(max(r63['G_comp']['D_KO16'])),
        qwen_late=round4(comp['D_KO16'][-1]),
        qwen_peak=round4(max(comp['D_KO16'])))
    T['R07_carrier'] = dict(glm_mlp_share='0.898 (3964 G_attr L30-39)',
                            qwen='late MLP increment reverse-signed')
    T['R08_offset_layer'] = dict(glm_l36=round4(r65['G_d']['KO16+OFF36']),
                                 qwen_l37=round4(r65['Q_d']['KO16+OFF37']),
                                 qwen_l38=round4(r65['Q_d']['KO16+OFF38']))
    T['R09_direction_3arm'] = dict(
        glm=dict(off=round4(r66['G_d']['KO16+OFF36']),
                 rand=round4(r66['G_d']['KO16+RAND36']),
                 shuf=round4(r66['G_d']['KO16+SHUF36'])),
        qwen=dict(off=round4(r66['Q_d']['KO16+OFF38']),
                  rand=round4(r66['Q_d']['KO16+RAND38']),
                  shuf=round4(r66['Q_d']['KO16+SHUF38'])))
    am = r67['angle_means']
    T['R10_angle_tuning'] = dict(
        qwen_near_far=[am['qwen_near'], am['qwen_far']],
        glm_near_far=[am['glm_near'], am['glm_far']],
        mirror=dict(glm=am['mirror_g'], qwen=am['mirror_q']))
    T['R11_dose_V'] = {a: round4(r67['Q_d'][f'KO16+OFFa{a}'])
                       for a in ('0.25', '0.5', '1.0', '2.0')}
    T['R12_rand_family'] = r67['rand_family']
    T['R13_delta_units'] = dict(
        glm_kod16=round4(r67['G_d']['KO16+KOd16@36']),
        glm_rand=round4(r67['G_d']['KO16+KORAND16@36']),
        qwen_kod16=round4(r66['Q_d']['KO16+KOd16@37']),
        qwen_rand=round4(r66['Q_d']['KO16+KORAND16@37']))
    gen_a = r59['A']['gen']
    T['R14_gen_rewrite'] = dict(
        glm_3959='81.25% traj rewrite (3959)',
        glm_3960_crn='92% vs 28% (T=0.7)',
        qwen_3962='59.4% vs 10.9% (greedy)',
        qwen_3963_crn='79.7% vs 18.8% (T=0.7)')
    T['R15_nf4'] = dict(hh_pos0=8064.0, net_d=0.0001,
                        src='3963 Q_nf4 + diag')
    crn = r63['Q_crn']
    T['R16_qwen_crn_gen_ce'] = {
        k: round4(crn[k]['ce']) if isinstance(crn.get(k), dict) else None
        for k in ('NAT-T0.7', 'KO16-T0.7', 'KO16RAND-T0.7')}
    # ---- gate checks on table ----
    d02 = T['R02_glm_dose']
    checks.append(('S6c1 GLM dose peak=KO4', d02['KO4'],
                   d02['KO4'] < d02['KO1'] and d02['KO4'] < d02['KO16']))
    d03 = T['R03_qwen_dose']
    checks.append(('S6c2 Qwen dose peak=KO4', d03['KO4'],
                   d03['KO4'] > d03['KO1'] and d03['KO4'] > d03['KO16']))
    checks.append(('S6c3 direction separation both models',
                   T['R09_direction_3arm'],
                   abs(T['R09_direction_3arm']['glm']['off']
                       - T['R09_direction_3arm']['glm']['rand']) > 0.03
                   and abs(T['R09_direction_3arm']['qwen']['off']
                           - T['R09_direction_3arm']['qwen']['rand']) > 0.03))
    checks.append(('S6c4 angle tuning sharp both',
                   T['R10_angle_tuning'],
                   am['qwen_near'] < am['qwen_far']
                   and am['glm_near'] < am['glm_far']))
    checks.append(('S6c5 delta-unit polarity opposite sign effect',
                   T['R13_delta_units'],
                   T['R13_delta_units']['glm_kod16'] > T['R13_delta_units']
                   ['glm_rand'] and T['R13_delta_units']['qwen_kod16']
                   > T['R13_delta_units']['qwen_rand']))
    checks.append(('S6c6 mirror asymmetry GLM', am['mirror_g'],
                   am['mirror_g'] > am['mirror_q'] + 0.5))
    res = dict(t_start=__import__('time').strftime('%Y-%m-%d %H:%M:%S'),
               checks=[dict(name=n, value=v, ok=bool(o))
                       for n, v, o in checks],
               verdict=('ALL-CHECKS-PASS' if all(o for _, _, o in checks)
                        else 'CHECKS-FAILED'),
               master_table=T)
    res['t_end'] = __import__('time').strftime('%Y-%m-%d %H:%M:%S')
    (OUT / 'master_table.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    lines = ['# P3968 跨模系数总表（自动聚合自 report.json）', '']
    for k, v in T.items():
        lines.append(f'## {k}')
        lines.append('```json')
        lines.append(json.dumps(v, ensure_ascii=False, indent=1))
        lines.append('```')
        lines.append('')
    lines.append('## 校验')
    for n, v, o in checks:
        lines.append(f'- [{"PASS" if o else "FAIL"}] {n} = {v}')
    (OUT / 'MASTER_TABLE.md').write_text('\n'.join(lines),
                                         encoding='utf-8')
    print('verdict:', res['verdict'])
    for n, v, o in checks:
        print(f'  [{"PASS" if o else "FAIL"}] {n} = {v}')
    return res


if __name__ == '__main__':
    main()
