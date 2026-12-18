# P4364 supp — 全三轴×类对对齐矩阵（登记性补充，闭合 P4363 吸引子）
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'gpt5')]
import numpy as np  # noqa: E402
import p4319_m2_xmaterial as P19  # noqa: E402

P38 = os.path.join(HERE, 'result', 'p4338_gen_rule2')
P40 = os.path.join(HERE, 'result', 'p4340_src_dm')
RES = os.path.join(HERE, 'result', 'p4364_axis_stability')
CLS_WORDS = ['水果', '动物', '家电']
MAIN_AXIS = {'qwen': 0, 'gemma': 1}
PAIRS = [(a, b) for a in CLS_WORDS for b in CLS_WORDS if a != b]

for model in ('qwen', 'gemma'):
    nl = P19.LAYERS_BY_MODEL[model]
    U_fr, _ = P19.source_subspaces(model, nl - 1)
    raw = np.load(os.path.join(P40, f'raw_{model}.npz'))
    ks = raw['ks'].astype(np.int64)
    kd = raw['kd'].astype(np.int64)
    tab = {}
    for si in range(5):
        z = np.load(os.path.join(P38, f'states_{model}_step{si}.npz'))
        Hr = z['Hr'].astype(np.float64)
        Hd = z['Hd'].astype(np.float64)
        row = {}
        for a, b in PAIRS:
            m = (ks == CLS_WORDS.index(a)) & (kd == CLS_WORDS.index(b))
            cd = Hd[m].mean(0) - Hr[m].mean(0)
            cd /= np.linalg.norm(cd)
            row[f'{a}->{b}'] = [round(float(abs(np.dot(cd, U_fr[k]))), 4)
                                for k in range(3)]
        tab[si] = row
        ja = MAIN_AXIS[model]
        best = max(row, key=lambda k: row[k][ja])
        print(f'{model} step{si}: main_axis{ja} argmax_pair={best} '
              f'cos={row[best][ja]}')
    rep = json.load(open(os.path.join(RES, f'report_{model}.json'),
                         encoding='utf-8'))
    rep['pair_axis_full3'] = {str(k): v for k, v in tab.items()}
    json.dump(rep, open(os.path.join(RES, f'report_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1,
              default=str)
    print(f'{model}: report updated with pair_axis_full3')
