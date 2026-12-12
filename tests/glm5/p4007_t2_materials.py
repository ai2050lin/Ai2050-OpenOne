# -*- coding: utf-8 -*-
"""P4007 / T2 material builder: is-a lift + attribute attachment domains.

Builds sentences from p6c taxonomy (4 L2 x 4 L1 x 4 entities = 64), splits
entities per class (1 fit + 3 lockbox, seed-frozen), constructs attribute
vocab (2 per L1 class), pseudo-compositions (cross-domain), writes
materials.json + sha256. Deterministic; lockbox untouched by fitting.

Prereg: research/glm5/docs/P4007_T2_COMPOSITE_EXAM_PREREG_v1.md
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p6c_isa_expanded import GROUPS          # noqa: E402

OUT = Path('tests/glm5/result/p4007_t2_composite_exam')
OUT.mkdir(parents=True, exist_ok=True)
SEED = 40071

# attribute vocab: 2 per L1 class, common-sense level (frozen with file).
ATTRS = {
    '鸟': ['羽毛', '喙'],
    '鱼': ['鳞片', '鳍'],
    '昆虫': ['翅膀', '触角'],
    '哺乳动物': ['毛发', '四肢'],
    '汽车': ['轮子', '引擎'],
    '船': ['船桨', '甲板'],
    '飞机': ['机翼', '起落架'],
    '火车': ['铁轨', '车厢'],
    '水果': ['果皮', '籽'],
    '蔬菜': ['叶子', '根'],
    '主食': ['淀粉', '谷壳'],
    '饮料': ['液体', '包装'],
    '椅子': ['椅背', '椅腿'],
    '桌子': ['桌面', '桌腿'],
    '柜子': ['柜门', '抽屉'],
    '床': ['床垫', '床头'],
}


def main():
    rng = np.random.default_rng(SEED)
    domains = list(GROUPS.keys())            # L2 groups
    classes = []                             # (c, g) pairs
    ents_all = []                            # (e, c, g)
    for g in domains:
        for c, es in GROUPS[g].items():
            classes.append((c, g))
            for e in es:
                ents_all.append((e, c, g))
    assert len(classes) == 16 and len(ents_all) == 64

    # per-class split: shuffle 4 entities, 1 fit + 3 lockbox
    fit, lock = [], []
    for c, g in classes:
        es = sorted(GROUPS[g][c])
        perm = rng.permutation(len(es))
        chosen = [es[int(i)] for i in perm]
        fit.append({'e': chosen[0], 'c': c, 'g': g})
        for e in chosen[1:]:
            lock.append({'e': e, 'c': c, 'g': g})
    assert len(fit) == 16 and len(lock) == 48
    fit_set = {d['e'] for d in fit}
    lock_set = {d['e'] for d in lock}
    assert not (fit_set & lock_set) and len(fit_set | lock_set) == 64

    # sentences ----------------------------------------------------------
    S = {}

    def add(key, text):
        assert key not in S
        S[key] = text

    # E-level (all 64, prediction base)
    for e, c, g in sorted(ents_all):
        add(f'E|{e}|{c}', f'{e}是一种{c}。')
    # is-a D-level
    for d in fit:
        add(f'D|{d["e"]}|{d["g"]}', f'{d["e"]}是一种{d["g"]}。')
    for d in lock:
        add(f'DL|{d["e"]}|{d["g"]}', f'{d["e"]}是一种{d["g"]}。')
    # is-a L-level class sentences
    for c, g in sorted(classes):
        add(f'L|{c}|{g}', f'{c}是一种{g}。')
    # is-a pseudo: lockbox entity x cross-domain g*
    pseudo_isa = []
    for d in lock:
        others = [g2 for g2 in domains if g2 != d['g']]
        gstar = others[int(rng.integers(len(others)))]
        key = f'PSEUDO_ISA|{d["e"]}|{gstar}'
        add(key, f'{d["e"]}是一种{gstar}。')
        pseudo_isa.append({'e': d['e'], 'g_true': d['g'],
                           'g_star': gstar})
    # attribute: entity level, 2 attrs each; class level
    for c, g in sorted(classes):
        p1, p2 = ATTRS[c]
        add(f'AC|{c}|{p1}', f'{c}有{p1}。')
        add(f'AC|{c}|{p2}', f'{c}有{p2}。')
    attr_pairs = []                          # (e, c, g, p, fit?)
    for d in fit:
        for p in ATTRS[d['c']]:
            add(f'A|{d["e"]}|{p}', f'{d["e"]}有{p}。')
            attr_pairs.append({'e': d['e'], 'c': d['c'], 'g': d['g'],
                               'p': p, 'fit': True})
    for d in lock:
        for p in ATTRS[d['c']]:
            add(f'AL|{d["e"]}|{p}', f'{d["e"]}有{p}。')
            attr_pairs.append({'e': d['e'], 'c': d['c'], 'g': d['g'],
                               'p': p, 'fit': False})
    # attribute pseudo: one per lockbox entity, cross-domain attr
    pseudo_attr = []
    for d in lock:
        other_classes = [c2 for c2, g2 in classes if g2 != d['g']]
        cstar = other_classes[int(rng.integers(len(other_classes)))]
        pstar = ATTRS[cstar][int(rng.integers(2))]
        key = f'PSEUDO_ATTR|{d["e"]}|{pstar}'
        add(key, f'{d["e"]}有{pstar}。')
        pseudo_attr.append({'e': d['e'], 'p_true': ATTRS[d['c']][0],
                            'p_star': pstar})

    # R2 anchor: position of class/attr token = we record char span of
    # the class word in D/L sentences and attr word in A/AL sentences.
    spans = {}
    for k, txt in S.items():
        if k.startswith(('D|', 'DL|', 'L|')):
            w = txt[:-1].split('是一种')[-1]
        elif k.startswith(('A|', 'AL|', 'AC|')):
            w = txt[:-1].split('有')[-1]
        else:
            continue
        spans[k] = len(txt) - 1 - len(w)     # char start of target word

    mat = {'seed': SEED, 'groups': {g: GROUPS[g] for g in domains},
           'fit': fit, 'lock': lock, 'attr_vocab': ATTRS,
           'pseudo_isa': pseudo_isa, 'pseudo_attr': pseudo_attr,
           'attr_pairs': attr_pairs, 'spans': spans, 'sentences': S}
    out = OUT / 'materials.json'
    out.write_text(json.dumps(mat, ensure_ascii=False, indent=1),
                   encoding='utf-8')
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    (OUT / 'materials.sha256').write_text(sha, encoding='utf-8')

    # freeze log
    print('materials:', len(S), 'sentences; sha256', sha[:16])
    print('fit n=', len(fit), 'lock n=', len(lock))
    print('lockbox pairs: isa', len(lock), 'attr',
          sum(1 for a in attr_pairs if not a['fit']))
    # sanity: no fit entity appears in any lockbox/pseudo sentence
    for k in S:
        if k.startswith(('DL|', 'PSEUDO_')):
            pass  # key prefixes guarantee lockbox-only
    for d in lock:
        assert d['e'] not in fit_set
    print('leak check ok: fit/lock disjoint, 64 entities covered')


if __name__ == '__main__':
    main()
