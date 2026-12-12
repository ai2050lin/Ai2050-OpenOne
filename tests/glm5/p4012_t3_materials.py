# -*- coding: utf-8 -*-
"""P4012 / T3 material builder: three NEW domains (frozen lockbox).

New taxonomy (not in p6c): 服装/家电/乐器, 4 classes x 4 entities each
(48 entities). Per-class split: 2 fit + 2 lockbox (multi-entity mean
upgrade per P4011 G-ADD2). Attribute vocab 2 per class. Pseudo
(cross-domain) compositions for lockbox entities only.

Prereg: research/glm5/docs/P4012_T3_EXPAND_PREREG_v1.md
"""
import hashlib
import json
from pathlib import Path

import numpy as np

OUT = Path('tests/glm5/result/p4012_t3_expand')
OUT.mkdir(parents=True, exist_ok=True)
SEED = 40121

TAX3 = {
    '服装': {
        '上衣': ['T恤', '衬衫', '毛衣', '外套'],
        '裤子': ['牛仔裤', '运动裤', '短裤', '西裤'],
        '裙子': ['长裙', '短裙', '连衣裙', '百褶裙'],
        '帽子': ['棒球帽', '草帽', '毛线帽', '礼帽'],
    },
    '家电': {
        '厨房电器': ['微波炉', '电饭煲', '烤箱', '榨汁机'],
        '清洁电器': ['吸尘器', '洗碗机', '扫地机', '烘干机'],
        '影音电器': ['电视机', '音响', '投影仪', '收音机'],
        '制冷电器': ['电冰箱', '冰柜', '空调', '冷风机'],
    },
    '乐器': {
        '弦乐器': ['小提琴', '大提琴', '吉他', '竖琴'],
        '管乐器': ['长笛', '小号', '单簧管', '萨克斯'],
        '键盘乐器': ['钢琴', '电子琴', '手风琴', '管风琴'],
        '打击乐器': ['鼓', '锣', '木琴', '铃鼓'],
    },
}

ATTRS = {
    '上衣': ['袖子', '领子'],
    '裤子': ['裤腿', '口袋'],
    '裙子': ['裙摆', '拉链'],
    '帽子': ['帽檐', '帽带'],
    '厨房电器': ['加热盘', '定时器'],
    '清洁电器': ['滤网', '水管'],
    '影音电器': ['喇叭', '遥控器'],
    '制冷电器': ['压缩机', '散热片'],
    '弦乐器': ['琴弦', '共鸣箱'],
    '管乐器': ['按键', '吹嘴'],
    '键盘乐器': ['琴键', '踏板'],
    '打击乐器': ['槌', '节奏'],
}


def main():
    rng = np.random.default_rng(SEED)
    domains = list(TAX3.keys())
    classes = []
    ents_all = []
    for g in domains:
        for c, es in TAX3[g].items():
            classes.append((c, g))
            for e in es:
                ents_all.append((e, c, g))
    assert len(domains) == 3 and len(classes) == 12
    assert len(ents_all) == 48
    all_e = [e for e, _, _ in ents_all]
    assert len(set(all_e)) == 48

    # per-class split: shuffle 4 entities, 2 fit + 2 lockbox
    fit, lock = [], []
    for c, g in classes:
        es = sorted(TAX3[g][c])
        perm = rng.permutation(len(es))
        chosen = [es[int(i)] for i in perm]
        for e in chosen[:2]:
            fit.append({'e': e, 'c': c, 'g': g})
        for e in chosen[2:]:
            lock.append({'e': e, 'c': c, 'g': g})
    assert len(fit) == 24 and len(lock) == 24
    fs = {d['e'] for d in fit}
    ls = {d['e'] for d in lock}
    assert not (fs & ls) and len(fs | ls) == 48

    S = {}

    def add(key, text):
        assert key not in S
        S[key] = text

    for e, c, g in sorted(ents_all):
        add(f'E|{e}|{c}', f'{e}是一种{c}。')
    for d in fit:
        add(f'D|{d["e"]}|{d["g"]}', f'{d["e"]}是一种{d["g"]}。')
    for d in lock:
        add(f'DL|{d["e"]}|{d["g"]}', f'{d["e"]}是一种{d["g"]}。')
    for c, g in sorted(classes):
        add(f'L|{c}|{g}', f'{c}是一种{g}。')
    pseudo_isa = []
    for d in lock:
        others = [g2 for g2 in domains if g2 != d['g']]
        gstar = others[int(rng.integers(len(others)))]
        add(f'PSEUDO_ISA|{d["e"]}|{gstar}', f'{d["e"]}是一种{gstar}。')
        pseudo_isa.append({'e': d['e'], 'g_true': d['g'],
                           'g_star': gstar})
    for c, g in sorted(classes):
        for p in ATTRS[c]:
            add(f'AC|{c}|{p}', f'{c}有{p}。')
    attr_pairs = []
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
    pseudo_attr = []
    for d in lock:
        other_classes = [c2 for c2, g2 in classes if g2 != d['g']]
        cstar = other_classes[int(rng.integers(len(other_classes)))]
        pstar = ATTRS[cstar][int(rng.integers(2))]
        add(f'PSEUDO_ATTR|{d["e"]}|{pstar}', f'{d["e"]}有{pstar}。')
        pseudo_attr.append({'e': d['e'], 'p_true': ATTRS[d['c']][0],
                            'p_star': pstar})

    mat = {'seed': SEED, 'groups': {g: TAX3[g] for g in domains},
           'fit': fit, 'lock': lock, 'attr_vocab': ATTRS,
           'pseudo_isa': pseudo_isa, 'pseudo_attr': pseudo_attr,
           'attr_pairs': attr_pairs, 'sentences': S}
    out = OUT / 'materials.json'
    out.write_text(json.dumps(mat, ensure_ascii=False, indent=1),
                   encoding='utf-8')
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    (OUT / 'materials.sha256').write_text(sha, encoding='utf-8')
    print('materials:', len(S), 'sentences; sha256', sha[:16])
    print('fit n=', len(fit), 'lock n=', len(lock))
    print('lockbox pairs: isa', len(lock), 'attr',
          sum(1 for a in attr_pairs if not a['fit']))
    for d in lock:
        assert d['e'] not in fs
    print('leak check ok: fit/lock disjoint, 48 entities covered')


if __name__ == '__main__':
    main()
