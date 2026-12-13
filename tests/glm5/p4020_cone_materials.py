# -*- coding: utf-8 -*-
"""P4020 materials: 3 domains x 12 classes x 3 NEW fit entities each,
3 paraphrase templates x {isa, base} sentences = 216 sentences.
Entity list and templates are preregistered (PREREG v1 section 2).

Output: tests/glm5/result/p4020_cone_src/materials.json
"""
import json
import sys
from pathlib import Path

sys.path[:0] = ['tests/glm5']

OUT = Path('tests/glm5/result/p4020_cone_src')
DOMAINS = {'服装': '服装', '家电': '家电', '乐器': '乐器'}
CLASSES = {
    '服装': ['上衣', '裤子', '裙子', '帽子'],
    '家电': ['厨房电器', '清洁电器', '影音电器', '制冷电器'],
    '乐器': ['弦乐器', '管乐器', '键盘乐器', '打击乐器'],
}
NEW_ENTITIES = {
    '上衣': ['夹克', '卫衣', '马甲'],
    '裤子': ['工装裤', '哈伦裤', '直筒裤'],
    '裙子': ['鱼尾裙', '旗袍', '半身裙'],
    '帽子': ['贝雷帽', '渔夫帽', '遮阳帽'],
    '厨房电器': ['料理机', '空气炸锅', '破壁机'],
    '清洁电器': ['洗地机', '除螨仪', '蒸汽拖把'],
    '影音电器': ['麦克风', '耳机', '功放'],
    '制冷电器': ['制冰机', '酒柜', '冷柜'],
    '弦乐器': ['尤克里里', '琵琶', '二胡'],
    '管乐器': ['圆号', '长号', '双簧管'],
    '键盘乐器': ['口风琴', '电钢琴', '羽管键琴'],
    '打击乐器': ['定音鼓', '沙锤', '三角铁'],
}
TEMPLATES = {
    'T1': {'isa': '{}是一种{}。', 'base': '{}是一种{}。'},
    'T2': {'isa': '{}属于{}这一类。', 'base': '{}属于{}这一类。'},
    'T3': {'isa': '{}是{}的一种。', 'base': '{}是{}的一种。'},
}


def main():
    assert set(NEW_ENTITIES) == {c for cs in CLASSES.values()
                                 for c in cs}, 'entity list mismatch'
    # guard: no overlap with p4012 entities (prereg)
    m12 = json.loads((Path('tests/glm5/result/p4012_t3_expand')
                      / 'materials.json').read_text(encoding='utf-8'))
    used = {d['e'] for d in m12['fit']} | {d['e'] for d in m12['lock']}
    for c, es in NEW_ENTITIES.items():
        assert len(es) == 3 and len(set(es)) == 3, c
        assert not (set(es) & used), f'entity reuse: {set(es) & used}'
    sentences = {}
    meta = []
    for g, cs in CLASSES.items():
        gw = DOMAINS[g]
        for c in cs:
            for e in NEW_ENTITIES[c]:
                for tk, tpl in TEMPLATES.items():
                    sentences[f'{tk}ISA|{e}|{gw}'] = tpl['isa'].format(e, gw)
                    sentences[f'{tk}BASE|{e}|{c}'] = tpl['base'].format(e, c)
                    meta.append({'e': e, 'c': c, 'g': gw, 'tpl': tk})
    mat = {'seed': 4020, 'domains': DOMAINS, 'classes': CLASSES,
           'new_entities': NEW_ENTITIES, 'templates':
           {k: {kk: vv.replace('{}', '{e|c}').replace('{e|c}', '{}')
                for kk, vv in v.items()} for k, v in TEMPLATES.items()},
           'pairs': meta, 'sentences': sentences}
    assert len(sentences) == 216, len(sentences)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'materials.json').write_text(
        json.dumps(mat, ensure_ascii=False, indent=1),
        encoding='utf-8')
    import hashlib
    h = hashlib.sha256((OUT / 'materials.json').read_bytes()).hexdigest()
    print('materials written:', len(sentences), 'sentences; sha256',
          h[:16])


if __name__ == '__main__':
    main()
