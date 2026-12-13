# -*- coding: utf-8 -*-
"""P4031: lexical-form hypothesis for INV1 class-tier heterogeneity.

Material generation: 2 new big classes (水果: 热带水果[containment] vs
浆果[no head]; 鱼类: 淡水鱼/海水鱼[partial head]) x 3 entities each.
32 new sentences in Q0 (entity ISA/BASE) + C-jump (class ISA/BASE)
forms, GLM4-9B L34 width-2 readout, same protocol as P4024/P4030.

Prereg: research/glm5/docs/P4031_LEX_PREREG_v1.md
"""
import hashlib
import json
from pathlib import Path

OUT = Path('tests/glm5/result/p4031_lex')
TOK_PATH = 'models/hf/glm4-9b-chat-hf'

NEW = {
    '热带水果': {'g': '水果', 'contain': True,
                'entities': ['芒果', '菠萝', '荔枝']},
    '浆果': {'g': '水果', 'contain': False,
             'entities': ['蓝莓', '草莓', '桑葚']},
    '淡水鱼': {'g': '鱼类', 'contain': False,
              'entities': ['鲫鱼', '草鱼', '鲢鱼']},
    '海水鱼': {'g': '鱼类', 'contain': False,
              'entities': ['金枪鱼', '带鱼', '秋刀鱼']},
}


def build_sentences():
    S = {}
    for c, d in NEW.items():
        g = d['g']
        for e in d['entities']:
            S[f'Q0ISA|{e}|{c}'] = f'{e}是一种{c}。'
            S[f'Q0BASE|{e}|{e}'] = f'{e}是一种{e}。'
        S[f'CISA|{c}|{g}'] = f'{c}是一种{g}。'
        S[f'CBASE|{c}|{c}'] = f'{c}是一种{c}。'
    return S


def groups_exact():
    """Exact-containment subclasses (n=5) and non-exact (n=11)."""
    exact = ['弦乐器', '管乐器', '键盘乐器', '打击乐器', '热带水果']
    nonexact = ['上衣', '裤子', '裙子', '帽子', '厨房电器', '清洁电器',
                '影音电器', '制冷电器', '淡水鱼', '海水鱼', '浆果']
    return exact, nonexact


def main():
    S = build_sentences()
    assert len(S) == 32, len(S)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK_PATH, local_files_only=True)
    for k, st in S.items():
        ids = tok.encode(st, add_special_tokens=False)
        assert tok.decode([ids[-1]]) == '。'
        assert ids[-2] != ids[-1], k
    for c, d in NEW.items():
        assert len(d['entities']) == 3
    OUT.mkdir(parents=True, exist_ok=True)
    exact, nonexact = groups_exact()
    blob = json.dumps({'sentences': S, 'new': NEW,
                       'exact': exact, 'nonexact': nonexact},
                      ensure_ascii=False, sort_keys=True)
    h = hashlib.sha256(blob.encode('utf-8')).hexdigest()
    (OUT / 'materials.json').write_text(blob, encoding='utf-8')
    print('materials sha256', h[:16], flush=True)
    print('n sentences', len(S), flush=True)
    print('exact', exact, flush=True)
    print('nonexact', nonexact, flush=True)


if __name__ == '__main__':
    main()
