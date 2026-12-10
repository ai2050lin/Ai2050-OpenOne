# -*- coding: utf-8 -*-
"""Temp diagnostic: what does GLM-9B actually predict after is-a probes?"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE.parent / 'gpt5'), str(HERE.parent / 'glm5')]

from kv_bf_glm9 import Engine
from unaided_colour_p3m_glm9_patchwin import forward_blocks, prepare

FEWSHOT = ('香蕉是一种水果吗？答：是。\n沙发是一种家具吗？答：是。\n'
           '香蕉是一种家具吗？答：否。\n沙发是一种水果吗？答：否。\n')
PROBES = [
    FEWSHOT + '苹果是一种水果吗？答：',
    FEWSHOT + '苹果是一种蔬菜吗？答：',
    FEWSHOT + '苹果是一种食物吗？答：',
    FEWSHOT + '苹果',
    FEWSHOT + '苹果是一种',
]

model = Engine()
try:
    tok = model.tok
    print('是 ids:', tok.encode('是', add_special_tokens=False))
    print('否 ids:', tok.encode('否', add_special_tokens=False))
    print('demo tail tokens:', tok.convert_ids_to_tokens(
        tok.encode('答：是。', add_special_tokens=False)))
    print('probe tail tokens:', tok.convert_ids_to_tokens(
        tok.encode('答：', add_special_tokens=False)))
    with model.t.no_grad():
        for p in PROBES:
            xb, ang, mask = prepare(model, [p])
            xb = forward_blocks(model, xb, ang, mask, 0, 40)
            lg = model.model.lm_head(model.decoder.norm(xb))[0, -1]
            top = lg.topk(8).indices.cpu().tolist()
            toks = tok.convert_ids_to_tokens(top)
            print('PROMPT tail:', p[-24:], '->', list(zip(toks, [
                round(float(lg[i]), 2) for i in top])))
finally:
    model.close()
