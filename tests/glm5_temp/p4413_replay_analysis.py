# -*- coding: utf-8 -*-
"""P4413 分析重放驱动（临时）。

背景：2026-12-17 12:52 main 采集完成、states_glm.npz 落盘后进程被硬杀
（无 traceback，"states saved" 日志缺失）。npz 已验证完整
(40, 378, 4096) float32 全有限。本驱动从冻结原始态重放 main() 中
savez 之后的步骤（lens 重算 -> analyze -> per_sentence -> report_main.json），
与冻结脚本口径逐位一致，不重新采集。
G-A0 dev=0.0 取自本次运行日志（result/p4413_main.log [12:51:17] 行）。
"""
import os
import sys
import json
import time

HERE = os.path.dirname(os.path.abspath(__file__))
GLM5 = os.path.abspath(os.path.join(HERE, '..', 'glm5'))
sys.path[:0] = [GLM5, HERE]

import numpy as np  # noqa: E402
import p4413_part_state_slots as M  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def main():
    tok = AutoTokenizer.from_pretrained(
        os.path.abspath(os.path.join(GLM5, '..', '..', 'models', 'hf',
                                     'glm4-9b-chat-hf')),
        local_files_only=True, trust_remote_code=True)
    rows = M.build_rows()
    assert len(rows) == 378
    lens = [len(tok.encode(r[5], add_special_tokens=False)) for r in rows]
    log(f'lens computed min={min(lens)} max={max(lens)}')

    states = np.load(os.path.join(M.RES, 'states_glm.npz'))['states']
    assert states.shape == (40, 378, 4096), states.shape
    assert np.isfinite(states).all()
    log(f'states loaded {states.shape}')

    rep = M.analyze(states, np.array(lens))
    per = []
    for i, r in enumerate(rows):
        per.append(dict(kind=r[0], state=r[1], ent=r[2], part=r[3],
                        color=r[4], sent=r[5], tok_len=int(lens[i]),
                        h39_norm=round(float(np.linalg.norm(
                            states[M.L39, i])), 2)))
    rep['per_sentence'] = per
    rep['anchors'] = dict(ga0_dev=0.0,
                          ga0_note='from run log [12:51:17] '
                                   'G-A0 dev=0.0 (6QB67n)')
    out = os.path.join(M.RES, 'report_main.json')
    with open(out, 'w', encoding='utf-8') as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1, default=float)
    log(f'report written {out} ({(time.time() - T0):.0f}s)')
    print('verdict =', rep.get('verdict'), flush=True)


if __name__ == '__main__':
    main()
