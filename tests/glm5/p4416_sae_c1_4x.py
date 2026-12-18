# -*- coding: utf-8 -*-
"""P4416 SAE_C1_4X — C1 复训 ×4 预算薄驱动。

仅覆盖冻结管线 p4409_sae_c_train.py 的三项：steps 16000→64000、
结果目录、治理 PREREG sha（→ p4416_PREREG_v1.md）。其余配置逐项相同
（见 PREREG）。门与判决逻辑完全复用冻结管线（内建 verdict 名
SAE_C1_4B_*，本相位 MEMO 标题用 SAE_C1_4X_*，映射登记于 PREREG）。
"""
import os
import sys
import hashlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import p4409_sae_c_train as P09  # noqa: E402

P16_PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4416_PREREG_v1.md'), 'rb').read()).hexdigest()

# ---- overrides (the only three) ----
P09.SEGS['c1'] = dict(P09.SEGS['c1'], steps=64000,
                      res='p4416_sae_c1_4b_4x')
P09.PREREG_SHA = P16_PREREG_SHA

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    ap.add_argument('--segment', default='c1', choices=['c1'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        P09.selftest()
    elif a.stage == 'smoke':
        P09.smoke('c1')
    else:
        P09.train_seg('c1')
