# -*- coding: utf-8 -*-
"""P4227 frozen gate constants (PREREG v1).

Provisional values pending smoke magnitude recon; frozen before main run
(documented in PREREG_v1.md). Do not modify after PREREG freeze.
"""
GATES = {
    'G_X1': 0.30,   # med per-entity other-profile cos(en, zh) >= 0.30
    'G_X2': 0.50,   # |sep_en_L39| >= 0.50 x |sep_zh_L39| anchor, sign<0
}
