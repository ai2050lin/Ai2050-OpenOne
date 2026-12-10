# -*- coding: utf-8 -*-
"""P5n smoke-zero diagnosis: why did e1 print exact zeros?"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(REPO / 'tests/gpt5'), str(REPO / 'tests/glm5')]

import arith_p5f_glm9_bandmap as P5F  # noqa: E402
import arith_p5h_glm9_twoobj as P5H  # noqa: E402
import arith_p5k_glm9_bindctrl as P5K  # noqa: E402
from arith_p5n_glm9_posaxis import capture_both  # noqa: E402
from kv_bf_glm9 import Engine  # noqa: E402

model = Engine()
try:
    n = 8
    seed = 38758
    rf_o, rf_s, _ = P5K.gen_twoobj_n1(n, seed=seed)
    rs_o, rs_s, _ = P5H.gen_twoobj(n, seed=seed)
    print('prompt F[0]:', rf_o[0]['prompt'][-60:], flush=True)
    print('prompt S[0]:', rs_o[0]['prompt'][-60:], flush=True)
    print('F==S prompt?', rf_o[0]['prompt'] == rs_o[0]['prompt'], flush=True)
    Hf, Hs, LG = capture_both(model, rf_o, rs_o, (24,))
    D = Hf[24] - Hs[24]
    print('||D_i||:', [round(float(x), 4) for x in np.linalg.norm(D, axis=1)],
          flush=True)
    print('||mean D||:', round(float(np.linalg.norm(D.mean(0))), 6), flush=True)
    print('||H_F[0]||:', round(float(np.linalg.norm(Hf[24][0])), 3), flush=True)
    # known non-zero scale: colour replacement effect on S rows
    Hout_src = P5F.forward_src_last(model, [r['prompt'] for r in rs_s], 24)
    DD = Hout_src - Hs[24]
    print('||src-orig_i||:', [round(float(x), 4) for x in
                             np.linalg.norm(DD, axis=1)], flush=True)
    print('||mean(src-orig)||:', round(float(np.linalg.norm(DD.mean(0))), 6),
          flush=True)
finally:
    model.close()
