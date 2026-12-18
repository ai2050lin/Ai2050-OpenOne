# -*- coding: utf-8 -*-
"""P4310 - terminator-row control arm (P4307 confound (3), zero GPU).

PREREG v1 (frozen 2026-12-16 12:38). For each model: mains_k[L,w] per-layer
cos vs sentence-final '。' row and eos row; late-median branches
CONFOUND / WRITING_DISTINCT / BOTH_HIGH per PREREG.
"""
import json
import os
import numpy as np
from safetensors import safe_open

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'result', 'p4310_term_arm')
os.makedirs(RES, exist_ok=True)
PREREG_SHA = '57467bfcfdf8bcfaf501fbbf288a3738b51a9130f4c25c75fc9085b50bf00b0f'
MODELS = {
    'glm': dict(vectors=os.path.join(HERE, 'result',
                                     'p4284_element_factorial', 'vectors.npz'),
                folder=os.path.join(HERE, '..', '..', 'models', 'hf',
                                    'glm4-9b-chat-hf'),
                weight_key='lm_head.weight', late=range(30, 40),
                term_ids=[1773, 151329]),
    'qwen': dict(vectors=os.path.join(HERE, 'result',
                                      'p4305_qelem_factorial', 'vectors.npz'),
                 folder=os.path.join(HERE, '..', '..', 'models', 'hf',
                                     'Qwen3-14B'),
                 weight_key='lm_head.weight', late=range(30, 40),
                 term_ids=[1773, 151645]),
    'gemma': dict(vectors=os.path.join(HERE, 'result',
                                       'p4306_gelem_factorial', 'vectors.npz'),
                  folder=os.path.join(HERE, '..', '..', 'models', 'hf',
                                      'gemma-3-4b-it'),
                  weight_key='language_model.model.embed_tokens.weight',
                  late=range(24, 34), term_ids=[236924, 106]),
}
GATE = 0.3
DELTA = 0.1
CLS_LATE = {'glm': {'水果': -0.001, '动物': 0.027, '家电': 0.031},
            'qwen': {'水果': 0.048, '动物': 0.031, '家电': 0.064},
            'gemma': {'水果': 0.213, '动物': 0.153, '家电': 0.140}}


def unit(x):
    return x / (np.linalg.norm(x) + 1e-12)


def cos_layers(M, ref):
    Mf = M.astype(np.float64)
    rf = unit(ref.astype(np.float64))
    return (Mf @ rf) / (np.linalg.norm(Mf, axis=1) + 1e-12)


def find_shard(folder, key):
    idx = os.path.join(folder, 'model.safetensors.index.json')
    if os.path.exists(idx):
        m = json.load(open(idx, encoding='utf-8'))
        fn = m['weight_map'].get(key)
        if fn is None:
            raise KeyError(key)
        return os.path.join(folder, fn)
    import glob as _g
    for fn in sorted(_g.glob(os.path.join(folder, '*.safetensors'))):
        with safe_open(fn, framework='pt') as f:
            if key in f.keys():
                return fn
    raise KeyError(key)


def read_row(folder, key, tid):
    fn = find_shard(folder, key)
    with safe_open(fn, framework='pt') as f:
        ten = f.get_tensor(key)
        return ten[tid].float().numpy()


def main():
    out = {}
    tags = []
    for tag, cfg in MODELS.items():
        mains_k = np.load(cfg['vectors'])['mains_k']
        li = list(cfg['late'])
        words = {}
        conf_n = dist_n = 0
        for wi, w in enumerate(['水果', '动物', '家电'], start=1):
            arms = [float(np.median(cos_layers(
                mains_k[:, wi, :], read_row(cfg['folder'], cfg['weight_key'],
                                            tid))[li]))
                    for tid in cfg['term_ids']]
            term_cos = max(arms)
            cls_cos = CLS_LATE[tag][w]
            if term_cos >= GATE and term_cos - cls_cos > DELTA:
                lab = 'CONFOUND'
                conf_n += 1
            elif term_cos < GATE and cls_cos < GATE:
                lab = 'WRITING_DISTINCT'
                dist_n += 1
            else:
                lab = 'BOTH_HIGH'
            words[w] = dict(term_cos=term_cos, cls_cos=cls_cos,
                            label=lab, arms=[round(a, 4) for a in arms])
        if conf_n >= 2:
            mlab = 'CONFOUND'
        elif dist_n >= 2:
            mlab = 'WRITING_DISTINCT'
        else:
            mlab = 'SPLIT'
        tags.append(mlab)
        out[tag] = dict(words=words, model_label=mlab)
        print(f'{tag}: {mlab} ' +
              str({w: (round(v['term_cos'], 3), round(v['cls_cos'], 3),
                       v['label']) for w, v in words.items()}, ))
    if tags.count('CONFOUND') >= 2:
        verdict = 'KDIR_NEXTTOKEN_CONFOUND'
    elif tags.count('WRITING_DISTINCT') >= 2:
        verdict = 'KDIR_WRITING_DISTINCT'
    else:
        verdict = 'KDIR_SPLIT'
    print('VERDICT:', verdict)
    out['verdict'] = verdict
    out['meta'] = dict(phase='p4310', prereg_sha=PREREG_SHA, gate=GATE)
    json.dump(out, open(os.path.join(RES, 'report_main.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
