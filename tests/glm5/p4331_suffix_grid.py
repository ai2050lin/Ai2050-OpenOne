# P4331 — 后缀 token 类型梯度网格（PREREG v1, 2026-12-16 16:50 冻结）
# 补齐后缀类型：裸语气词/类指名词/时态连接/体标记；已测帧零重采并表。
import argparse
import hashlib
import importlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'gpt5')]

import numpy as np  # noqa: E402

import p4319_m2_xmaterial as P19  # noqa: E402
import p4322_f3_subspace as P22   # noqa: E402

RES = os.path.join(HERE, 'result', 'p4331_suffix_grid')
P27_RES = os.path.join(HERE, 'result', 'p4327_blind5')
LAYERS_BY_MODEL = P19.LAYERS_BY_MODEL
ENGINE_BY_MODEL = P19.ENGINE_BY_MODEL
CLS_WORDS = P19.CLS_WORDS
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4331_PREREG_v1.md'), 'rb').read()).hexdigest()
os.makedirs(RES, exist_ok=True)
SEED = 4331
G1 = 0.10
G2 = 0.60
NEW_FRAMES = [
    ('S3', lambda e, c: f'{e}算{c}吗'),
    ('S4', lambda e, c: f'{e}算{c}呢'),
    ('S5', lambda e, c: f'{e}算{c}啊'),
    ('S6', lambda e, c: f'{e}算{c}这种'),
    ('S7', lambda e, c: f'{e}算{c}的时候'),
    ('S8', lambda e, c: f'{e}算{c}了'),
]
REUSE = {'S0': 'P4319:F1', 'S1': 'P4327:H1', 'S2': 'P4327:H3',
         'S3q': 'P4327:H4', 'S5b': 'P4327:H5'}   # documented, not recomputed
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def build_rows():
    ents = P19.new_entities()
    out = []
    for nm, fn in NEW_FRAMES:
        rows = []
        for ks in CLS_WORDS:
            for kd in CLS_WORDS:
                if kd == ks:
                    continue
                for _d, _c, e in ents:
                    rows.append(dict(ks=ks, kd=kd, ent=e,
                                     rece=fn(e, ks), don=fn(e, kd)))
        assert len(rows) == 156
        out.append(rows)
    return out


def selftest():
    rows = build_rows()
    assert len(rows) == 6
    assert NEW_FRAMES[0][1]('苹果', '水果') == '苹果算水果吗'
    assert NEW_FRAMES[5][1]('苹果', '水果') == '苹果算水果了'
    assert (G1, G2, SEED) == (0.10, 0.60, 4331)
    # suffix surface must not contain class-word-final condition
    for _nm, fn in NEW_FRAMES:
        assert fn('苹果', '水果') != '苹果算水果'
    # frozen P4327 raw exists for reuse rows
    for mdl in ('qwen', 'gemma'):
        assert os.path.exists(os.path.join(P27_RES, f'raw_{mdl}.npz'))
    log('selftest PASS')


def suffix_token_audit(model):
    """Record tokenizer suffix segmentation per frame (registration)."""
    from transformers import AutoTokenizer
    mdir = {'qwen': 'qwen3-14b', 'gemma': 'gemma-3-4b-it'}[model]
    tok = AutoTokenizer.from_pretrained(
        f'D:/AI2050/Ai2050-OpenOne/models/hf/{mdir}', trust_remote_code=True)
    audit = {}
    for nm, fn in NEW_FRAMES:
        s_full = tok.encode(fn('苹果', '水果'), add_special_tokens=False)
        s_short = tok.encode(fn('苹果', '水果')[:-1], add_special_tokens=False)
        n_suf = len(s_full) - len(s_short)
        audit[nm] = dict(suffix_len=n_suf,
                         suffix_tokens=tok.convert_ids_to_tokens(
                             s_full[len(s_short):]))
    return audit


def main(model):
    import p4314_m2_subspace_race as P14
    np.random.seed(SEED)
    nl = LAYERS_BY_MODEL[model]
    last = nl - 1
    rows = build_rows()
    ks_idx = {w: i for i, w in enumerate(CLS_WORDS)}
    ks_arr = np.array([ks_idx[r['ks']] for fr in rows for r in fr])
    kd_arr = np.array([ks_idx[r['kd']] for fr in rows for r in fr])

    fp = os.path.join(RES, f'states_{model}.npz')
    if os.path.exists(fp):
        z = np.load(fp)
        Hr = [z[f'Hr_{nm}'].astype(np.float64)
              for nm, _f in NEW_FRAMES]
        Hd = [z[f'Hd_{nm}'].astype(np.float64)
              for nm, _f in NEW_FRAMES]
        log(f'states reused from {fp}')
    else:
        mod = importlib.import_module(ENGINE_BY_MODEL[model])
        m = mod.Engine()
        Hr = [None] * len(NEW_FRAMES)
        Hd = [None] * len(NEW_FRAMES)
        for gi, (nm, _fn) in enumerate(NEW_FRAMES):
            Hr[gi] = P19.capture_last(
                m, [r['rece'] for r in rows[gi]], nl).astype(np.float64)
            Hd[gi] = P19.capture_last(
                m, [r['don'] for r in rows[gi]], nl).astype(np.float64)
            log(f'captured {nm}')
        m.close()
        np.savez_compressed(fp,
                            **{f'Hr_{nm}': Hr[gi].astype(np.float32)
                               for gi, (nm, _f) in enumerate(NEW_FRAMES)},
                            **{f'Hd_{nm}': Hd[gi].astype(np.float32)
                               for gi, (nm, _f) in enumerate(NEW_FRAMES)})
        log('states saved (pre-analysis)')

    mod = importlib.import_module(ENGINE_BY_MODEL[model])
    m = mod.Engine()
    tok_ids = [P14.CLS_TOKEN1[model][w] for w in CLS_WORDS]
    U_src, _Uc = P19.source_subspaces(model, last)
    U_f3 = np.load(os.path.join(P22.RES, f'raw_{model}.npz'))['U_F3']\
        .astype(np.float64)
    U_rand = P19.orthonormal_rows(
        np.random.default_rng(SEED).standard_normal((3, Hr[0].shape[1])))
    flat_r = np.concatenate(Hr)
    flat_d = np.concatenate(Hd)
    base = P19.cls_logits_batch(m, flat_r.astype(np.float32), tok_ids)
    arms = {}
    for an, U in (('src', U_src), ('f3', U_f3), ('rand', U_rand)):
        arms[an] = P19.cls_logits_batch(
            m, P19.patch(flat_r, flat_d, U).astype(np.float32), tok_ids)
        log(f'arm {an} done')
    self_arm = {}
    for gi, (nm, _fn) in enumerate(NEW_FRAMES):
        sl = slice(gi * 156, (gi + 1) * 156)
        U = np.linalg.svd(Hd[gi] - Hr[gi], full_matrices=False)[2][:3]
        self_arm[nm] = P19.cls_logits_batch(
            m, P19.patch(flat_r[sl], flat_d[sl], U).astype(np.float32),
            tok_ids)
    m.close()
    np.savez_compressed(os.path.join(RES, f'raw_{model}.npz'),
                        mg_base=base.astype(np.float32),
                        **{f'mg_{k}': v.astype(np.float32)
                           for k, v in arms.items()},
                        **{f'mg_self_{nm}': v.astype(np.float32)
                           for nm, v in self_arm.items()},
                        prereg_sha=PREREG_SHA)
    log('raw saved (pre-verdict)')

    valid = np.argmax(base, axis=1) == ks_arr

    def fl(arr, sl):
        return round(float(
            (np.argmax(arr[sl], axis=1) == kd_arr[sl])
            [valid[sl]].mean()), 4)

    table = {}
    for gi, (nm, _fn) in enumerate(NEW_FRAMES):
        sl = slice(gi * 156, (gi + 1) * 156)
        table[nm] = dict(
            n_valid=int(valid[sl].sum()),
            flip_src=fl(arms['src'], sl), flip_f3=fl(arms['f3'], sl),
            flip_rand=fl(arms['rand'], sl),
            flip_self=round(float(
                (np.argmax(self_arm[nm], axis=1) == kd_arr[sl])
                [valid[sl]].mean()), 4))
        log(f'  {nm}: ' + str(table[nm]))
    audit = suffix_token_audit(model)
    srcs = [table[nm]['flip_src'] for nm, _f in NEW_FRAMES]
    g1_hold = all(x < G1 for x in srcs)
    g2_grad = all(x < G2 for x in srcs)
    verdict = ('RULE_QWEN_HOLD' if g1_hold else 'RULE_QWEN_BREAK') + \
        ('|GEMMA_GRADIENT' if g2_grad else '|GEMMA_SWITCH_PARTIAL')
    out = dict(model=model, verdict=verdict, prereg_sha=PREREG_SHA,
               gate=dict(G1=G1, G2=G2, g1_hold=bool(g1_hold),
                         g2_grad=bool(g2_grad)),
               table=table, suffix_audit=audit,
               src_flips=srcs)
    json.dump(out, open(os.path.join(RES, f'report_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'VERDICT {model} = {verdict}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'main'])
    ap.add_argument('--model', default='qwen', choices=['qwen', 'gemma'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    else:
        main(a.model)
    print('SCRIPT_EXIT=0', flush=True)
