# P4336 — S6 退化帧端点复核（PREREG v1, 2026-12-16 20:30 冻结）
# 零重采：P4331 冻结末位态 + lm_head 全词表读出。判据见 PREREG §4。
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
import p4314_m2_subspace_race as P14  # noqa: E402

RES = os.path.join(HERE, 'result', 'p4336_s6_endpoint')
P31_RES = os.path.join(HERE, 'result', 'p4331_suffix_grid')
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4336_PREREG_v1.md'), 'rb').read()).hexdigest()
os.makedirs(RES, exist_ok=True)
FRAMES = ['S3', 'S6']
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def selftest():
    import p4331_suffix_grid as P31  # noqa: F401  (import guard: frozen dep exists)
    assert FRAMES == ['S3', 'S6']
    # class first-token ids must be distinct
    toks = [P14.CLS_TOKEN1['qwen'][w] for w in P19.CLS_WORDS]
    assert len(set(toks)) == len(toks)
    # frozen data present
    for mdl in ('qwen', 'gemma'):
        for f in ('states', 'raw'):
            p = os.path.join(P31_RES, f'{f}_{mdl}.npz')
            assert os.path.exists(p), p
    # round-trip: class first token decodes to a prefix of the class word
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        'D:/AI2050/Ai2050-OpenOne/models/hf/qwen3-14b', trust_remote_code=True)
    for w, tid in zip(P19.CLS_WORDS, toks):
        s = tok.decode([tid])
        assert w.startswith(s), (w, s)
    # M1 metric trap: known-answer on synthetic logits
    cls_set = set(toks)
    lg = np.zeros((3, 200000), dtype=np.float32)
    lg[0, 5] = 3.0                      # top1 non-class
    lg[1, toks[0]] = 3.0                # top1 in class set
    lg[2, toks[1]] = 1.0
    lg[2, toks[0]] = 2.0                # top1 in class set
    top1 = lg.argmax(1)
    frac = float(np.isin(top1, list(cls_set)).mean())
    assert abs(frac - 2 / 3) < 1e-9, frac
    log('selftest PASS')


def main(model):
    nl = P19.LAYERS_BY_MODEL[model]
    mod = importlib.import_module(P19.ENGINE_BY_MODEL[model])
    m = mod.Engine()
    cls_toks = [P14.CLS_TOKEN1[model][w] for w in P19.CLS_WORDS]
    ani_tok = cls_toks[P19.CLS_WORDS.index('动物')]
    z = np.load(os.path.join(P31_RES, f'states_{model}.npz'))
    rz = np.load(os.path.join(P31_RES, f'raw_{model}.npz'))
    out = {}
    for nm in FRAMES:
        H = z[f'Hr_{nm}'].astype(np.float32)
        n = H.shape[0]
        lg = []
        for st in range(0, n, P19.CHUNK):
            with m.t.no_grad():
                lg.append(m.logits(m.t.tensor(
                    H[st:st + P19.CHUNK],
                    dtype=m.model.lm_head.weight.dtype).cuda()).float()
                    .cpu().numpy())
        lg = np.concatenate(lg, 0)
        top10_id = np.argsort(-lg, axis=1)[:, :10]
        cls_lg = lg[:, cls_toks]                       # (n,3)
        cls_rank = (lg[:, None, :] > cls_lg[:, :, None]).sum(-1)  # (n,3)
        out[f'top10_{nm}'] = top10_id.astype(np.int32)
        out[f'cls_lg_{nm}'] = cls_lg.astype(np.float32)
        out[f'cls_rank_{nm}'] = cls_rank.astype(np.int32)
        log(f'{nm}: logits done n={n}')
    m.close()

    mg = rz['mg_base']
    n_f = mg.shape[0] // 6
    sl = {nm: slice(i * n_f, (i + 1) * n_f)
          for i, nm in enumerate(['S3', 'S4', 'S5', 'S6', 'S7', 'S8'])}
    ks_idx = {w: i for i, w in enumerate(P19.CLS_WORDS)}
    # rebuild row ks order verbatim from P4331.build_rows (ks outer, kd mid, ent inner)
    ents = P19.new_entities()
    rows = []
    for ks in P19.CLS_WORDS:
        for kd in P19.CLS_WORDS:
            if kd == ks:
                continue
            for _d, _c, e in ents:
                rows.append(ks)
    assert len(rows) == n_f
    ks_arr = np.array([ks_idx[w] for w in rows])

    metrics = {}
    for nm in FRAMES:
        s = sl[nm]
        valid = np.argmax(mg[s], axis=1) == ks_arr
        top1 = out[f'top10_{nm}'][:, 0]
        m1_all = float(np.isin(top1, cls_toks).mean())
        m1_inv = float(np.isin(top1[~valid], cls_toks).mean()) \
            if (~valid).any() else float('nan')
        ranks = out[f'cls_rank_{nm}']
        ani_rank = ranks[:, P19.CLS_WORDS.index('动物')]
        metrics[nm] = dict(
            n=int(n_f), n_valid=int(valid.sum()),
            m_top1_in_class_all=round(m1_all, 4),
            m_top1_in_class_invalid=round(m1_inv, 4)
            if m1_inv == m1_inv else None,
            m_ani_rank_med=float(np.median(ani_rank)),
            m_ani_rank_q25=float(np.percentile(ani_rank, 25)),
            m_ani_rank_q75=float(np.percentile(ani_rank, 75)),
            m_cls_rank_med=[float(np.median(ranks[:, j])) for j in range(3)])
        log(f'  {nm}: {metrics[nm]}')

    # suffix audit completion for S6/S7 (registration, P4331 defect)
    audit = {}
    try:
        from transformers import AutoTokenizer
        mdir = {'qwen': 'qwen3-14b', 'gemma': 'gemma-3-4b-it'}[model]
        tok = AutoTokenizer.from_pretrained(
            f'D:/AI2050/Ai2050-OpenOne/models/hf/{mdir}', trust_remote_code=True)
        for nm, fn in (('S6', lambda e, c: f'{e}算{c}这种'),
                       ('S7', lambda e, c: f'{e}算{c}的时候')):
            ids_full = tok.encode(fn('苹果', '水果'), add_special_tokens=False)
            ids_pre = tok.encode(fn('苹果', '水果')[:-2], add_special_tokens=False)
            audit[nm] = dict(suffix_tokens=tok.convert_ids_to_tokens(
                ids_full[len(ids_pre):]))
    except Exception as ex:  # noqa: BLE001
        audit['error'] = str(ex)

    m1 = metrics['S6']['m_top1_in_class_invalid']
    m3 = metrics['S6']['m_ani_rank_med']
    g_cont = m1 is not None and m1 >= 0.5
    g_rank = m3 <= 10
    if g_cont and g_rank:
        verdict = 'READOUT_CONTAMINATED_ENDPOINT'
    elif (not g_cont) and (not g_rank) and m1 < 0.5:
        verdict = 'REAL_STATE_CHANGE_CANDIDATE'
    else:
        verdict = 'PARTIAL'
    rep = dict(model=model, verdict=verdict, prereg_sha=PREREG_SHA,
               gate=dict(G_CONT=0.5, G_RANK=10, g_cont=bool(g_cont),
                         g_rank=bool(g_rank)),
               metrics=metrics, suffix_audit_completion=audit,
               cls_toks=[int(t) for t in cls_toks],
               ani_tok=int(ani_tok))
    np.savez_compressed(
        os.path.join(RES, f'raw_{model}.npz'), prereg_sha=PREREG_SHA, **out)
    log(f'raw saved {model}')
    json.dump(rep, open(os.path.join(RES, f'report_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'VERDICT {model} = {verdict}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['selftest', 'main'])
    ap.add_argument('--model', default='qwen', choices=['qwen', 'gemma'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    else:
        main(a.model)
    print('SCRIPT_EXIT=0', flush=True)
