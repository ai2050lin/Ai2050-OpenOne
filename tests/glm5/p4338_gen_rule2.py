# P4338 — 生成态律 2 检验（PREREG v1, 2026-12-16 20:50 冻结）
# teacher-forced 贪婪生成：种子 S0 {e}算{ks}，逐行自身贪婪路径 teacher-force 至 donor。
import argparse
import collections
import hashlib
import importlib
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'gpt5')]

import numpy as np  # noqa: E402

import p4319_m2_xmaterial as P19  # noqa: E402
import p4314_m2_subspace_race as P14  # noqa: E402
import p4322_f3_subspace as P22  # noqa: E402

RES = os.path.join(HERE, 'result', 'p4338_gen_rule2')
P19_RES = os.path.join(HERE, 'result', 'p4319_m2_xmaterial')
P22_RES = P22.RES
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4338_PREREG_v1.md'), 'rb').read()).hexdigest()
os.makedirs(RES, exist_ok=True)
NSTEP = 4
G0 = 0.60
G_SRC_DEAD = 0.20
G_F3_ALIVE = 0.50
G_SRC_BREAK = 0.50
TDIR = {'qwen': 'qwen3-14b', 'gemma': 'gemma-3-4b-it'}
CJK_PUNCT_RE = re.compile(
    '^[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef\u2018\u2019\u201c\u201d'
    '\n ]{1,4}$')
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def allowed_ids(model):
    fp = os.path.join(RES, f'allowed_{model}.npy')
    if os.path.exists(fp):
        return np.load(fp)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        f'D:/AI2050/Ai2050-OpenOne/models/hf/{TDIR[model]}',
        trust_remote_code=True)
    ok = []
    for i in range(tok.vocab_size):
        s = tok.decode([i])
        if CJK_PUNCT_RE.match(s):
            ok.append(i)
    arr = np.array(ok, dtype=np.int64)
    np.save(fp, arr)
    log(f'allowed ids {model}: {len(arr)}')
    return arr


def seed_rows():
    ents = P19.new_entities()
    rows = []
    for ks in P19.CLS_WORDS:
        for kd in P19.CLS_WORDS:
            if kd == ks:
                continue
            for _d, _c, e in ents:
                rows.append((ks, kd, e))
    assert len(rows) == 156
    return rows


def selftest():
    rows = seed_rows()
    ents = P19.new_entities()
    assert rows[0] == ('水果', '动物', ents[0][2])
    assert (NSTEP, G0, G_SRC_DEAD, G_F3_ALIVE, G_SRC_BREAK) == \
        (4, 0.60, 0.20, 0.50, 0.50)
    for mdl in ('qwen', 'gemma'):
        assert os.path.exists(os.path.join(P19_RES, f'states_{mdl}.npz'))
        assert os.path.exists(os.path.join(P22_RES, f'raw_{mdl}.npz'))
    assert CJK_PUNCT_RE.match('说法')
    assert CJK_PUNCT_RE.match('。')
    assert CJK_PUNCT_RE.match('\n')
    assert not CJK_PUNCT_RE.match('苹果苹果苹果苹果苹果')
    assert not CJK_PUNCT_RE.match('ĠÄŁ')
    assert not CJK_PUNCT_RE.match('')
    # patch consistency with frozen helper
    rng = np.random.default_rng(5)
    Hr = rng.standard_normal((3, 16))
    Hd = rng.standard_normal((3, 16))
    U = np.linalg.svd(Hd - Hr, full_matrices=False)[2][:3]
    assert np.allclose(P19.patch(Hr, Hd, U),
                       Hr + (Hd - Hr) @ (U.T @ U).T)
    log('selftest PASS')


def full_logits(m, H):
    lgs = []
    for st in range(0, H.shape[0], P19.CHUNK):
        with m.t.no_grad():
            lgs.append(m.logits(m.t.tensor(
                H[st:st + P19.CHUNK].astype(np.float32),
                dtype=m.model.lm_head.weight.dtype).cuda()).float()
                .cpu().numpy())
    return np.concatenate(lgs, 0)


def main(model):
    np.random.seed(4338)
    nl = P19.LAYERS_BY_MODEL[model]
    last = nl - 1
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        f'D:/AI2050/Ai2050-OpenOne/models/hf/{TDIR[model]}',
        trust_remote_code=True)
    allowed = allowed_ids(model)
    tok_ids = [P14.CLS_TOKEN1[model][w] for w in P19.CLS_WORDS]
    U_src, _Uc = P19.source_subspaces(model, last)
    U_f3 = np.load(os.path.join(P22_RES, f'raw_{model}.npz'))['U_F3']\
        .astype(np.float64)

    rows = seed_rows()
    ks_idx = {w: i for i, w in enumerate(P19.CLS_WORDS)}
    ks = np.array([ks_idx[r[0]] for r in rows])
    kd = np.array([ks_idx[r[1]] for r in rows])
    rec_seed = [f'{e}算{ks_}' for ks_, kd_, e in rows]
    don_seed = [f'{e}算{kd_}' for ks_, kd_, e in rows]

    mod = importlib.import_module(P19.ENGINE_BY_MODEL[model])
    m = mod.Engine()

    z = np.load(os.path.join(P19_RES, f'states_{model}.npz'))
    Hr = z['H_r'][:156].astype(np.float64)
    Hd = z['H_d'][:156].astype(np.float64)
    steps = [dict(Hr=Hr, Hd=Hd, cont='')]
    cont_hist = np.zeros((156, 0), dtype=np.int64)

    for step in range(1, NSTEP + 1):
        lg = full_logits(m, steps[-1]['Hr'])
        raw1 = np.argmax(lg, axis=1)
        t1 = allowed[np.argmax(lg[:, allowed], axis=1)]
        cont_hist = np.concatenate([cont_hist, t1[:, None]], axis=1)
        cont_texts = [tok.decode(list(row)) for row in cont_hist]
        # per-row prefix re-encode check on a probe class-pair
        n_mismatch = 0
        for i in (0, 78, 155):
            ids_seed = tok.encode(rec_seed[i], add_special_tokens=False)
            ids_ext = tok.encode(rec_seed[i] + cont_texts[i],
                                 add_special_tokens=False)
            if ids_ext[:len(ids_seed)] != ids_seed:
                n_mismatch += 1
        rec_s = [s + c for s, c in zip(rec_seed, cont_texts)]
        don_s = [s + c for s, c in zip(don_seed, cont_texts)]
        Hr2 = P19.capture_last(m, rec_s, nl).astype(np.float64)
        Hd2 = P19.capture_last(m, don_s, nl).astype(np.float64)
        modal = collections.Counter(
            tok.decode([int(t)]) for t in t1).most_common(4)
        raw_modal = collections.Counter(
            tok.decode([int(t)]) for t in raw1).most_common(3)
        log(f'step {step}: modal_allowed={modal} raw_top={raw_modal} '
            f'prefix_mismatch_probes={n_mismatch}')
        steps.append(dict(Hr=Hr2, Hd=Hd2, cont='per-row'))
    m.close()

    m = mod.Engine()
    measure, regime, dose = {}, {}, {}
    for si, st in enumerate(steps):
        Hr_s, Hd_s = st['Hr'], st['Hd']
        D = Hd_s - Hr_s
        base = P19.cls_logits_batch(m, Hr_s.astype(np.float32), tok_ids)
        valid = np.argmax(base, axis=1) == ks
        row = dict(n_valid=int(valid.sum()),
                   base_med=float(round(float(np.median(
                       base[np.arange(156), ks])), 3)))
        arms = dict(src=P19.patch(Hr_s, Hd_s, U_src),
                    f3=P19.patch(Hr_s, Hd_s, U_f3),
                    rand=P19.patch(
                        Hr_s, Hd_s,
                        P19.orthonormal_rows(np.random.default_rng(
                            4338 + si).standard_normal(
                                (3, Hr_s.shape[1])))))
        U_self = np.linalg.svd(D, full_matrices=False)[2][:3]
        arms['self'] = P19.patch(Hr_s, Hd_s, U_self)
        for an, Hp in arms.items():
            lg = P19.cls_logits_batch(m, Hp.astype(np.float32), tok_ids)
            row[f'flip_{an}'] = round(float(
                (np.argmax(lg, axis=1) == kd)[valid].mean()), 4)
        dose[si] = round(float(np.median(np.linalg.norm(
            D @ U_src.T, axis=1))), 2)
        lgfull = full_logits(m, Hr_s)
        top1 = np.argmax(lgfull, axis=1)
        regime[si] = collections.Counter(
            [tok.decode([int(t)]) for t in top1]).most_common(6)
        measure[si] = row
        np.savez_compressed(
            os.path.join(RES, f'states_{model}_step{si}.npz'),
            Hr=Hr_s.astype(np.float32), Hd=Hd_s.astype(np.float32))
        log(f'step {si}: {row}')
    m.close()

    live = sorted(int(k) for k in measure.keys())
    s14 = [i for i in live if i >= 1]
    s14_src = float(np.mean([measure[i]['flip_src'] for i in s14])) \
        if s14 else float('nan')
    s14_f3 = float(np.mean([measure[i]['flip_f3'] for i in s14])) \
        if s14 else float('nan')
    g0_ok = measure[0]['flip_src'] >= G0
    if not g0_ok:
        verdict = 'ANCHOR_FAIL'
    elif s14_src < G_SRC_DEAD and s14_f3 >= G_F3_ALIVE:
        verdict = 'RULE2_GEN_MAINTAINED'
    elif s14_src >= G_SRC_BREAK:
        verdict = 'RULE2_GEN_BREAK'
    elif s14_f3 < G_F3_ALIVE:
        verdict = 'GEN_ENDPOINT_INFO_DEATH'
    else:
        verdict = 'PARTIAL'
    rep = dict(model=model, verdict=verdict, prereg_sha=PREREG_SHA,
               gate=dict(G0=G0, G_SRC_DEAD=G_SRC_DEAD, G_F3_ALIVE=G_F3_ALIVE,
                         G_SRC_BREAK=G_SRC_BREAK,
                         g0_flip_src=measure[0]['flip_src'],
                         s14_src=round(s14_src, 4),
                         s14_f3=round(s14_f3, 4)),
               steps={str(k): v for k, v in measure.items()},
               regime={str(k): v for k, v in regime.items()},
               dose_src={str(k): v for k, v in dose.items()},
               n_steps=len(live))
    np.savez_compressed(
        os.path.join(RES, f'raw_{model}.npz'), prereg_sha=PREREG_SHA,
        cont_hist=cont_hist,
        **{f'base_{si}': None for si in ()})
    log(f'raw saved {model}')
    json.dump(rep, open(os.path.join(RES, f'report_{model}.json'), 'w',
                        encoding='utf-8'), ensure_ascii=False, indent=1,
              default=str)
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
