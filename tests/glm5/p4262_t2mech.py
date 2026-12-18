"""P4262: qwen T2 template entity-specificity disappearance mechanism
(zero GPU diagnosis; P4254 registered anomaly).

P4254 part_b: qwen T2 0/13 deep-layer hits (T1=9/T3=10). med_delta is
positive and non-trivial in T2 but perm_z small -> primary hypothesis:
permutation null variance inflation. Diagnostics D1-D4 per PREREG.
Machinery verbatim P4112; states frozen p4023_xmodel_frame.
"""
import json
import os
import sys
import time

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
import p4112_t15refine as P112                              # noqa: E402
import p4254_t7_closure as P54                              # noqa: E402
import p4065_driftsem as P65                                # noqa: E402
import p4070_entitycirc as P70                              # noqa: E402

RES = 'tests/glm5/result/p4262_t2mech'
SEED = 4254          # P4254 part_b seed base (SEED + L)
N_PERM = 200
N_PERM_1K = 1000
QWEN = ('qwen14', 'p4023_xmodel_frame/states_qwen14.npy')
T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:6.0f}s] {msg}', flush=True)


def build_P(st, deep, tok_dir, ents, ent_of):
    """P matrices (rows x entities) for deep layers, P4254 caliber."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
    wids = P70.entity_vocab(tok, ents)
    elists = [wids[e] for e in ents]
    W, nw, eps = P112.load_head(tok_dir)
    Vh = W.shape[0]
    P = {}
    for L in deep:
        h = np.asarray(st[L], dtype=np.float64)
        hn = P112.rmsnorm(h, nw, eps)
        hn = hn / np.maximum(np.linalg.norm(hn, axis=1, keepdims=True),
                             1e-12)
        rk = P112.rank_of((hn.astype(np.float32) @ W.T).astype(np.float32))
        Pl = np.zeros((len(ent_of), len(elists)))
        for e, ids in enumerate(elists):
            Pl[:, e] = rk[:, ids].mean(axis=1) / Vh
        P[L] = Pl
        log(f'L{L}: P built')
    return P


def perm_run(Pm, ent_ix, cls_list, n_perm, seed):
    return P112.within_class_perm(Pm, ent_ix, cls_list, n_perm=n_perm,
                                  seed=seed)


def main():
    os.makedirs(RES, exist_ok=True)
    name, st_rel = QWEN
    st = np.load(os.path.join('tests/glm5/result', st_rel), mmap_mode='r')
    D, keys, ents, cls_of, ent_of = P54.material()
    tok_dir = P54.MODELS[1][2]
    deep = P54.DEEP[name]
    ent_ix = np.array([ents.index(e) for e in ent_of])
    tpl_of = [k.split('|')[0][:2] for k in keys]
    rows = {t: np.array([i for i, k in enumerate(keys)
                         if k.split('|')[0][:2] == t])
            for t in ('T1', 'T2', 'T3')}
    log(f'states {st.shape}, deep {deep[0]}..{deep[-1]}')
    # trap-C coverage
    cov = {}
    for t, rr in rows.items():
        cls_counts = {}
        for i in rr:
            c = cls_of[i]
            cls_counts.setdefault(c, set()).add(ent_of[i])
        cov[t] = dict(n_rows=len(rr),
                      n_cls=len(cls_counts),
                      ents_per_cls={c: len(v)
                                    for c, v in sorted(cls_counts.items())})
    log('coverage: ' + json.dumps(cov))

    P = build_P(st, deep, tok_dir, ents, ent_of)
    # D1: null variance decomposition, 13 layers x 3 templates
    d1 = {}
    for L in deep:
        for t in ('T1', 'T2', 'T3'):
            rr = rows[t]
            r = perm_run(P[L][rr], ent_ix[rr], [cls_of[i] for i in rr],
                         N_PERM, SEED + L)
            d1[f'L{L}_{t}'] = dict(med=round(r['med_delta'], 5),
                                   p=r['p'], z=round(r['perm_z'], 3))
    # reproduce check vs P4254 detail (trap-B style, logged as anchor)
    prev = json.load(open('tests/glm5/result/p4254_t7_closure/'
                          'raw_parts.json', encoding='utf-8'))
    det_prev = prev['part_b']['qwen14']['detail']
    devs = {k: abs(d1[k]['med'] - det_prev[k]['med_delta'])
            for k in d1 if k in det_prev}
    max_dev = max(devs.values())
    log(f'trap-B reproduction vs P4254: max_dev={max_dev:.5f} '
        f'(bit-exact pipeline: {max_dev < 1e-4})')
    # D2: outlier entity scan at L34/L38, T2 vs T1
    def entity_dobs(L, t):
        rr = rows[t]
        Pm = P[L][rr]
        eix = ent_ix[rr]
        cl = [cls_of[i] for i in rr]
        own = Pm[np.arange(len(rr)), eix]
        omask = np.ones(Pm.shape, dtype=bool)
        omask[np.arange(len(rr)), eix] = False
        dob = np.full(len(rr), np.nan)
        for c in set(cl):
            rws = [i for i in range(len(rr)) if cl[i] == c]
            o = np.where(omask[rws], Pm[rws], np.nan)
            om = np.nanmedian(o, axis=1)
            dob[rws] = own[rws] - om
        out = {}
        for e in sorted(set(ent_of[i] for i in rr)):
            m = [i for i in range(len(rr)) if ent_of[rr[i]] == e]
            out[e] = round(float(np.median(dob[m])), 4)
        return out
    d2 = {f'L{L}_{t}': entity_dobs(L, t)
          for L in (34, 38) for t in ('T1', 'T2')}
    neg_t2 = {L: {e: v for e, v in d2[f'L{L}_T2'].items() if v < -0.2}
              for L in (34, 38)}
    log('D2 T2 negative entities: ' + json.dumps(neg_t2))
    # D3: 1000 perms at L30/34/38 T2
    d3 = {}
    for L in (30, 34, 38):
        rr = rows['T2']
        r = perm_run(P[L][rr], ent_ix[rr], [cls_of[i] for i in rr],
                     N_PERM_1K, SEED + L)
        d3[f'L{L}'] = dict(p=r['p'], z=round(r['perm_z'], 3),
                           med=round(r['med_delta'], 5))
        log(f'D3 L{L} T2 1k-perm: p={r["p"]:.4f} z={r["perm_z"]:.2f}')
    # D4: robust statistic at L34/L38 T2 — drop most-negative entity
    d4 = {}
    for L in (34, 38):
        rr = rows['T2']
        eix = ent_ix[rr]
        dob_e = d2[f'L{L}_T2']
        worst = min(dob_e, key=dob_e.get)
        keep = np.array([i for i in range(len(rr))
                         if ent_of[rr[i]] != worst])
        r = perm_run(P[L][rr][keep], eix[keep],
                     [cls_of[rr[i]] for i in keep], N_PERM, SEED + L)
        d4[f'L{L}'] = dict(drop_entity=worst, p=r['p'],
                           z=round(r['perm_z'], 3),
                           med=round(r['med_delta'], 5))
        log(f'D4 L{L} T2 drop {worst}: p={r["p"]:.4f} '
            f'z={r["perm_z"]:.2f}')
    # verdict per PREREG
    # variance inflation: perm sd ratio needs raw meds; use z as proxy:
    # z = (med - mu)/sd, so sd ~ med/z for positive z. Use layers with z>0.
    infl_layers = 0
    for L in deep:
        t2, t1 = d1[f'L{L}_T2'], d1[f'L{L}_T1']
        if t1['med'] > 1e-6 and t2['med'] >= 0.5 * t1['med']:
            sd_ratio = (t2['med'] / max(abs(t2['z']), 1e-3)) / \
                       (t1['med'] / max(abs(t1['z']), 1e-3))
            if sd_ratio > 2:
                infl_layers += 1
    d3_hits = sum(1 for v in d3.values() if v['p'] < 0.05)
    d4_hits = sum(1 for v in d4.values() if v['p'] < 0.05)
    rep = dict(trap_repro_max_dev=round(max_dev, 6), coverage=cov,
               D1=d1, D2=d2, D2_neg=neg_t2, D3=d3, D4=d4,
               infl_layers=infl_layers, d3_hits=d3_hits,
               d4_hits=d4_hits)
    if max_dev >= 1e-4:
        rep['verdict'] = 'REPRO_FAIL'
    elif infl_layers >= 5 and d4_hits >= 1:
        rep['verdict'] = 'T2_NULL_VARIANCE_OUTLIER_DRIVEN'
    elif infl_layers >= 5:
        rep['verdict'] = 'T2_NULL_VARIANCE_INFLATED'
    elif d3_hits >= 2:
        rep['verdict'] = 'T2_UNDERPOWERED'
    else:
        rep['verdict'] = 'T2_SIGNAL_GENUINELY_WEAK'
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    log('VERDICT: ' + rep['verdict'])


def run_selftest():
    rng = np.random.default_rng(1)
    # planted entity signal: own column elevated
    n, n_e = 24, 4
    Pm = rng.standard_normal((n, n_e)) * 0.1
    ent = np.array([i % n_e for i in range(n)])
    Pm[np.arange(n), ent] += 1.0
    cls = [i // 6 for i in range(n)]
    r = P112.within_class_perm(Pm, ent, cls, n_perm=100, seed=1)
    assert r['p'] < 0.05 and r['med_delta'] > 0, f'trap-A {r}'
    print('trap-A planted PASS', r['p'])
    print('selftest OK')


if __name__ == '__main__':
    arg = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if arg == 'selftest':
        run_selftest()
    elif arg == 'main':
        main()
    else:
        print('usage: p4262_t2mech.py [selftest|main]')
