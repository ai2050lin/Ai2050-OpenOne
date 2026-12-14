# -*- coding: utf-8 -*-
"""P4133 类端点多样性扫 —— 第三类别对 (工具 vs 载具) 整态阶梯.

复用 P4128 管线 (同后缀 8 token, FIX_W=40), 端点词集换工具/载具.
检验类端点承载轮廓 (P4128: 晚成 L25 11.5% -> L30 87%) 是否类别对无关.
门 G-E1..E4 镜像 P4128 G-C1..C4.
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.dirname(__file__), ROOT + '/tests/gpt5']

import p4122_clozesteer as P122
import p4128_classladder as P128       # _fwd_capture/_fwd_swap/_offline_readout
import perm_utils as PU

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'result',
                   'p4133_class2_ladder')
os.makedirs(RES, exist_ok=True)

SUF = P128.SUF
TOOLS = [' hammer', ' wrench', ' drill', ' saw', ' nail', ' screw',
         ' file', ' shovel', ' rake', ' bolt', ' nut', ' blade', ' brush']
VEHICLES = [' car', ' truck', ' bus', ' train', ' boat', ' van', ' jeep',
            ' taxi', ' wagon', ' trailer', ' tractor', ' scooter', ' bike']

PLACES = [
    'in the repair shop', 'in the driveway', 'in the garage',
    'at the construction site', 'in the parking lot', 'in the tool shed',
    'at the dealership', 'in the workshop', 'by the workbench',
    'in the loading dock', 'at the car wash', 'in the hardware store',
    'at the service station', 'in the warehouse', 'by the roadside',
    'on the factory floor', 'at the junkyard', 'in the storage room',
    'by the highway', 'in the rental fleet lot', 'at the farm yard',
    'in the basement workshop', 'at the pit stop', 'in the cargo bay',
    'by the tow lane', 'in the equipment room', 'at the freight yard',
    'in the mechanic bay', 'by the loading ramp', 'in the depot',
    'at the truck stop', 'on the assembly line', 'by the ferry dock',
    'in the maintenance hangar', 'at the drive-in', 'in the supplier yard',
    'by the rail siding', 'in the tech bench room', 'at the fleet office',
    'in the garage loft',
]
VERBS = ['the mechanic picked up a heavy tool',
         'the driver started a large vehicle']

N_PERM = 4000
N_BOOT = 4000
SEED = 4133
LAYERS = 40
MID = 20
BAND = (26, 34)


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def build_texts():
    texts, fam = [], []
    for p in PLACES:
        texts.append(f'{p}, {VERBS[0]}' + SUF)
        fam.append(0)
        texts.append(f'{p}, {VERBS[1]}' + SUF)
        fam.append(1)
    return texts, np.array(fam)


def twins(kind):
    n = len(PLACES)
    if kind == 'tv':
        return {2 * i + 1: 2 * i for i in range(n)}
    if kind == 'pp':
        return {2 * i + 1: 2 * ((i + 1) % n) + 1 for i in range(n)}
    raise KeyError(kind)


def run_selftest():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        os.path.join(ROOT, 'models', 'hf', 'qwen3-14b'),
        trust_remote_code=True)
    texts, fam = build_texts()
    assert len(texts) == 80 and len(PLACES) == 40
    for w in TOOLS + VEHICLES:
        ids = tok.encode(w, add_special_tokens=False)
        assert len(ids) == 1 and tok.decode(ids) == w, f'word {w!r} broken'
    suf = tok.encode(SUF, add_special_tokens=False)
    assert len(suf) == P128.SUF_LEN
    for t in texts:
        ids = tok.encode(t, add_special_tokens=False)
        assert ids[-P128.SUF_LEN:] == suf
        assert len(ids) <= P128.FIX_W - P128.SUF_LEN
    m = twins('tv')
    assert len(set(m.values())) == 40 and all(m[2 * i + 1] == 2 * i
                                              for i in range(40))
    log('selftest PASS (vocab-decode, suffix, len-budget, maps)')
    return True


def run_smoke():
    from kv_bf_qwen14 import Engine
    texts, fam = build_texts()
    model = Engine()
    sub = [0, 1, 2, 3]
    lg, _ = P128._fwd_capture(model, [texts[i] for i in sub])
    tid = np.array([model.tok.encode(w, add_special_tokens=False)[0]
                    for w in TOOLS])
    vid = np.array([model.tok.encode(w, add_special_tokens=False)[0]
                    for w in VEHICLES])
    bg = P128.gap_of(P122.softmax(lg), tid, vid)
    log(f'smoke base gaps: {bg.round(4).tolist()}')
    assert bg[0] > bg[1], 'tool ctx must raise tool gap'
    _, ds = P128._fwd_capture(model, [texts[0]])
    lg_val = P128._fwd_swap(model, [texts[1]], ds,
                            set(range(1, LAYERS + 1)), 'all')
    lg_off = P128._offline_readout(model, ds[:, -1])
    dev = float(np.abs(lg_val[0] - lg_off[0]).max())
    lg39 = P128._fwd_swap(model, [texts[1]], ds, set(range(1, LAYERS)),
                          'all')
    q39 = P122.softmax(lg39)
    d39 = P128.gap_of(q39, tid, vid)[0] - bg[1]
    log(f'FULL_val dev={dev:.6f}; FULL_L39 dGap={d39:+.4f}')
    assert dev < 1e-3 and d39 > 0
    log('smoke PASS')
    return True


def run_main():
    from kv_bf_qwen14 import Engine
    texts, fam = build_texts()
    n = len(texts)
    model = Engine()
    tid = np.array([model.tok.encode(w, add_special_tokens=False)[0]
                    for w in TOOLS])
    vid = np.array([model.tok.encode(w, add_special_tokens=False)[0]
                    for w in VEHICLES])
    log('baseline begin')
    base_logits = np.zeros((n, model.model.lm_head.out_features),
                           dtype=np.float32)
    t0 = time.time()
    for s in range(0, n, 16):
        lg, _ = P128._fwd_capture(model, texts[s:s + 16])
        base_logits[s:s + 16] = lg
        log(f'baseline {s // 16 + 1}/{(n + 15) // 16} '
            f'elapsed={time.time() - t0:.0f}s')
    base_P = P122.softmax(base_logits)
    base_gap = P128.gap_of(base_P, tid, vid)
    t_rows = np.where(fam == 0)[0]
    v_rows = np.where(fam == 1)[0]
    nat_gap = float(base_gap[t_rows].mean() - base_gap[v_rows].mean())
    log(f'natural gap = {nat_gap:.4f} (tool {base_gap[t_rows].mean():.4f} '
        f'/ veh {base_gap[v_rows].mean():.4f})')

    dmap = twins('tv')
    dmap_pp = twins('pp')
    band = list(range(BAND[0], BAND[1] + 1))
    conds = [
        ('lastpos_L25', 'tv', set([25]), 'last'),
        ('allpos_L20', 'tv', set([MID]), 'all'),
        ('allpos_L25', 'tv', set([25]), 'all'),
        ('allpos_L30', 'tv', set([30]), 'all'),
        ('allpos_band', 'tv', set(band), 'all'),
        ('lastpos_allL', 'tv', set(range(1, LAYERS + 1)), 'last'),
        ('FULL_L39', 'tv', set(range(1, LAYERS)), 'all'),
        ('FULL_val', 'tv', set(range(1, LAYERS + 1)), 'all'),
        ('FULL_pp', 'pp', set(range(1, LAYERS)), 'all'),
    ]
    dcache = {}

    def donors_batch(kind, rows):
        dm = dmap if kind == 'tv' else dmap_pp
        need = sorted({int(dm[r]) for r in rows if int(dm[r]) not in dcache})
        for s in range(0, len(need), 16):
            ch = need[s:s + 16]
            _, st = P128._fwd_capture(model, [texts[d] for d in ch])
            for k, d in enumerate(ch):
                dcache[d] = st[k]
        return np.stack([dcache[int(dm[r])] for r in rows])

    gap_res = {}
    t1 = time.time()
    for k, (name, kind, layers, pos_mode) in enumerate(conds):
        rows = v_rows
        g_v = np.zeros(n)
        for s in range(0, len(rows), 16):
            rr = rows[s:s + 16]
            dst = donors_batch(kind, rr)
            lg = P128._fwd_swap(model, [texts[r] for r in rr], dst,
                                layers, pos_mode)
            q = P122.softmax(lg)
            for k2, r in enumerate(rr):
                g_v[r] = P128.gap_of(q[k2:k2 + 1], tid, vid)[0]
        gap_res[name] = g_v
        log(f'cond {k + 1}/{len(conds)} {name}: '
            f'dGap={(g_v[rows] - base_gap[rows]).mean():+.4f} '
            f'elapsed={time.time() - t1:.0f}s')

    gap_off = np.zeros(n)
    for s in range(0, len(v_rows), 16):
        rr = v_rows[s:s + 16]
        dst = donors_batch('tv', rr)
        lg_off = P128._offline_readout(model, dst[:, -1])
        q_off = P122.softmax(lg_off)
        for k2, r in enumerate(rr):
            gap_off[r] = P128.gap_of(q_off[k2:k2 + 1], tid, vid)[0]
    med_dev = float(np.median([abs(gap_res['FULL_val'][r] - gap_off[r])
                               for r in v_rows]))
    g_e3 = bool(med_dev < 1e-6)
    log(f'G-E3 machinery: med dev={med_dev:.6f} pass={g_e3}')

    def rec(name):
        d = (gap_res[name] - base_gap)[v_rows]
        return float(d.mean() / nat_gap), d

    ladder = ['lastpos_L25', 'allpos_L20', 'allpos_L25', 'allpos_L30',
              'allpos_band', 'lastpos_allL', 'FULL_L39']
    recs, deltas = {}, {}
    for nm in ladder:
        recs[nm], deltas[nm] = rec(nm)
        log(f'rec[{nm}] = {recs[nm]:+.4f}')
    d7 = deltas['FULL_L39']
    p_e1 = PU.signflip_perm_p(d7, n_perm=N_PERM, seed=SEED, tail='upper')
    g_e1 = bool(recs['FULL_L39'] >= 0.50 and p_e1 < 0.01)
    g_e2 = bool(recs['allpos_L20'] - 0.02 <= recs['allpos_L25'] and
                recs['allpos_L25'] - 0.02 <= recs['allpos_band'] and
                recs['allpos_band'] <= recs['FULL_L39'] + 0.05)
    d9 = (gap_res['FULL_pp'] - base_gap)[v_rows]
    p_e4 = PU.signflip_perm_p(d9, n_perm=N_PERM, seed=SEED + 1,
                              two_sided=True)
    g_e4 = bool(p_e4 >= 0.05 and abs(d9.mean()) < 0.5 * abs(d7.mean()))
    lo, hi, _ = PU.bootstrap_ci(d7, n_boot=N_BOOT, seed=SEED + 2)
    log(f'G-E1 p={p_e1:.4f} pass={g_e1}; G-E2={g_e2}; G-E4 p={p_e4:.4f} '
        f'pass={g_e4}; CI=[{lo / nat_gap:.3f},{hi / nat_gap:.3f}]')
    verdict = ('SUFFICIENCY_FULL_CLOSED_CLASS2' if (g_e1 and g_e3 and g_e2)
               else 'LADDER_PARTIAL' if g_e1 and g_e3 else
               'STATE_NOT_CARRY_CLASS' if g_e3 else 'MACHINERY_FAIL')
    log(f'VERDICT: {verdict}')
    rep = {
        'phase': 4133, 'pair': 'tools_vs_vehicles', 'nat_gap': nat_gap,
        'recs': recs,
        'gates': {'G-E1': g_e1, 'G-E2': g_e2, 'G-E3': g_e3, 'G-E4': g_e4},
        'p_full': float(p_e1), 'p_placebo': float(p_e4),
        'rec_full_ci': [float(lo / nat_gap), float(hi / nat_gap)],
        'verdict': verdict,
        'per_sentence': {
            'base_gap': base_gap.tolist(),
            **{nm: gap_res[nm].tolist() for nm in gap_res}},
        'fam': fam.tolist(),
    }
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    log('report saved')


if __name__ == '__main__':
    stage = sys.argv[sys.argv.index('--stage') + 1] if '--stage' in \
        sys.argv else 'selftest'
    {'selftest': run_selftest, 'smoke': run_smoke,
     'main': run_main}[stage]()
