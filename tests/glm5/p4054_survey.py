"""P4054 skeleton-axis survey on qwen3-14b & gemma-3-4b (zero GPU),
using p4023 states on 4020 materials (T1-3 x 36 ent x 12 cls).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC20 = ROOT / 'tests/glm5/result/p4020_cone_src'
SRC23 = ROOT / 'tests/glm5/result/p4023_xmodel_frame'
RES = ROOT / 'tests/glm5/result/p4054_survey'
SEED = 4054

MODELS = {
    'qwen14': {'states': 'states_qwen14.npy', 'band': (30, 40)},
    'gemma4': {'states': 'states_gemma4.npy', 'band': (24, 34)},
}


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)
                                 + 1e-12))


def load_inputs():
    m = json.loads((SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    keys = sorted(m['sentences'].keys())
    idx = {k: i for i, k in enumerate(keys)}
    e2c = {p['e']: p['c'] for p in m['pairs']}
    c2g = {p['e']: p['g'] for p in m['pairs']}
    classes = sorted(set(e2c.values()))
    ce = {c: sorted(e for e in e2c if e2c[e] == c) for c in classes}
    return keys, idx, classes, ce, c2g


def class_op_matrix(st, L, idx, classes, ce, c2g):
    h = np.asarray(st[L], dtype=np.float64)
    mu = h.mean(axis=0)
    hr = h - mu
    rows = []
    for c in classes:
        isa, base = [], []
        for e in ce[c]:
            for t in ('T1', 'T2', 'T3'):
                isa.append(idx[f'{t}ISA|{e}|{c2g[e]}'])
                base.append(idx[f'{t}BASE|{e}|{c}'])
        rows.append(hr[isa].mean(axis=0) - hr[base].mean(axis=0))
    return np.stack(rows)


def survey_model(name, cfg, keys, idx, classes, ce, c2g):
    st = np.load(SRC23 / cfg['states'], mmap_mode='r')
    nL = st.shape[0]
    lo, hi = cfg['band']
    axes, mus, energies = {}, {}, {}
    for L in range(lo, hi):
        M = class_op_matrix(st, L, idx, classes, ce, c2g)
        sv = np.linalg.svd(M, compute_uv=False)
        energies[L] = float(sv[0] ** 2 / (sv ** 2).sum())
        _, _, Vt = np.linalg.svd(M, full_matrices=False)
        axes[L] = Vt[0].astype(np.float64)
        h = np.asarray(st[L], dtype=np.float64)
        mus[L] = h.mean(axis=0)
    persist = [abs(cos(axes[L], axes[L + 1]))
               for L in range(lo, hi - 1)]
    mu_orth = [abs(cos(axes[L], mus[L])) for L in range(lo, hi)]
    mu_orth_by_layer = {L: round(abs(cos(axes[L], mus[L])), 4)
                        for L in range(lo, hi)}
    e_med = float(np.median(list(energies.values())))
    p_med = float(np.median(persist))
    o_med = float(np.median(mu_orth))
    log(f'{name}: persist_med={p_med:.3f} mu_orth_med={o_med:.3f} '
        f'sigma1_energy_med={e_med:.3f}')
    return {'persist_med': round(p_med, 4),
            'persist_all': [round(x, 4) for x in persist],
            'mu_orth_med': round(o_med, 4),
            'mu_orth_by_layer': mu_orth_by_layer,
            'sigma1_energy_med': round(e_med, 4),
            'band': [lo, hi]}


def readout_top(model_name, axis):
    """Descriptive: project axis on output matrix, top-20 tokens."""
    try:
        from safetensors.torch import safe_open
        import os
        if model_name == 'gemma4':
            mdir = ROOT / 'models/hf/gemma-3-4b-it'
            key = 'language_model.model.embed_tokens.weight'
        else:
            mdir = ROOT / 'models/hf/Qwen3-14B'
            key = 'lm_head.weight'
        idx = json.loads((mdir / 'model.safetensors.index.json')
                         .read_text(encoding='utf-8'))['weight_map']
        if key not in idx:
            cands = [k for k in idx if 'embed' in k]
            key = cands[0]
        shard = mdir / idx[key]
        with safe_open(str(shard), framework='pt') as f:
            W = f.get_tensor(key)
        W = W.float().numpy()
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(
            str(mdir), local_files_only=True, trust_remote_code=True)
        lg = W @ axis.astype(np.float32)
        order = np.argsort(-lg)
        top = []
        for i in order[:20]:
            s = tok.decode([int(i)]).strip()
            top.append([int(i), s, round(float(lg[i]), 2)])
        bot = []
        for i in order[-20:][::-1]:
            s = tok.decode([int(i)]).strip()
            bot.append([int(i), s, round(float(lg[i]), 2)])
        return {'pos': top, 'neg': bot}
    except Exception as e:   # noqa: BLE001
        return {'error': str(e)[:200]}


def run_main():
    t0 = time.time()
    log('main begin (zero GPU)')
    keys, idx, classes, ce, c2g = load_inputs()
    res = {'meta': {'phase': 4054, 'materials': 'p4020 (216)',
                    'classes': len(classes)}}
    gates = {}
    for name, cfg in MODELS.items():
        r = survey_model(name, cfg, keys, idx, classes, ce, c2g)
        res[name] = r
        g1 = bool(r['persist_med'] >= 0.60)
        g2 = bool(r['mu_orth_med'] <= 0.15)
        g3 = bool(r['sigma1_energy_med'] >= 0.30)
        gates[name] = {'G-U1': g1, 'G-U2': g2, 'G-U3': g3}
        log(f'{name} gates: {gates[name]}')
    ok = sum(1 for g in gates.values()
             if all(g[k] for k in ('G-U1', 'G-U2', 'G-U3')))
    if ok == len(MODELS):
        verdict = 'SURVEY_UNIVERSAL'
    elif ok >= 1:
        verdict = 'SURVEY_PARTIAL'
    else:
        verdict = 'SURVEY_GLM_ONLY'
    # descriptive readout on a mid-deep layer axis
    for name, cfg in MODELS.items():
        st = np.load(SRC23 / cfg['states'], mmap_mode='r')
        lo, hi = cfg['band']
        Lm = (lo + hi) // 2
        M = class_op_matrix(st, Lm, idx, classes, ce, c2g)
        _, _, Vt = np.linalg.svd(M, full_matrices=False)
        res[name]['readout_L{}'.format(Lm)] = readout_top(
            name, Vt[0].astype(np.float64))
        log(f'{name} readout done L{Lm}')
    res['gates'] = gates
    res['verdict'] = verdict
    res['elapsed_s'] = round(time.time() - t0, 1)
    (RES / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1),
        encoding='utf-8')
    log(f'verdict={verdict} elapsed={res["elapsed_s"]}s')


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    H = 64
    # trap1: rank-1 matrix -> sigma1 energy 1, u recovered
    u = rng.standard_normal(H)
    u /= np.linalg.norm(u)
    M = np.stack([2.0 * u + 0.001 * rng.standard_normal(H)
                  for _ in range(12)])
    sv = np.linalg.svd(M, compute_uv=False)
    e = sv[0] ** 2 / (sv ** 2).sum()
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    assert e > 0.999, f'trap1 energy {e}'
    assert abs(abs(cos(Vt[0], u)) - 1) < 1e-3, 'trap1 recovery'
    log('trap1 rank1 PASS')
    # trap2: constant axes -> persist 1
    v2 = rng.standard_normal(H)
    v2 /= np.linalg.norm(v2)
    per = [abs(cos(v2, v2)) for _ in range(9)]
    assert abs(np.median(per) - 1) < 1e-9
    log('trap2 persistence PASS')
    # trap3: mu orthogonality bounds
    m2 = rng.standard_normal(H)
    m2 /= np.linalg.norm(m2)
    w = rng.standard_normal(H)
    w -= (w @ u) * u
    w /= np.linalg.norm(w)
    assert abs(cos(w, u)) < 1e-8 and abs(abs(cos(m2, m2)) - 1) < 1e-12
    log('trap3 orthogonality PASS')
    # trap4: key counts
    keys, idx, classes, ce, c2g = load_inputs()
    assert len(keys) == 216 and len(classes) == 12
    for c in classes:
        for e in ce[c]:
            for t in ('T1', 'T2', 'T3'):
                assert f'{t}ISA|{e}|{c2g[e]}' in idx
                assert f'{t}BASE|{e}|{c}' in idx
    log('trap4 key counts PASS')
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin')
    keys, idx, classes, ce, c2g = load_inputs()
    for name, cfg in MODELS.items():
        st = np.load(SRC23 / cfg['states'], mmap_mode='r')
        M = class_op_matrix(st, cfg['band'][0], idx, classes, ce, c2g)
        assert M.shape == (12, st.shape[2]) and np.isfinite(M).all()
        log(f'{name} op matrix OK {M.shape}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    if a.stage == 'selftest':
        run_selftest()
    elif a.stage == 'smoke':
        run_smoke()
    else:
        run_main()
