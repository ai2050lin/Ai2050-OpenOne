# -*- coding: utf-8 -*-
"""P4250: T14 heavy-tail robustification — delete top-1% projection
sentences, test whether the med<0<mean reversal signature is eliminated.
Caliber verbatim from P4099 (P84 material 216 sents, readout r1=width-2,
delta = normalized mean(ISA)-mean(BASE), proj = ISA rows . delta).
Three models: glm / qwen3 / gemma (kv_bf engines, P4239 fwd_step).
Gates: G-A0 dev=0, G-M1 material structure, G-A1 qwen cross-process
direction anchor cos>=0.999 vs P4099 frozen states_L34/L38.npy.
Prereg: tests/glm5/result/p4250_t14_trim/PREREG_v1.md
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(ROOT / 'tests' / 'gpt5'), str(ROOT / 'tests' / 'glm5')]
import p4084_qwrite as P84                                        # noqa: E402
import p4239_t12_gamma_unified as P39                             # noqa: E402
from p3962_d2_qwen14_cross import build_batch                     # noqa: E402

OUT = ROOT / 'tests' / 'glm5' / 'result' / 'p4250_t14_trim'
OUT.mkdir(parents=True, exist_ok=True)
P4099 = ROOT / 'tests' / 'glm5' / 'result' / 'p4099_qtailt7'
BAND = list(range(28, 40))
POS_GATE = 0.5
G_COS_ANCH = 0.999
LOWN = 5
BATCH = 24
SEED = 42500

MODELS = [('glm', 'kv_bf_glm9'), ('qwen', 'kv_bf_qwen14'),
          ('gemma', 'kv_bf_gemma3')]

T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:7.0f}s] {msg}', flush=True)


def material():
    m, keys, idx, e2c, c2g, classes, ce, _st = P84.load_material()
    assert len(keys) == 216, len(keys)
    arms = sorted({P84.arm_of(k) for k in keys})
    pos_of = {k: i for i, k in enumerate(keys)}
    sents = [m['sentences'][k] for k in keys]
    cls_rows = {}
    for c in classes:
        isa, base = [], []
        for e in ce[c]:
            for a in arms:
                kk = f'{a}ISA|{e}|{c2g[e]}'
                kb = f'{a}BASE|{e}|{e2c[e]}'
                assert kk in pos_of and kb in pos_of, (kk, kb)
                isa.append(pos_of[kk])
                base.append(pos_of[kb])
        cls_rows[c] = (np.array(isa, int), np.array(base, int))
    return sents, classes, cls_rows


def capture(mod_name, sents, n_layers, batch=BATCH):
    """Full-layer residual states at readout r1=width-2. (L, n, d) f32."""
    mod = __import__(mod_name)
    m = mod.Engine()
    try:
        t = m.t
        n = len(sents)
        d = m.decoder.embed_tokens.weight.shape[1]
        states = np.zeros((n_layers, n, d), dtype=np.float32)
        with t.no_grad():
            for st_ in range(0, n, batch):
                chunk = sents[st_:st_ + batch]
                nn = len(chunk)
                enc = [m.tok.encode(s, add_special_tokens=False)
                       for s in chunk]
                ids, vb, pos, mask, width = build_batch(
                    enc, m.tok.pad_token_id, 'cuda')
                r1 = width - 2
                assert int(vb[:, r1].sum()) == nn, \
                    f'readout col pad hit width={width}'
                xb = m.decoder.embed_tokens(ids).cuda()
                ang = m.rope(xb, pos)
                for b in range(n_layers):
                    xb, _hh = P39.fwd_step(m, b, xb, ang, mask)
                    states[b, st_:st_ + nn] = xb[
                        np.arange(nn), [r1] * nn].float().cpu().numpy()
                log(f'  packet {st_ // batch + 1}/'
                    f'{(n + batch - 1) // batch} done')
        return states
    finally:
        m.close()
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()


def cell_stats(V, isa, base):
    """Full-caliber delta/proj stats for one (layer, class)."""
    delta = V[isa].mean(axis=0) - V[base].mean(axis=0)
    nd = np.linalg.norm(delta)
    if nd < 1e-9:
        return None
    delta = delta / nd
    proj = V[isa] @ delta
    return delta, proj


def trim_stats(V, isa, base, proj):
    k = max(1, int(round(0.01 * len(isa))))
    keep = np.argsort(proj)[:-k] if k < len(isa) else np.array([], int)
    if len(keep) < 2:
        return None
    isa_k = isa[keep]
    delta2 = V[isa_k].mean(axis=0) - V[base].mean(axis=0)
    nd = np.linalg.norm(delta2)
    if nd < 1e-9:
        return None
    delta2 = delta2 / nd
    proj2 = V[isa_k] @ delta2
    return delta2, proj2, k


def analyze(states, classes, cls_rows):
    n_layers = states.shape[0]
    out = {}
    for L in range(n_layers):
        V = states[L].astype(np.float64)
        per = {}
        for c in classes:
            isa, base = cls_rows[c]
            r = cell_stats(V, isa, base)
            if r is None:
                continue
            delta, proj = r
            full = dict(pos_rate=float((proj > 0).mean()),
                        med=float(np.median(proj)),
                        mean=float(proj.mean()))
            tr = trim_stats(V, isa, base, proj)
            if tr is None:
                per[c] = dict(full=full, trim=None)
                continue
            delta2, proj2, k = tr
            per[c] = dict(
                full=full,
                trim=dict(pos_rate=float((proj2 > 0).mean()),
                          med=float(np.median(proj2)),
                          mean=float(proj2.mean()), k=int(k)),
                cos_dir=float(delta @ delta2),
                rev=bool(full['pos_rate'] < POS_GATE and
                         full['med'] < 0),
                elim=bool(np.median(proj2) > 0))
        out[L] = per
    return out


def verdict_model(an, n_classes):
    cells = []
    for L in BAND:
        for c, v in an.get(L, {}).items():
            if v.get('rev'):
                cells.append((L, c, v))
    n = len(cells)
    if n == 0:
        return 'NOREV', dict(n_cells=0, elim_frac=None)
    elim = sum(1 for _, _, v in cells if v['elim'])
    frac = elim / n
    if n < LOWN:
        tag = 'LOWN'
    elif frac >= 0.8:
        tag = 'ELIMINATES'
    elif frac <= 0.5:
        tag = 'PERSISTS'
    else:
        tag = 'MIXED'
    return tag, dict(n_cells=int(n), elim=int(elim),
                     elim_frac=round(float(frac), 3))


def main(smoke=False):
    sents, classes, cls_rows = material()
    if smoke:
        sents = sents[:6]
        cls_rows = {c: (r[0][r[0] < 6], r[1][r[1] < 6])
                    for c, r in cls_rows.items()
                    if len(r[0][r[0] < 6]) >= 2}
        classes = [c for c in classes if c in cls_rows]
    res = {}
    for tag, mod_name in MODELS:
        # G-A0 determinism (subset double-run)
        if not smoke:
            s_a = capture(mod_name, sents[:6], 6)
            s_b = capture(mod_name, sents[:6], 6)
            dev = float(np.max(np.abs(s_a - s_b)))
            assert dev == 0.0, f'G-A0 dev={dev}'
            log(f'{tag}: G-A0 dev=0 ok')
        n_layers = {'glm': 40, 'qwen': 40, 'gemma': 34}[tag]
        states = capture(mod_name, sents, n_layers)
        np.save(OUT / f'states_{tag}.npy', states)
        an = analyze(states, classes, cls_rows)
        res[tag] = an
        with open(OUT / 'capture_analysis.json', 'w', encoding='utf-8') as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
        log(f'{tag}: analyzed + saved')
    # G-A1 qwen cross-process direction anchor
    ga1 = {}
    if not smoke:
        for Lp in (34, 38):
            old = np.load(P4099 / f'states_L{Lp}.npy').astype(np.float64)
            new = np.load(OUT / 'states_qwen.npy')[Lp].astype(np.float64)
            coses = {}
            for c in classes:
                isa, base = cls_rows[c]
                ro = cell_stats(old, isa, base)
                rn = cell_stats(new, isa, base)
                if ro is None or rn is None:
                    continue
                coses[c] = float(ro[0] @ rn[0])
            mn = min(coses.values())
            ga1[f'L{Lp}'] = dict(min_cos=round(mn, 6),
                                 per_class={k: round(v, 6)
                                            for k, v in coses.items()})
            assert mn >= G_COS_ANCH, f'G-A1 L{Lp} min_cos={mn}'
        anchor_sum = {k: v['min_cos'] for k, v in ga1.items()}
        log(f'G-A1 anchor ok: {json.dumps(anchor_sum)}')
    per_model = {}
    for tag in res:
        if smoke:
            per_model[tag] = 'SMOKE-SKIP'
        else:
            v, stats = verdict_model(res[tag], len(classes))
            per_model[tag] = dict(tag=v, **stats)
    if not smoke:
        tags = [per_model[t]['tag'] if isinstance(per_model[t], dict)
                else per_model[t] for t in per_model]
        if all(x == 'PERSISTS' for x in tags):
            name = 'T14_TRIM_PERSISTENT_ALL'
        elif all(x == 'ELIMINATES' for x in tags):
            name = 'T14_TRIM_ELIMINATED_ALL'
        else:
            name = 'T14_TRIM_' + '_'.join(
                f'{t.upper()}{per_model[t]["tag"] if isinstance(per_model[t], dict) else per_model[t]}'
                for t in per_model)
    else:
        name = 'SMOKE-SKIP'
    report = dict(verdict=name, per_model=per_model, ga1=ga1,
                  band=BAND, pos_gate=POS_GATE, prereg='PREREG_v1.md',
                  seed=SEED, smoke=smoke)
    with open(OUT / 'report_main.json', 'w', encoding='utf-8') as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1, default=float)
    log(f'VERDICT: {name}')
    return name


def selftest():
    log('selftest: trim machine + verdict branches + json')
    rng = np.random.default_rng(SEED)
    # heavy tail rotating the mean direction: majority ISA at (1,2),
    # BASE at origin, one tail row (30,-300) drags mean to (1.29,-1.02)
    # so majority projects negative (med<0<mean); trim top1% -> delta2
    # rotates to (1,2), majority flips positive (eliminated)
    V = rng.normal(size=(110, 32)) * 0.01
    isa = np.arange(100)
    base = np.arange(100, 110)
    V[:100, 0] = 1.0
    V[:100, 1] = 2.0
    V[0, 0] = 30.0
    V[0, 1] = -300.0
    r = cell_stats(V, isa, base)
    delta, proj = r
    assert np.median(proj) < 0 and proj.mean() > 0, 'tail signature setup'
    tr = trim_stats(V, isa, base, proj)
    delta2, proj2, k = tr
    assert k == 1 and np.median(proj2) > 0, 'trim eliminates'
    # no-reversal -> NOREV branch
    an = {L: {} for L in BAND}
    v, st = verdict_model(an, 3)
    assert v == 'NOREV', v
    # json roundtrip with numpy floats/bools
    json.dumps(dict(a=float(np.float64(1.5)), b=bool(np.bool_(True))))
    log('selftest OK')
    return True


if __name__ == '__main__':
    argv = sys.argv[1:]
    if 'selftest' in argv:
        selftest()
    elif 'smoke' in argv:
        main(smoke=True)
    elif 'main' in argv:
        main(smoke=False)
    else:
        print('usage: p4250_t14_trim.py [selftest|smoke|main]')
