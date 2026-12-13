# -*- coding: utf-8 -*-
"""P4027: geometric-readout steering (v2 redesign after P4025).

Inject LOEO class ops at the sentence-final period position (width-2)
of COMPLETE base sentences, at L34 residual stream. Readout = change
of alignment cos(h', op^f(c)). Frames = full-sentence suffixes (Q0,
FILL, COMM from P4024). Dose sweep {0.25..2} x alpha_nat.

Prereg: research/glm5/docs/P4027_GEOMSTEER_PREREG_v2.md
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3962_d2_qwen14_cross import build_batch       # noqa: E402

OUT = Path('tests/glm5/result/p4027_geomsteer')
MAT20 = Path('tests/glm5/result/p4020_cone_src/materials.json')
N_LAYERS = 40
INJECT_L = 34
BATCH = 72
FRAMES = {'Q0': '', 'FILL': '，啊啊啊啊。', 'COMM': '，这是常识。'}
DOSES = (0.25, 0.5, 1.0, 1.5, 2.0)


def angle_deg(a, b):
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)
                              + 1e-12))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def forward_blocks(model, ids, pos, mask, width, stop):
    nn = ids.shape[0]
    xb = model.decoder.embed_tokens(ids).cuda()
    ang = model.rope(xb, pos)
    for b in range(stop):
        with model.block(b) as layer:
            q, k, v = model.qkv(layer, xb, ang)
            z = model.attention(layer, q, k, v, mask)
            z = z.reshape(nn, width, -1)
            pp = xb + layer.self_attn.o_proj(z)
            h = layer.post_attention_layernorm(pp)
            hh = model.mlp_hidden(layer, h)
            xb = pp + layer.mlp.down_proj(hh)
    return xb


def tail_states(model, ids, pos, mask, width, xb):
    nn = ids.shape[0]
    ang = model.rope(xb, pos)
    for b in range(INJECT_L, N_LAYERS):
        with model.block(b) as layer:
            q, k, v = model.qkv(layer, xb, ang)
            z = model.attention(layer, q, k, v, mask)
            z = z.reshape(nn, width, -1)
            pp = xb + layer.self_attn.o_proj(z)
            h = layer.post_attention_layernorm(pp)
            hh = model.mlp_hidden(layer, h)
            xb = pp + layer.mlp.down_proj(hh)
    r1 = width - 2
    return xb[range(nn), r1].float().detach().cpu().numpy()


def run_states(model, sentences, add_vecs=None, dose=1.0):
    """Sentence-final-period states at L39 exit (r1=width-2); optional
    per-row injection entering block 34."""
    out = []
    pad = model.tok.pad_token_id
    with model.t.no_grad():
        for st in range(0, len(sentences), BATCH):
            chunk = sentences[st:st + BATCH]
            vecs = None if add_vecs is None else add_vecs[st:st + BATCH]
            ids_list = [model.tok.encode(s, add_special_tokens=False)
                        for s in chunk]
            ids, vb, pos, mask, width = build_batch(ids_list, pad,
                                                    'cuda')
            r1 = width - 2
            assert bool(vb[:, r1].all()), 'r1 not all content'
            xb = forward_blocks(model, ids, pos, mask, width, INJECT_L)
            if vecs is not None:
                nn = ids.shape[0]
                vt = torch.from_numpy(np.ascontiguousarray(
                    np.asarray(vecs, dtype=np.float32))).to(xb.device)
                xb[range(nn), r1] += (dose * vt).to(xb.dtype)
            out.append(tail_states(model, ids, pos, mask, width, xb))
            print(f'packet {st // BATCH + 1}', flush=True)
    return np.concatenate(out, axis=0)


def sign_test_pos(x):
    x = np.asarray(x, dtype=float)
    x = x[x != 0]
    n = len(x)
    if n == 0:
        return 1.0, 0, 0
    npos = int((x > 0).sum())
    from math import comb
    k = max(npos, n - npos)
    p = sum(comb(n, i) for i in range(k, n + 1)) / (2 ** n) * 2
    return min(1.0, p), npos, n


def main(smoke=False):
    t0 = time.time()
    from kv_bf_glm9 import Engine
    m20 = json.loads(MAT20.read_text(encoding='utf-8'))
    e2c = {p['e']: p['c'] for p in m20['pairs']}
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2c)
    if smoke:
        keep_c = sorted(set(e2c.values()))[:4]
        es = [e for e in es if e2c[e] in keep_c]
    OUT.mkdir(parents=True, exist_ok=True)
    model = Engine()

    # ---- 1. LOEO ops per frame (Q0 used for injection; all frames
    #         used as alignment references) -----------------------------
    ops, deltas = {}, {}
    for f, pre in FRAMES.items():
        D = {}
        sents, keys = [], []
        for e in es:
            sents.append(f'{pre}{e}是一种{e2g[e]}。')
            keys.append(('ISA', e))
            sents.append(f'{pre}{e}是一种{e2c[e]}。')
            keys.append(('BASE', e))
        S = run_states(model, sents)
        for i, (kind, e) in enumerate(keys):
            D[(kind, e)] = S[i]
        deltas[f] = {e: D[('ISA', e)] - D[('BASE', e)] for e in es}
        for e in es:
            mates = [x for x in es if e2c[x] == e2c[e] and x != e]
            assert len(mates) == 2
            ops[(f, e)] = (deltas[f][mates[0]] + deltas[f][mates[1]]) / 2
    res = {}
    op_med = float(np.median([np.linalg.norm(ops[('Q0', e)])
                              for e in es]))
    # alpha_nat: injection-site hidden norm (entering block 34) at Q0
    ids, vb, pos, mask, width = build_batch(
        [model.tok.encode(f'{es[0]}是一种{e2c[es[0]]}。',
                          add_special_tokens=False)],
        model.tok.pad_token_id, 'cuda')
    with model.t.no_grad():
        xb0 = forward_blocks(model, ids, pos, mask, width, INJECT_L)
        r1 = width - 2
        h_norm = float(np.linalg.norm(
            xb0[0, r1].float().detach().cpu().numpy()))
    alpha_nat = op_med / max(h_norm, 1e-6)
    res.update({'op_norm_med': op_med, 'h_norm': h_norm,
                'alpha_nat': alpha_nat})
    assert 0.01 < alpha_nat < 10, f'alpha_nat abnormal {alpha_nat}'
    print('alpha_nat', alpha_nat, flush=True)

    # ---- 2. alignment helper -----------------------------------------
    def cosmat(H, ref):
        Hn = H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True),
                            1e-12)
        rn = ref / max(np.linalg.norm(ref), 1e-12)
        return Hn @ rn

    rng = np.random.default_rng(4027)
    hid = int(ops[('Q0', es[0])].shape[0])
    rand_v = {e: (lambda v: v / np.linalg.norm(v) * op_med)(
        rng.standard_normal(hid)) for e in es}

    def arms_at(dose):
        """Returns dict arm -> per-entity delta-cos of h' with own
        class op (Q0 frame reference for same/rand; injected frame for
        cross)."""
        A = {}
        mats = {'same': np.stack([ops[('Q0', e)] for e in es]),
                'cross': np.stack([ops[('Q0', e)] for e in es]),
                'rand': np.stack([rand_v[e] for e in es])}
        # same (Q0)
        base0 = run_states(model, [f'{e}是一种{e2c[e]}。' for e in es])
        inj = run_states(model, [f'{e}是一种{e2c[e]}。' for e in es],
                         add_vecs=mats['same'], dose=dose)
        A['same'] = [cosmat(inj[i:i + 1], ops[('Q0', e)])[0]
                     - cosmat(base0[i:i + 1], ops[('Q0', e)])[0]
                     for i, e in enumerate(es)]
        # cross (FILL, COMM)
        for f in ('FILL', 'COMM'):
            pre = FRAMES[f]
            bf = run_states(model, [f'{pre}{e}是一种{e2c[e]}。'
                                    for e in es])
            inf = run_states(model, [f'{pre}{e}是一种{e2c[e]}。'
                                     for e in es],
                             add_vecs=mats['cross'], dose=dose)
            A[f'cross_{f}'] = [cosmat(inf[i:i + 1], ops[(f, e)])[0]
                               - cosmat(bf[i:i + 1],
                                        ops[(f, e)])[0]
                               for i, e in enumerate(es)]
        # random (Q0)
        ir = run_states(model, [f'{e}是一种{e2c[e]}。' for e in es],
                        add_vecs=mats['rand'], dose=dose)
        A['rand'] = [cosmat(ir[i:i + 1], ops[('Q0', e)])[0]
                     - cosmat(base0[i:i + 1], ops[('Q0', e)])[0]
                     for i, e in enumerate(es)]
        return A

    # ---- 3. dose sweep ------------------------------------------------
    sweep = {}
    for d in DOSES:
        sweep[str(d)] = arms_at(alpha_nat * d)
        print(f'dose {d} done', flush=True)
    res['sweep_delta_cos'] = sweep

    # ---- 4. gates at alpha_nat ----------------------------------------
    s1 = sweep['1.0']['same']
    r1_ = sweep['1.0']['rand']
    p_t1, npos_t1, n_t1 = sign_test_pos(np.array(s1) - np.array(r1_))
    res['g_T1'] = {'same_med': float(np.median(s1)),
                   'rand_med': float(np.median(r1_)),
                   'sign_p': p_t1, 'n_pos': npos_t1, 'n': n_t1,
                   'pass': bool(np.median(s1) > np.median(r1_)
                                and p_t1 < 0.01)}
    # specificity: for each entity, delta-cos toward OWN op vs OTHER
    # class ops after own-op injection at alpha_nat
    base0 = run_states(model, [f'{e}是一种{e2c[e]}。' for e in es])
    inj = run_states(model, [f'{e}是一种{e2c[e]}。' for e in es],
                     add_vecs=np.stack([ops[('Q0', e)] for e in es]),
                     dose=alpha_nat)
    spec = []
    for i, e in enumerate(es):
        own = (cosmat(inj[i:i + 1], ops[('Q0', e)])[0]
               - cosmat(base0[i:i + 1], ops[('Q0', e)])[0])
        others = []
        for e2 in es:
            if e2c[e2] != e2c[e]:
                others.append(
                    cosmat(inj[i:i + 1], ops[('Q0', e2)])[0]
                    - cosmat(base0[i:i + 1],
                             ops[('Q0', e2)])[0])
        spec.append(own - float(np.median(others)))
    p_t2, npos_t2, n_t2 = sign_test_pos(np.array(spec))
    res['g_T2'] = {'spec_med': float(np.median(spec)),
                   'sign_p': p_t2, 'n_pos': npos_t2, 'n': n_t2,
                   'pass': bool(p_t2 < 0.01)}
    cross_meds = [np.median(sweep['1.0'][f'cross_{f}'])
                  for f in ('FILL', 'COMM')]
    ratio = float(np.median(cross_meds)
                  / max(np.median(s1), 1e-9))
    res['g_T3'] = {'cross_meds': [float(m) for m in cross_meds],
                   'same_med': float(np.median(s1)),
                   'ratio': ratio, 'pass': bool(ratio >= 0.5)}
    t1, t2, t3 = res['g_T1']['pass'], res['g_T2']['pass'], \
        res['g_T3']['pass']
    if t1 and t2 and t3:
        verdict = 'INTERV_TRANSFER_V2'
    elif t1 and t2:
        verdict = 'INTERV_FRAMEBOUND_V2'
    elif t1 and not t2:
        verdict = 'NONSPECIFIC_PUSH'
    else:
        verdict = 'GEOM_NULL'
    res['verdict'] = verdict
    res['meta'] = {'mode': 'smoke' if smoke else 'main',
                   'n_entities': len(es), 'model': 'GLM4-9B',
                   'inject_layer': INJECT_L,
                   'prereg': 'P4027_GEOMSTEER_PREREG_v2.md',
                   't_start': time.strftime('%Y-%m-%d %H:%M:%S',
                                            time.localtime(t0))}
    tag = 'smoke' if smoke else 'main'
    (OUT / f'report_{tag}.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float),
        encoding='utf-8')
    show = ['alpha_nat', 'g_T1', 'g_T2', 'g_T3', 'verdict']
    print(json.dumps({k: res.get(k) for k in show}, ensure_ascii=False,
                     indent=1, default=float))
    print(f'wall {(time.time() - t0) / 60:.1f} min', flush=True)


def selftest():
    assert abs(sign_test_pos(np.ones(36))[0]) < 1e-6
    assert abs(sign_test_pos(np.zeros(36))[0] - 1.0) < 1e-9
    m20 = json.loads(MAT20.read_text(encoding='utf-8'))
    e2c = {p['e']: p['c'] for p in m20['pairs']}
    for e in e2c:
        mates = [x for x in e2c if e2c[x] == e2c[e] and x != e]
        assert len(mates) == 2
    # cosmat sanity
    H = np.array([[3.0, 0.0], [0.0, 4.0]])
    ref = np.array([1.0, 0.0])
    Hn = H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-12)
    assert abs(Hn @ (ref / 1.0))[0] - 1.0 < 1e-9
    assert abs((Hn @ ref)[1]) < 1e-9
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
