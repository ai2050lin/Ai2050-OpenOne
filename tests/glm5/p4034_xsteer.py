# -*- coding: utf-8 -*-
"""P4034: cross-model geometric steering (4027 protocol on
qwen3-14B and gemma-3-4b-it).

Per-model parametrized: inject LOEO class ops at the sentence-final
period position, readout = change of alignment with own class op.
Gates G-T1/T2/T3 identical to P4027 (frozen).

Usage: main qwen | main gemma | smoke qwen | smoke gemma
Prereg: research/glm5/docs/P4034_XSTEER_PREREG_v1.md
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

OUT = Path('tests/glm5/result/p4034_xsteer')
MAT20 = Path('tests/glm5/result/p4020_cone_src/materials.json')
FRAMES = {'Q0': '', 'FILL': '，啊啊啊啊。', 'COMM': '，这是常识。'}
DOSES = (0.25, 0.5, 1.0, 1.5, 2.0)

MODELS = {
    'qwen': {'engine': 'kv_bf_qwen14', 'flow': 'plain',
             'n_layers': 40, 'inject_l': 34, 'batch': 36,
             'label': 'Qwen3-14B'},
    'gemma': {'engine': 'kv_bf_gemma3', 'flow': 'sandwich',
              'n_layers': 34, 'inject_l': 29, 'batch': 48,
              'label': 'gemma-3-4b-it'},
}


def block_step(model, layer, xb, ang, mask, width, flow):
    nn = xb.shape[0]
    q, k, v = model.qkv(layer, xb, ang)
    z = model.attention(layer, q, k, v, mask)
    z = z.reshape(nn, width, -1)
    if flow == 'plain':
        pp = xb + layer.self_attn.o_proj(z)
        h = layer.post_attention_layernorm(pp)
        hh = model.mlp_hidden(layer, h)
        return pp + layer.mlp.down_proj(hh)
    pp = xb + layer.post_attention_layernorm(layer.self_attn.o_proj(z))
    h = layer.pre_feedforward_layernorm(pp)
    hh = model.mlp_hidden(layer, h)
    return pp + layer.post_feedforward_layernorm(layer.mlp.down_proj(hh))


def run_states(model, spec, sentences, add_vecs=None, dose=1.0):
    """Final-layer exit states at r1=width-2; optional per-row injection
    entering block inject_l."""
    out = []
    pad = model.tok.pad_token_id
    NL = spec['n_layers']
    IL = spec['inject_l']
    with model.t.no_grad():
        for st in range(0, len(sentences), spec['batch']):
            chunk = sentences[st:st + spec['batch']]
            vecs = None if add_vecs is None else add_vecs[st:st + spec['batch']]
            ids_list = [model.tok.encode(s, add_special_tokens=False)
                        for s in chunk]
            ids, vb, pos, mask, width = build_batch(ids_list, pad,
                                                    'cuda')
            r1 = width - 2
            assert bool(vb[:, r1].all()), 'r1 not all content'
            nn = ids.shape[0]
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(IL):
                with model.block(b) as layer:
                    xb = block_step(model, layer, xb, ang, mask, width,
                                    spec['flow'])
            if vecs is not None:
                vt = torch.from_numpy(np.ascontiguousarray(
                    np.asarray(vecs, dtype=np.float32))).to(xb.device)
                xb[range(nn), r1] += (dose * vt).to(xb.dtype)
            ang = model.rope(xb, pos)
            for b in range(IL, NL):
                with model.block(b) as layer:
                    xb = block_step(model, layer, xb, ang, mask, width,
                                    spec['flow'])
            out.append(xb[range(nn), r1].float().detach().cpu()
                       .numpy())
            print(f'packet {st // spec['batch'] + 1}', flush=True)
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


def cosmat(H, ref):
    Hn = H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True),
                        1e-12)
    rn = ref / max(np.linalg.norm(ref), 1e-12)
    return Hn @ rn


def main(smoke=False, mkey='qwen'):
    t0 = time.time()
    spec = MODELS[mkey]
    m20 = json.loads(MAT20.read_text(encoding='utf-8'))
    e2c = {p['e']: 'c' for p in []}          # placeholder removed below
    e2c = {p['e']: p['c'] for p in m20['pairs']}
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2c)
    if smoke:
        keep_c = sorted(set(e2c.values()))[:4]
        es = [e for e in es if e2c[e] in keep_c]
    OUT.mkdir(parents=True, exist_ok=True)
    eng_mod = __import__(spec['engine'])
    model = eng_mod.Engine()
    # engine attribute sanity (flows verified in 4017/4018)
    with model.block(0) as layer:
        if spec['flow'] == 'sandwich':
            assert hasattr(layer, 'pre_feedforward_layernorm')
            assert hasattr(layer, 'post_feedforward_layernorm')
        else:
            assert hasattr(layer, 'post_attention_layernorm')
    assert spec['inject_l'] < spec['n_layers']

    # ---- 1. LOEO ops per frame ---------------------------------------
    ops = {}
    for f, pre in FRAMES.items():
        sents, keys = [], []
        for e in es:
            sents.append(f'{pre}{e}是一种{e2g[e]}。')
            keys.append(('ISA', e))
            sents.append(f'{pre}{e}是一种{e2c[e]}。')
            keys.append(('BASE', e))
        S = run_states(model, spec, sents)
        D = {keys[i]: S[i] for i in range(len(keys))}
        for e in es:
            mates = [x for x in es if e2c[x] == e2c[e] and x != e]
            assert len(mates) == 2
            ops[(f, e)] = ((D[('ISA', mates[0])] - D[('BASE', mates[0])])
                           + (D[('ISA', mates[1])] - D[('BASE', mates[1])])) / 2
    res = {'model': spec['label'], 'inject_layer': spec['inject_l']}
    op_med = float(np.median([np.linalg.norm(ops[('Q0', e)])
                              for e in es]))
    ids, vb, pos, mask, width = build_batch(
        [model.tok.encode(f'{es[0]}是一种{e2c[es[0]]}。',
                          add_special_tokens=False)],
        model.tok.pad_token_id, 'cuda')
    with model.t.no_grad():
        nn = ids.shape[0]
        xb0 = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb0, pos)
        for b in range(spec['inject_l']):
            with model.block(b) as layer:
                xb0 = block_step(model, layer, xb0, ang, mask, width,
                                 spec['flow'])
        h_norm = float(np.linalg.norm(
            xb0[0, width - 2].float().detach().cpu().numpy()))
    alpha_nat = op_med / max(h_norm, 1e-6)
    res.update({'op_norm_med': op_med, 'h_norm': h_norm,
                'alpha_nat': alpha_nat})
    assert 0.01 < alpha_nat < 10, f'alpha_nat abnormal {alpha_nat}'
    print('alpha_nat', alpha_nat, flush=True)

    rng = np.random.default_rng(4034)
    hid = int(ops[('Q0', es[0])].shape[0])
    rand_v = {e: (lambda v: v / np.linalg.norm(v) * op_med)(
        rng.standard_normal(hid)) for e in es}

    def arms_at(dose):
        A = {}
        mats_same = np.stack([ops[('Q0', e)] for e in es])
        base0 = run_states(model, spec,
                           [f'{e}是一种{e2c[e]}。' for e in es])
        inj = run_states(model, spec,
                         [f'{e}是一种{e2c[e]}。' for e in es],
                         add_vecs=mats_same, dose=dose)
        A['same'] = [cosmat(inj[i:i + 1], ops[('Q0', e)])[0]
                     - cosmat(base0[i:i + 1], ops[('Q0', e)])[0]
                     for i, e in enumerate(es)]
        for f in ('FILL', 'COMM'):
            pre = FRAMES[f]
            bf = run_states(model, spec,
                            [f'{pre}{e}是一种{e2c[e]}。' for e in es])
            inf = run_states(model, spec,
                             [f'{pre}{e}是一种{e2c[e]}。' for e in es],
                             add_vecs=mats_same, dose=dose)
            A[f'cross_{f}'] = [cosmat(inf[i:i + 1], ops[(f, e)])[0]
                               - cosmat(bf[i:i + 1],
                                        ops[(f, e)])[0]
                               for i, e in enumerate(es)]
        mats_r = np.stack([rand_v[e] for e in es])
        ir = run_states(model, spec,
                        [f'{e}是一种{e2c[e]}。' for e in es],
                        add_vecs=mats_r, dose=dose)
        A['rand'] = [cosmat(ir[i:i + 1], ops[('Q0', e)])[0]
                     - cosmat(base0[i:i + 1], ops[('Q0', e)])[0]
                     for i, e in enumerate(es)]
        return A

    sweep = {}
    for d in DOSES:
        sweep[str(d)] = arms_at(alpha_nat * d)
        print(f'dose {d} done', flush=True)
    res['sweep_delta_cos'] = sweep

    s1 = sweep['1.0']['same']
    r1_ = sweep['1.0']['rand']
    p_t1, npos_t1, n_t1 = sign_test_pos(np.array(s1) - np.array(r1_))
    res['g_T1'] = {'same_med': float(np.median(s1)),
                   'rand_med': float(np.median(r1_)),
                   'sign_p': p_t1, 'n_pos': npos_t1, 'n': n_t1,
                   'pass': bool(np.median(s1) > np.median(r1_)
                                and p_t1 < 0.01)}
    base0 = run_states(model, spec,
                       [f'{e}是一种{e2c[e]}。' for e in es])
    inj = run_states(model, spec,
                     [f'{e}是一种{e2c[e]}。' for e in es],
                     add_vecs=np.stack([ops[('Q0', e)] for e in es]),
                     dose=alpha_nat)
    spec_v = []
    for i, e in enumerate(es):
        own = (cosmat(inj[i:i + 1], ops[('Q0', e)])[0]
               - cosmat(base0[i:i + 1], ops[('Q0', e)])[0])
        others = []
        for e2 in es:
            if e2c[e2] != e2c[e]:
                others.append(
                    cosmat(inj[i:i + 1], ops[('Q0', e2)])[0]
                    - cosmat(base0[i:i + 1], ops[('Q0', e2)])[0])
        spec_v.append(own - float(np.median(others)))
    p_t2, npos_t2, n_t2 = sign_test_pos(np.array(spec_v))
    res['g_T2'] = {'spec_med': float(np.median(spec_v)),
                   'sign_p': p_t2, 'n_pos': npos_t2, 'n': n_t2,
                   'pass': bool(p_t2 < 0.01)}
    cross_meds = [float(np.median(sweep['1.0'][f'cross_{f}']))
                  for f in ('FILL', 'COMM')]
    ratio = float(np.median(cross_meds)
                  / max(float(np.median(s1)), 1e-9))
    res['g_T3'] = {'cross_meds': cross_meds,
                   'same_med': float(np.median(s1)),
                   'ratio': ratio, 'pass': bool(ratio >= 0.5)}
    t1, t2, t3 = res['g_T1']['pass'], res['g_T2']['pass'], \
        res['g_T3']['pass']
    if t1 and t2 and t3:
        verdict = 'INTERV_TRANSFER_X'
    elif t1 and t2:
        verdict = 'INTERV_FRAMEBOUND_X'
    elif t1 and not t2:
        verdict = 'NONSPECIFIC_PUSH'
    else:
        verdict = 'GEOM_NULL'
    res['verdict'] = verdict
    res['meta'] = {'mode': 'smoke' if smoke else 'main',
                   'n_entities': len(es), 'mkey': mkey,
                   'prereg': 'P4034_XSTEER_PREREG_v1.md',
                   't_start': time.strftime('%Y-%m-%d %H:%M:%S',
                                            time.localtime(t0))}
    tag = 'smoke' if smoke else 'main'
    (OUT / f'report_{tag}_{mkey}.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float),
        encoding='utf-8')
    print(json.dumps({k: res.get(k) for k in
                      ('model', 'alpha_nat', 'g_T1', 'g_T2', 'g_T3',
                       'verdict')}, ensure_ascii=False, indent=1,
                     default=float))
    print(f'wall {(time.time() - t0) / 60:.1f} min', flush=True)


def selftest():
    assert abs(sign_test_pos(np.ones(36))[0]) < 1e-6
    assert abs(sign_test_pos(np.zeros(36))[0] - 1.0) < 1e-9
    H = np.array([[3.0, 0.0], [0.0, 4.0]])
    ref = np.array([1.0, 0.0])
    out = cosmat(H, ref)
    assert abs(out[0] - 1.0) < 1e-9 and abs(out[1]) < 1e-9
    m20 = json.loads(MAT20.read_text(encoding='utf-8'))
    e2c = {p['e']: p['c'] for p in m20['pairs']}
    for e in e2c:
        mates = [x for x in e2c if e2c[x] == e2c[e] and x != e]
        assert len(mates) == 2
    for mkey, spec in MODELS.items():
        assert spec['inject_l'] < spec['n_layers']
        assert Path(f"tests/glm5/{spec['engine']}.py").exists()
    assert spec['inject_l'] / spec['n_layers'] > 0.8
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    mkey = sys.argv[2] if len(sys.argv) > 2 else 'qwen'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'), mkey=mkey)
    else:
        raise SystemExit(f'unknown mode {mode}')
