# -*- coding: utf-8 -*-
"""P4183 R2A_POLARITY_TUBE: per-word delta-logit decomposition after
family-axis donor injection on glm4-9b.

Question (P4170 R2a): when the polarity axis donor is injected, does the
polarity word family move coherently while the rest of the vocabulary
stays put (narrow tube), or does the effect scatter?  TENSE axis on its
own frames serves as the cross-family contrast; matched-norm random
vectors as controls.

Donors: P4176 vectors_v1.npz mu_POL / mu_TENSE (per-layer, M142 states).
Materials: M142 build_family_materials lock frames (frozen pool).
Injection: single layer L_in at last content col, dose alpha*sigma
(P4122 convention), sigma = pooled sd of baseline last-col states
projected on the unit axis at L_in.

PREREG: result/p4183_r2a_polarity_tube/PREREG_v1.md (frozen before main).
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', '..'))
RES = os.path.join(ROOT, 'tests', 'glm5', 'result')
OUT = os.path.join(RES, 'p4183_r2a_polarity_tube')

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
import p4122_clozesteer as P122  # noqa: E402
import p4129_dirfamily2 as M29  # noqa: E402
import p4132_syn_ladder as M132  # noqa: E402
import p4142_lockbox2_exam as M142  # noqa: E402

LAYERS = M132.LAYERS
FIX_W = M132.FIX_W
L_INS = (20, 25, 30, 34)
ALPHAS = (-2.0, -1.0, 1.0, 2.0)
N_RAND = 5
SEED = 4183

SMOKE = '--smoke' in sys.argv
LOGF = os.path.join(OUT, 'smoke_log.txt' if SMOKE else 'run_log.txt')


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def sha256(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    return float((rx @ ry) / (np.linalg.norm(rx) * np.linalg.norm(ry) + 1e-12))


def fwd_inject_logits(model, sents, vec=None, linj=None):
    """Forward with optional single-layer injection of vec (4096,) at the
    last content col.  Returns logits at lp (n, vocab)."""
    t = model.t
    pad = model.tok.pad_token_id
    lgs = []
    with t.no_grad():
        for s in range(0, len(sents), 16):
            chunk = sents[s:s + 16]
            ids_list = [model.tok.encode(x, add_special_tokens=False)
                        for x in chunk]
            ids, vb, pos, mask, width = M132._build_batch_w(
                ids_list, pad, 'cuda', FIX_W)
            lp = width - 1
            assert bool(vb[:, lp].all())
            nn = ids.shape[0]
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(LAYERS):
                if vec is not None and b == linj:
                    xb[range(nn), lp] += (
                        t.from_numpy(np.ascontiguousarray(
                            vec.astype(np.float32))).to(xb.device)).to(
                            xb.dtype)[None, :]
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    xb = pp + layer.mlp.down_proj(hh)
            fin = xb[:, lp].float()
            hn = model.decoder.norm(fin.to(model.decoder.norm.weight.dtype))
            lgs.append(model.model.lm_head(hn).float().cpu().numpy())
    return np.concatenate(lgs)


def selftest():
    res = {}
    rng = np.random.RandomState(5)
    # s1: spearman sanity
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) > 0.99
    assert abs(spearman([1, 2, 3, 4], [40, 30, 20, 10]) + 1) < 1e-6
    res['s1_spearman'] = 'ok'
    # s2: tube ratio sanity
    d = rng.standard_normal(1000) * 0.01
    tgt = np.abs(rng.standard_normal(10)) + 2.0
    r = float(np.mean(tgt) / np.median(np.abs(d)))
    assert r > 100, r
    res['s2_tube_ratio'] = 'ok'
    json.dump(res, open(os.path.join(OUT, 'selftest.json'), 'w',
                        encoding='utf-8'))
    log('selftest PASS: ' + json.dumps(res))
    return res


def analyze_family(fam_name, texts, target_tokens, vecs_by_layer, model,
                   ref_gap_med=None):
    """Run injection arms and decompose per-word dlogit."""
    import torch as t
    lg_base = fwd_inject_logits(model, texts)
    n_t = len(texts)
    tgt_idx = np.array(target_tokens)
    rest_mask = np.ones(lg_base.shape[1], dtype=bool)
    rest_mask[tgt_idx] = False
    results = {'target_tokens': target_tokens, 'base_lg_med_gap': None,
               'arms': {}, 'sigma': {}}
    # sigma per L_in: pooled sd of baseline states at lp projected on axis

    def capture_states_at(sents_chunk, layer):
        pad = model.tok.pad_token_id
        sts = []
        with t.no_grad():
            for s in range(0, len(sents_chunk), 16):
                chunk = sents_chunk[s:s + 16]
                ids_list = [model.tok.encode(x, add_special_tokens=False)
                            for x in chunk]
                ids, vb, pos, mask, width = M132._build_batch_w(
                    ids_list, pad, 'cuda', FIX_W)
                lp = width - 1
                nn = ids.shape[0]
                xb = model.decoder.embed_tokens(ids).cuda()
                ang = model.rope(xb, pos)
                for b in range(LAYERS):
                    with model.block(b) as layer_:
                        q, k, v = model.qkv(layer_, xb, ang)
                        z = model.attention(layer_, q, k, v, mask)
                        z = z.reshape(nn, width, -1)
                        pp = xb + layer_.self_attn.o_proj(z)
                        h = layer_.post_attention_layernorm(pp)
                        hh = model.mlp_hidden(layer_, h)
                        xb = pp + layer_.mlp.down_proj(hh)
                    if b == layer:
                        sts.append(xb[range(nn), lp].float().cpu().numpy())
        return np.concatenate(sts)

    results = {'target_tokens': target_tokens, 'base_lg': lg_base,
               'arms': {}, 'sigma': {}}
    for L_in, vecs in vecs_by_layer.items():
        st = capture_states_at(texts, L_in)          # (n, 4096)
        axis = vecs['axis']                          # (4096,)
        u = axis / (np.linalg.norm(axis) + 1e-12)
        proj = st @ u
        sigma = float(np.std(proj))
        results['sigma'][str(L_in)] = sigma
        for a in ALPHAS:
            lg = fwd_inject_logits(model, texts, vec=a * sigma * u, linj=L_in)
            dl = lg - lg_base
            tgt_dl = dl[:, tgt_idx]
            rest_dl = np.abs(dl[:, rest_mask])
            gapd = float(np.mean(tgt_dl[:, :len(target_tokens) // 2])
                         - np.mean(tgt_dl[:, len(target_tokens) // 2:]))
            results['arms'][f'L{L_in}_a{a}'] = {
                'gap_dlogit_med': float(np.median(gapd)),
                'tube_ratio': float(np.mean(np.abs(tgt_dl))
                                    / (np.median(rest_dl) + 1e-9)),
                'tgt_med_dl': [float(x) for x in np.median(tgt_dl, axis=0)],
            }
        for k in range(N_RAND):
            rng = np.random.RandomState(SEED + 100 * L_in + k)
            rv = rng.standard_normal(4096)
            rv = rv / np.linalg.norm(rv)
            lg = fwd_inject_logits(model, texts, vec=2.0 * sigma * rv,
                                   linj=L_in)
            dl = lg - lg_base
            tgt_dl = dl[:, tgt_idx]
            rest_dl = np.abs(dl[:, rest_mask])
            gapd = float(np.mean(tgt_dl[:, :len(target_tokens) // 2])
                         - np.mean(tgt_dl[:, len(target_tokens) // 2:]))
            results['arms'][f'L{L_in}_rand{k}'] = {
                'gap_dlogit_med': float(np.median(gapd)),
                'tube_ratio': float(np.mean(np.abs(tgt_dl))
                                    / (np.median(rest_dl) + 1e-9)),
            }
        log(f'{fam_name} L{L_in}: sigma={sigma:.2f} '
            f'tube@+1={results["arms"][f"L{L_in}_a1.0"]["tube_ratio"]:.2f} '
            f'gap@+2={results["arms"][f"L{L_in}_a2.0"]["gap_dlogit_med"]:+.3f}')
    return results


def run_main():
    t0 = time.time()
    from kv_bf_glm9 import Engine
    model = Engine()
    tok = model.tok
    mat = json.loads(open(M142.MAT, encoding='utf-8').read())
    fams = M142.build_family_materials(mat['pool'], tok)
    # single-token assertions
    pos_ids = []
    for w in P122.POS_WORDS + P122.NEG_WORDS:
        ids = tok.encode(w, add_special_tokens=False)
        assert len(ids) == 1, (w, ids)
        pos_ids.append(ids[0])
    tense_ids = []
    for w in M29.PAST_W + M29.FUT_W:
        ids = tok.encode(w, add_special_tokens=False)
        assert len(ids) == 1, (w, ids)
        tense_ids.append(ids[0])
    vec_npz = np.load(os.path.join(RES, 'p4176_r2b_readout',
                                   'vectors_v1.npz'))

    fam_specs = {
        'POL': {'texts': fams['POL']['lock'], 'targets': pos_ids},
        'TENSE': {'texts': fams['TENSE']['lock'], 'targets': tense_ids},
    }
    if SMOKE:
        for k in fam_specs:
            fam_specs[k]['texts'] = fam_specs[k]['texts'][:8]

    report = {'phase': 4183, 'model': 'glm', 'seed': SEED, 'smoke': SMOKE}
    all_res = {}
    for fname, spec in fam_specs.items():
        donor = f'mu_{fname}'
        vecs_by_layer = {}
        for L_in in (L_INS if not SMOKE else (25,)):
            vecs_by_layer[L_in] = {'axis': vec_npz[donor][L_in].astype(
                np.float64)}
        all_res[fname] = analyze_family(fname, spec['texts'],
                                        spec['targets'], vecs_by_layer,
                                        model)
        log(f'{fname} done')

    # ---- gates -----------------------------------------------------------
    def best_arm(res):
        best = None
        for k, v in res['arms'].items():
            if '_rand' in k or float(k.split('_a')[1]) < 0:
                continue
            if best is None or v['tube_ratio'] > best[1]['tube_ratio']:
                best = (k, v)
        return best

    def mono(res, L_in):
        alphas = sorted(a for a in ALPHAS if a > 0)
        g = [res['arms'][f'L{L_in}_a{a}']['gap_dlogit_med'] for a in alphas]
        return spearman(alphas, g)

    for fname, res in all_res.items():
        bk, bv = best_arm(res)
        L_in = int(bk.split('_')[0][1:])
        half = len(res['target_tokens']) // 2
        pos_dl = bv['tgt_med_dl'][:half]
        neg_dl = bv['tgt_med_dl'][half:]
        # axis sign is arbitrary: accept either pos-up/neg-down or reverse
        coh_a = (sum(1 for x in pos_dl if x > 0)
                 + sum(1 for x in neg_dl if x < 0)) / (2 * half)
        coh_b = (sum(1 for x in pos_dl if x < 0)
                 + sum(1 for x in neg_dl if x > 0)) / (2 * half)
        coherence = max(coh_a, coh_b)
        rr = max(v['tube_ratio'] for k, v in res['arms'].items()
                 if '_rand' in k)
        res['gates'] = {
            'best_arm': bk, 'tube_ratio': bv['tube_ratio'],
            'coherence': coherence, 'mono': abs(mono(res, L_in)),
            'rand_max_tube': rr,
            'tube': bool(bv['tube_ratio'] >= 2.0 and coherence >= 0.8
                         and abs(mono(res, L_in)) >= 0.9 and
                         bv['tube_ratio'] > 2 * rr),
        }
        log(f'{fname} gates: best={bk} tube={bv["tube_ratio"]:.2f} '
            f'coh={coherence:.2f} mono={mono(res, L_in):.2f} '
            f'rand_max={rr:.2f} tube_pass={res["gates"]["tube"]}')

    pol_tube = all_res['POL']['gates']['tube']
    ten_tube = all_res['TENSE']['gates']['tube']
    if pol_tube and ten_tube:
        spec = 'GENERAL'
    elif pol_tube:
        spec = 'POL_SPECIFIC'
    elif ten_tube:
        spec = 'TENSE_SPECIFIC'
    else:
        spec = 'NO_TUBE'
    verdict = (f'R2A_POL_{"TUBE" if pol_tube else "NONE"}_'
               f'TENSE_{"TUBE" if ten_tube else "NONE"}_SPEC_{spec}')

    if not SMOKE:
        # persist per-word dlogit of best arms (audit)
        _keep = {}
        for fname, res in all_res.items():
            for k, v in res['arms'].items():
                _keep[f'{fname}_{k}'] = v
        report['arms'] = _keep
        report['sigma'] = {f: all_res[f]['sigma'] for f in all_res}
        report['gates'] = {f: all_res[f]['gates'] for f in all_res}
        report['sha_script'] = sha256(os.path.abspath(__file__))[:16]
        report['sha_prereg'] = sha256(os.path.join(
            OUT, 'PREREG_v1.md'))[:16]
    report['verdict'] = verdict
    report['elapsed_s'] = round(time.time() - t0, 1)
    json.dump(report, open(os.path.join(
        OUT, 'report_smoke.json' if SMOKE else 'report_main.json'), 'w',
        encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'verdict={verdict} elapsed={report["elapsed_s"]}s')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    if SMOKE:
        run_main()
    else:
        selftest()
        run_main()
