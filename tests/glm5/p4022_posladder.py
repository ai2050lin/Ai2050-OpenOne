# -*- coding: utf-8 -*-
"""P4022 (v2): position ladder via SUFFIX steps -- isolate syntactic
position sensitivity from wording sensitivity.

Same sentence frame and vocabulary; a semantically neutral tail clause
grows monotonically, moving the g/c words away from the readout
position (sentence-final period).

v1 (prefix ladder) failed in smoke: prefix keeps g/c adjacent to the
period, dist=0. v2 uses suffixes; smoke asserts dist actually moves.

Prereg: research/glm5/docs/P4022_POSLADDER_PREREG_v2.md
Entities: P4020's 36 new entities (GLM-opened, mechanism dissection).
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3962_d2_qwen14_cross import build_batch       # noqa: E402

OUT = Path('tests/glm5/result/p4022_posladder')
MAT20 = Path('tests/glm5/result/p4020_cone_src/materials.json')
N_LAYERS = 40
MAIN_LAYER = 34
BATCH = 32
SUFFIXES = {
    'Q0': '',
    'Q1': '，这是常识。',
    'Q2': '，这几乎是常识。',
    'Q3': '，这一点几乎是公认的常识。',
}


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def mu_cos(pred, true):
    pn = pred / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True),
                           1e-12)
    tn = true / np.maximum(np.linalg.norm(true, axis=1, keepdims=True),
                           1e-12)
    return float((pn * tn).sum(1).mean())


def angle_deg(a, b):
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)
                              + 1e-12))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def mk_sentence(e, w, suf):
    s = f'{e}是一种{w}'
    return s + (suf if suf else '。')


def build_materials():
    m20 = json.loads(MAT20.read_text(encoding='utf-8'))
    sentences = {}
    meta = []
    e2c = {p['e']: p['c'] for p in m20['pairs']}
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2c)
    for e in es:
        for qk, suf in SUFFIXES.items():
            sentences[f'{qk}ISA|{e}'] = mk_sentence(e, e2g[e], suf)
            sentences[f'{qk}BASE|{e}'] = mk_sentence(e, e2c[e], suf)
            meta.append({'e': e, 'c': e2c[e], 'g': e2g[e], 'suffix': qk})
    assert len(sentences) == 288
    return {'seed': 4022, 'suffixes': SUFFIXES, 'pairs': meta,
            'sentences': sentences, 'source_materials': str(MAT20)}


def capture_states(model, seqs_ids):
    t = model.t
    pad = model.tok.pad_token_id
    N = len(seqs_ids)
    st_all = []
    with t.no_grad():
        for st in range(0, N, BATCH):
            chunk = seqs_ids[st:st + BATCH]
            nn = len(chunk)
            ids, vb, pos, mask, width = build_batch(chunk, pad, 'cuda')
            assert bool(vb[:, width - 1].all()) and bool(
                vb[:, width - 2].all()), 'tail cols not all content'
            r1 = width - 2
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            cap = []
            for b in range(N_LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    out = pp + layer.mlp.down_proj(hh)
                    xb = out
                cap.append(out[range(nn), r1].float().cpu().numpy())
            st_all.append(np.stack(cap))
            print(f'packet {st // BATCH + 1}/{(N + BATCH - 1) // BATCH}',
                  flush=True)
    return np.concatenate(st_all, axis=1)


def run_pipeline(mat, states, tok, smoke=False):
    L = MAIN_LAYER
    S = {k: states[L, i] for k, i in mat['index'].items()}
    pairs = mat['pairs']
    es = sorted({p['e'] for p in pairs})
    e2c = {p['e']: p['c'] for p in pairs}
    if smoke:
        es = es[:6]
    qks = sorted(SUFFIXES)
    D = {f'{qk}|{e}': S[f'{qk}ISA|{e}'] - S[f'{qk}BASE|{e}']
         for qk in qks for e in es}
    # token distance: c-word tail token to the sentence-final period
    dist = {}
    for qk in qks:
        ds = []
        for e in es:
            st_ = mat['sentences'][f'{qk}BASE|{e}']
            ids = tok.encode(st_, add_special_tokens=False)
            c_ids = tok.encode(e2c[e], add_special_tokens=False)
            n = len(c_ids)
            dist_e = None
            for i in range(len(ids) - 1 - n, -1, -1):
                if ids[i:i + n] == c_ids:
                    dist_e = (len(ids) - 1) - (i + n)
                    break
            assert dist_e is not None, (qk, e)
            ds.append(dist_e)
        dist[qk] = float(np.median(ds))
    res = {'dist_by_suffix': dist}
    # prereg tripwire: position must actually move
    assert dist['Q3'] > dist['Q0'] >= 0, \
        f'position did not move: {dist}'

    cone = []
    for c in sorted(set(e2c.values())):
        ce = [e for e in es if e2c[e] == c]
        for i in range(len(ce)):
            for j in range(i + 1, len(ce)):
                cone.append(angle_deg(D[f'Q0|{ce[i]}'], D[f'Q0|{ce[j]}']))
    cone_med = float(np.median(cone)) if cone else float('nan')
    res['cone_med_deg'] = cone_med

    disp = {}
    for qk in qks[1:]:
        vals = [angle_deg(D[f'Q0|{e}'], D[f'{qk}|{e}']) for e in es]
        disp[qk] = {'median': float(np.median(vals)),
                    'dist': dist[qk], 'values': vals}
    res['displacement'] = disp
    far = disp['Q3']['median']
    res['g_P1'] = {
        'displace_Q3_med': far, 'cone_med': cone_med,
        'verdict': 'POSITION_SENSITIVE' if far > cone_med
        else 'POSITION_STABLE'}
    meds = [disp[qk]['median'] for qk in qks[1:]]
    ds = [disp[qk]['dist'] for qk in qks[1:]]
    res['g_P2'] = {'spearman_disp_vs_dist': spearman(meds, ds)}
    # transfer: class operators within each frame predict same-frame deltas
    trans = {}
    dhs = {}
    for qk in qks:
        dh = {}
        for c in sorted(set(e2c.values())):
            rows = [D[f'{qk}|{e}'] for e in es if e2c[e] == c]
            dh[c] = np.mean(rows, axis=0)
        dhs[qk] = dh
        tl = [D[f'{qk}|{e}'] for e in es]
        pl = [dh[e2c[e]] for e in es]
        trans[qk] = mu_cos(np.array(pl), np.array(tl))
    res['class_op_transfer_by_frame'] = trans
    # cross-frame class-operator angles (descriptive)
    cops = []
    for qk in qks[1:]:
        for c in sorted(set(e2c.values())):
            cops.append(angle_deg(dhs['Q0'][c], dhs[qk][c]))
    res['class_op_angle_Q0_vs_k_med'] = float(np.median(cops))
    return res


def selftest():
    assert abs(angle_deg(np.array([1., 0]), np.array([0., 1.])) - 90.) \
        < 0.1
    assert abs(mu_cos(np.eye(2), np.eye(2)) - 1.0) < 1e-9
    assert abs(spearman([1, 2, 3], [10, 20, 30]) - 1.0) < 1e-9
    mat = build_materials()
    assert len(mat['sentences']) == 288
    assert mat['sentences']['Q0ISA|琵琶'] == '琵琶是一种乐器。'
    assert mat['sentences']['Q1ISA|琵琶'] == '琵琶是一种乐器，这是常识。'
    m20 = json.loads(MAT20.read_text(encoding='utf-8'))
    e20 = {p['e'] for p in m20['pairs']}
    assert {p['e'] for p in mat['pairs']} == e20
    # tripwire: distances differ across frames (tokenizer level)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('models/hf/glm4-9b-chat-hf',
                                        local_files_only=True)
    dists = {}
    for qk in SUFFIXES:
        st_ = mat['sentences'][f'{qk}BASE|琵琶']
        ids = tok.encode(st_, add_special_tokens=False)
        c_ids = tok.encode('琵琶', add_special_tokens=False)
        i = len(ids) - 1 - len(c_ids)
        while i >= 0 and ids[i:i + len(c_ids)] != c_ids:
            i -= 1
        assert i >= 0
        dists[qk] = (len(ids) - 1) - (i + len(c_ids))
    assert dists['Q3'] > dists['Q0'] >= 0, dists
    print('selftest ok; tokenizer distances', dists, flush=True)


def main(smoke=False):
    t0 = time.time()
    from kv_bf_glm9 import Engine
    mat = build_materials()
    S = mat['sentences']
    keys = sorted(S.keys())
    if smoke:
        keep_e = sorted({p['e'] for p in mat['pairs']})[:6]
        keys = sorted(k for k in keys if k.split('|')[1] in keep_e)
    OUT.mkdir(parents=True, exist_ok=True)
    if not smoke:
        blob = json.dumps(mat, ensure_ascii=False, sort_keys=True)
        h = hashlib.sha256(blob.encode('utf-8')).hexdigest()
        (OUT / 'materials.json').write_text(blob, encoding='utf-8')
        print('materials sha256', h[:16], flush=True)
    model = Engine()
    seqs = [model.tok.encode(S[k], add_special_tokens=False)
            for k in keys]
    print(f'forward {len(seqs)} sentences (smoke={smoke})', flush=True)
    states = capture_states(model, seqs)
    assert states.shape == (N_LAYERS, len(keys), model.width)
    mat['index'] = {k: i for i, k in enumerate(keys)}
    res = run_pipeline(mat, states, model.tok, smoke=smoke)
    res['meta'] = {'mode': 'smoke' if smoke else 'main',
                   'n_sentences': len(keys), 'model': 'GLM4-9B',
                   'main_layer': MAIN_LAYER,
                   'prereg': 'P4022_POSLADDER_PREREG_v2.md',
                   't_start': time.strftime('%Y-%m-%d %H:%M:%S',
                                            time.localtime(t0))}
    tag = 'smoke' if smoke else 'main'
    (OUT / f'report_{tag}.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float),
        encoding='utf-8')
    if not smoke:
        np.save(OUT / 'states_all_layers.npy', states)
    show = ['dist_by_suffix', 'cone_med_deg', 'displacement', 'g_P1',
            'g_P2', 'class_op_transfer_by_frame',
            'class_op_angle_Q0_vs_k_med']
    print(json.dumps({k: res.get(k) for k in show}, ensure_ascii=False,
                     indent=1, default=float))
    print(f'wall {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
