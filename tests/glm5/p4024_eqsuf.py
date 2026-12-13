# -*- coding: utf-8 -*-
"""P4024: equal-length suffix content contrast -- PURE_POSITIONAL vs
CONTENT_SENSITIVE.

All suffixes are exactly 4 tokens (GLM tokenizer, selftest-asserted),
so position and length are identical across arms; only content varies.
COMM arm replicates P4022 Q1 as an anchor tripwire.

Prereg: research/glm5/docs/P4024_EQSUF_PREREG_v1.md
Entities: P4020's 36 new entities (GLM-opened, exploratory).
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3962_d2_qwen14_cross import build_batch       # noqa: E402

OUT = Path('tests/glm5/result/p4024_eqsuf')
MAT20 = Path('tests/glm5/result/p4020_cone_src/materials.json')
REP22 = Path('tests/glm5/result/p4022_posladder/report_main.json')
N_LAYERS = 40
MAIN_LAYER = 34
BATCH = 32
ARMS = {
    'Q0': '',
    'FILL': '，啊啊啊啊。',
    'NEUT': '，确实是这样。',
    'ASRT': '，大家都这么说。',
    'COMM': '，这是常识。',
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
        for ak, suf in ARMS.items():
            sentences[f'{ak}ISA|{e}'] = mk_sentence(e, e2g[e], suf)
            sentences[f'{ak}BASE|{e}'] = mk_sentence(e, e2c[e], suf)
            meta.append({'e': e, 'c': e2c[e], 'g': e2g[e], 'arm': ak})
    assert len(sentences) == 360
    return {'seed': 4024, 'arms': ARMS, 'pairs': meta,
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


def run_pipeline(mat, states, smoke=False):
    L = MAIN_LAYER
    S = {k: states[L, i] for k, i in mat['index'].items()}
    pairs = mat['pairs']
    es = sorted({p['e'] for p in pairs})
    e2c = {p['e']: p['c'] for p in pairs}
    if smoke:
        es = es[:6]
    arms = [a for a in ARMS if a != 'Q0']
    D = {f'{a}|{e}': S[f'{a}ISA|{e}'] - S[f'{a}BASE|{e}']
         for a in ARMS for e in es}
    res = {}
    # rotation vs Q0 per arm
    rot = {}
    for a in arms:
        vals = [angle_deg(D[f'Q0|{e}'], D[f'{a}|{e}']) for e in es]
        rot[a] = float(np.median(vals))
    res['rotation_med_by_arm'] = rot
    res['rotation_values'] = {a: [angle_deg(D[f'Q0|{e}'], D[f'{a}|{e}'])
                                  for e in es] for a in arms}
    # cone per arm
    cone = {}
    for a in ARMS:
        cc = []
        for c in sorted(set(e2c.values())):
            ce = [e for e in es if e2c[e] == c]
            for i in range(len(ce)):
                for j in range(i + 1, len(ce)):
                    cc.append(angle_deg(D[f'{a}|{ce[i]}'],
                                        D[f'{a}|{ce[j]}']))
        cone[a] = float(np.median(cc)) if cc else float('nan')
    res['cone_med_by_arm'] = cone
    # gates
    res['g_P1'] = {'diff_FILL_NEUT': abs(rot['FILL'] - rot['NEUT']),
                   'pass': abs(rot['FILL'] - rot['NEUT']) < 15.0}
    res['g_P2'] = {'diff_ASRT_FILL': rot['ASRT'] - rot['FILL'],
                   'pass': rot['ASRT'] - rot['FILL'] >= 15.0}
    if not smoke:
        rep = json.loads(REP22.read_text(encoding='utf-8'))
        q1 = rep['displacement']['Q1']['median']
        res['anchor'] = {'p4022_Q1_med': q1, 'comm_med': rot['COMM'],
                         'absdiff': abs(rot['COMM'] - q1),
                         'pass': abs(rot['COMM'] - q1) <= 15.0}
    if res['g_P1']['pass'] and not res['g_P2']['pass']:
        verdict = 'PURE_POSITIONAL'
    elif res['g_P2']['pass']:
        verdict = 'CONTENT_SENSITIVE'
    else:
        verdict = 'CONTENT_GRADED'
    res['verdict'] = verdict
    # class operators per arm: within-frame transfer + cross-arm angles
    dhs = {}
    trans = {}
    for a in ARMS:
        dh = {}
        for c in sorted(set(e2c.values())):
            rows = [D[f'{a}|{e}'] for e in es if e2c[e] == c]
            dh[c] = np.mean(rows, axis=0)
        dhs[a] = dh
        tl = [D[f'{a}|{e}'] for e in es]
        pl = [dh[e2c[e]] for e in es]
        trans[a] = mu_cos(np.array(pl), np.array(tl))
    res['class_op_transfer_by_arm'] = trans
    cops = []
    for a in arms:
        for c in sorted(set(e2c.values())):
            cops.append(angle_deg(dhs['Q0'][c], dhs[a][c]))
    res['class_op_angle_Q0_vs_arm_med'] = float(np.median(cops))
    return res


def selftest():
    assert abs(angle_deg(np.array([1., 0]), np.array([0., 1.])) - 90.) \
        < 0.1
    assert abs(mu_cos(np.eye(2), np.eye(2)) - 1.0) < 1e-9
    mat = build_materials()
    assert len(mat['sentences']) == 360
    assert mat['sentences']['Q0ISA|琵琶'] == '琵琶是一种乐器。'
    assert mat['sentences']['FILLISA|琵琶'] == '琵琶是一种乐器，啊啊啊啊。'
    assert mat['sentences']['COMMISA|琵琶'] == '琵琶是一种乐器，这是常识。'
    # tripwire: all suffixes exactly 4 tokens under GLM tokenizer
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('models/hf/glm4-9b-chat-hf',
                                        local_files_only=True)
    counts = {a: len(tok.encode(s, add_special_tokens=False))
              for a, s in ARMS.items() if s}
    assert all(v == 4 for v in counts.values()), counts
    # equal total sentence length across arms (same entity)
    lens = {a: len(tok.encode(mat['sentences'][f'{a}ISA|琵琶'],
                              add_special_tokens=False))
            for a in ARMS}
    # equality required only among suffix arms (Q0 shorter by design);
    # tokenized sentence may be 1 shorter than parts if 。 merges
    assert len({v for a, v in lens.items() if a != 'Q0'}) == 1, lens
    assert lens['Q0'] < min(v for a, v in lens.items() if a != 'Q0'), lens
    # anchor source exists
    assert REP22.exists(), 'P4022 report missing'
    print('selftest ok; suffix tokens', counts, 'sentence lens', lens,
          flush=True)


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
    res = run_pipeline(mat, states, smoke=smoke)
    res['meta'] = {'mode': 'smoke' if smoke else 'main',
                   'n_sentences': len(keys), 'model': 'GLM4-9B',
                   'main_layer': MAIN_LAYER,
                   'prereg': 'P4024_EQSUF_PREREG_v1.md',
                   't_start': time.strftime('%Y-%m-%d %H:%M:%S',
                                            time.localtime(t0))}
    tag = 'smoke' if smoke else 'main'
    (OUT / f'report_{tag}.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float),
        encoding='utf-8')
    if not smoke:
        np.save(OUT / 'states_all_layers.npy', states)
    show = ['rotation_med_by_arm', 'cone_med_by_arm', 'g_P1', 'g_P2',
            'anchor', 'verdict', 'class_op_transfer_by_arm',
            'class_op_angle_Q0_vs_arm_med']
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
