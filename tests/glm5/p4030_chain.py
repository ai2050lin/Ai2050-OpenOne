# -*- coding: utf-8 -*-
"""P4030: transitive-chain operators -- INV1 (entity-level class-hop
alignment with class-level jump) and INV2 (order asymmetry).

New 39 sentences (class-level jump chain); entity-level ops reused
from P4024 frozen Q0 states.

Prereg: research/glm5/docs/P4030_CHAIN_PREREG_v1.md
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

SRC24 = Path('tests/glm5/result/p4024_eqsuf')
MAT20 = Path('tests/glm5/result/p4020_cone_src/materials.json')
OUT = Path('tests/glm5/result/p4030_chain')
N_LAYERS = 40
L = 34
BATCH = 32


def angle_deg(a, b):
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)
                              + 1e-12))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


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
            print(f'packet {st // BATCH + 1}', flush=True)
    return np.concatenate(st_all, axis=1)


def build_sentences():
    m20 = json.loads(MAT20.read_text(encoding='utf-8'))
    c2g = {}
    for p in m20['pairs']:
        c2g[p['c']] = p['g']
    classes = sorted(c2g)
    bigs = sorted(set(c2g.values()))
    S = {}
    for c in classes:
        S[f'CISA|{c}|{c2g[c]}'] = f'{c}是一种{c2g[c]}。'
        S[f'CBASE|{c}|{c}'] = f'{c}是一种{c}。'
    for g in bigs:
        for c in classes:
            if c2g[c] == g:
                S[f'RISA|{g}|{c}'] = f'{g}是一种{c}。'
        S[f'RBASE|{g}|{g}'] = f'{g}是一种{g}。'
    return S, c2g, classes, bigs


def main(smoke=False):
    t0 = time.time()
    from kv_bf_glm9 import Engine
    S, c2g, classes, bigs = build_sentences()
    keys = sorted(S.keys())
    if smoke:
        keep = {'CISA|上衣|服装', 'CBASE|上衣|上衣',
                'RISA|服装|上衣', 'RBASE|服装|服装'}
        keys = sorted(k for k in keys if k in keep)
    OUT.mkdir(parents=True, exist_ok=True)
    if not smoke:
        blob = json.dumps({'sentences': S, 'c2g': c2g,
                           'source': str(MAT20)},
                          ensure_ascii=False, sort_keys=True)
        h = hashlib.sha256(blob.encode('utf-8')).hexdigest()
        (OUT / 'materials.json').write_text(blob, encoding='utf-8')
        print('materials sha256', h[:16], flush=True)
    model = Engine()
    seqs = [model.tok.encode(S[k], add_special_tokens=False)
            for k in keys]
    print(f'forward {len(seqs)} new sentences (smoke={smoke})',
          flush=True)
    states = capture_states(model, seqs)
    assert states.shape == (N_LAYERS, len(keys), model.width)
    Sm = {k: states[L, i] for i, k in enumerate(keys)}
    res = {}
    if smoke:
        # smoke: one chain, self-check cos computed end to end
        d = Sm['CISA|上衣|服装'] - Sm['CBASE|上衣|上衣']
        dr = Sm['RISA|服装|上衣'] - Sm['RBASE|服装|服装']
        res['smoke_cos_fwd_rev'] = float(np.dot(d, -dr)
                                         / (np.linalg.norm(d)
                                            * np.linalg.norm(dr)
                                            + 1e-12))
        res['meta'] = {'mode': 'smoke'}
        (OUT / 'report_smoke.json').write_text(
            json.dumps(res, ensure_ascii=False, indent=1),
            encoding='utf-8')
        print('smoke ok', res, flush=True)
        return
    # ---- entity-level ops from P4024 frozen Q0 states ----------------
    mat24 = json.loads((SRC24 / 'materials.json').read_text(
        encoding='utf-8'))
    st24 = np.load(SRC24 / 'states_all_layers.npy')
    keys24 = sorted(mat24['sentences'].keys())
    S24 = {k: st24[L, i] for i, k in enumerate(keys24)}
    e2c = {p['e']: p['c'] for p in mat24['pairs']}
    es = sorted(e2c)
    ent_op = {}
    for c in classes:
        ce = [e for e in es if e2c[e] == c]
        assert len(ce) == 3
        d = np.mean([S24[f'Q0ISA|{e}'] - S24[f'Q0BASE|{e}']
                     for e in ce], axis=0)
        ent_op[c] = d / max(np.linalg.norm(d), 1e-12)
    # ---- INV1: cos(ent_op(c), op_c(c1->c2)) --------------------------
    cos_inv1 = {}
    for c in classes:
        op_c = Sm[f'CISA|{c}|{c2g[c]}'] - Sm[f'CBASE|{c}|{c}']
        cos_inv1[c] = float(np.dot(ent_op[c], op_c)
                            / (np.linalg.norm(ent_op[c])
                               * np.linalg.norm(op_c) + 1e-12))
    med1 = float(np.median(list(cos_inv1.values())))
    res['cos_inv1_per_class'] = cos_inv1
    res['g_I1'] = {'median': med1, 'pass': bool(med1 >= 0.6)}
    # ---- INV2: cos(op_c(c1->c2), -op_rev(c2->c1)) --------------------
    cos_inv2 = {}
    for g in bigs:
        cc = [c for c in classes if c2g[c] == g]
        # mean over subclass hops within this big class
        vals = []
        for c in cc:
            op_c = Sm[f'CISA|{c}|{c2g[c]}'] - Sm[f'CBASE|{c}|{c}']
            op_rev = Sm[f'RISA|{g}|{c}'] - Sm[f'RBASE|{g}|{g}']
            vals.append(float(np.dot(op_c, -op_rev)
                              / (np.linalg.norm(op_c)
                                 * np.linalg.norm(op_rev) + 1e-12)))
        cos_inv2[g] = float(np.median(vals))
    med2 = float(np.median(list(cos_inv2.values())))
    res['cos_inv2_per_big'] = cos_inv2
    res['g_I2'] = {'median': med2,
                   'pass': bool(med2 <= 0.5)}
    verdict = ('CHAIN_CLOSED_ORDERED'
               if res['g_I1']['pass'] and res['g_I2']['pass']
               else 'CHAIN_CLOSED_SYMMETRIC'
               if res['g_I1']['pass'] else 'CHAIN_BROKEN')
    res['verdict'] = verdict
    res['meta'] = {'mode': 'main', 'n_new_sentences': len(keys),
                   'model': 'GLM4-9B', 'layer': L,
                   'prereg': 'P4030_CHAIN_PREREG_v1.md',
                   't_start': time.strftime('%Y-%m-%d %H:%M:%S',
                                            time.localtime(t0))}
    (OUT / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1, default=float),
        encoding='utf-8')
    np.save(OUT / 'states_new39.npy', states)
    show = ['g_I1', 'g_I2', 'verdict', 'cos_inv1_per_class',
            'cos_inv2_per_big']
    print(json.dumps({k2: res.get(k2) for k2 in show},
                     ensure_ascii=False, indent=1, default=float))
    print(f'wall {(time.time() - t0) / 60:.1f} min', flush=True)


def selftest():
    S, c2g, classes, bigs = build_sentences()
    assert len(S) == 39, len(S)
    assert S['CISA|弦乐器|乐器'] == '弦乐器是一种乐器。'
    assert S['CBASE|弦乐器|弦乐器'] == '弦乐器是一种弦乐器。'
    assert S['RISA|乐器|弦乐器'] == '乐器是一种弦乐器。'
    assert S['RBASE|乐器|乐器'] == '乐器是一种乐器。'
    assert len(classes) == 12 and len(bigs) == 3
    # tokenizer tail sanity for a few sentences
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('models/hf/glm4-9b-chat-hf',
                                        local_files_only=True)
    for k in ('CISA|弦乐器|乐器', 'CBASE|弦乐器|弦乐器',
              'RISA|乐器|弦乐器', 'RBASE|乐器|乐器'):
        ids = tok.encode(S[k], add_special_tokens=False)
        assert tok.decode([ids[-1]]) == '。' and ids[-2] != ids[-1]
    assert (SRC24 / 'states_all_layers.npy').exists()
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
