# -*- coding: utf-8 -*-
"""P4033: frequency/lexical-richness hypothesis (within-class pairing
in 食品/饮料) + embedding-layer exact-zero measurement (P4032 leftover).

44 new forwards (40 protocol sentences + 4 hs[0] cornerstone).
Prereg: research/glm5/docs/P4033_FREQ_PREREG_v1.md
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3962_d2_qwen14_cross import build_batch       # noqa: E402

SRC31 = Path('tests/glm5/result/p4031_lex')
OUT = Path('tests/glm5/result/p4033_freq')
N_LAYERS = 40
L = 34
BATCH = 32
SUFFIX = '，这是常识。'

NEW = {
    '零食': {'g': '食品', 'group': 'hf',
             'entities': ['薯片', '辣条', '话梅']},
    '主食': {'g': '食品', 'group': 'hf',
             'entities': ['馒头', '面条', '饺子']},
    '腌制食品': {'g': '食品', 'group': 'bookish',
                'entities': ['榨菜', '酸菜', '泡菜']},
    '碳酸饮料': {'g': '饮料', 'group': 'hf',
                'entities': ['可乐', '雪碧', '汽水']},
    '植物饮料': {'g': '饮料', 'group': 'bookish',
                'entities': ['椰汁', '豆浆', '杏仁露']},
}
HF = ['零食', '主食', '碳酸饮料']
BOOKISH = ['腌制食品', '植物饮料']


def build_sentences():
    S = {}
    for c, d in NEW.items():
        g = d['g']
        for e in d['entities']:
            S[f'Q0ISA|{e}|{c}'] = f'{e}是一种{c}。'
            S[f'Q0BASE|{e}|{e}'] = f'{e}是一种{e}。'
        S[f'CISA|{c}|{g}'] = f'{c}是一种{g}。'
        S[f'CBASE|{c}|{c}'] = f'{c}是一种{c}。'
    return S


def capture_states(model, seqs_ids, embed_only=False):
    t = model.t
    pad = model.tok.pad_token_id
    st_all = []
    with t.no_grad():
        for st in range(0, len(seqs_ids), BATCH):
            chunk = seqs_ids[st:st + BATCH]
            nn = len(chunk)
            ids, vb, pos, mask, width = build_batch(chunk, pad, 'cuda')
            assert bool(vb[:, width - 1].all()) and bool(
                vb[:, width - 2].all()), 'tail cols not all content'
            r1 = width - 2
            xb = model.decoder.embed_tokens(ids).cuda()
            if embed_only:
                st_all.append(xb[range(nn), r1].float().cpu().numpy())
                continue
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
    if embed_only:
        return np.concatenate(st_all, axis=0)
    return np.concatenate(st_all, axis=1)


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)
                                 + 1e-12))


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-12)


def main(smoke=False):
    t0 = time.time()
    mat = json.loads((OUT / 'materials.json').read_text(
        encoding='utf-8'))
    S = mat['sentences']
    keys = sorted(S.keys())
    if smoke:
        keep_e = ('可乐', '雪碧', '汽水', '椰汁', '豆浆', '杏仁露')
        keys = sorted(k for k in keys
                      if k.split('|')[1] in keep_e
                      or (k.startswith('C') and k.split('|')[1] in
                          ('碳酸饮料', '植物饮料')))
    OUT.mkdir(parents=True, exist_ok=True)
    from kv_bf_glm9 import Engine
    model = Engine()
    seqs = [model.tok.encode(S[k], add_special_tokens=False)
            for k in keys]
    print(f'forward {len(seqs)} sentences (smoke={smoke})', flush=True)
    states = capture_states(model, seqs)
    assert states.shape == (N_LAYERS, len(keys), model.width)
    Sm = {k: states[L, i] for i, k in enumerate(keys)}

    # ---- cornerstone: embedding-layer exact zero ---------------------
    c_pairs = ['芒果', '琵琶']
    emb_sents = []
    for e in c_pairs:
        emb_sents += [f'{e}是一种水果{SUFFIX}', f'{e}是一种{e}{SUFFIX}',
                      f'{e}是一种水果。', f'{e}是一种{e}。']
    emb_ids = [model.tok.encode(s, add_special_tokens=False)
               for s in emb_sents]
    emb = capture_states(model, emb_ids, embed_only=True)
    ez = {}
    for i, e in enumerate(c_pairs):
        d_comm = emb[4 * i + 0] - emb[4 * i + 1]
        d_q0 = emb[4 * i + 2] - emb[4 * i + 3]
        ez[e] = {'comm_absmax': float(np.abs(d_comm).max()),
                 'q0_norm': float(np.linalg.norm(d_q0))}
    print('embed zero:', ez, flush=True)
    assert all(v['comm_absmax'] < 1e-6 for v in ez.values()), ez

    # ---- INV1 for new classes ----------------------------------------
    def ent_op(c):
        ce = NEW[c]['entities']
        if smoke:
            ce = [e for e in ce if f'Q0ISA|{e}|{c}' in Sm]
        d = np.mean([Sm[f'Q0ISA|{e}|{c}'] - Sm[f'Q0BASE|{e}|{e}']
                     for e in ce], axis=0)
        return d

    def op_c(c):
        return Sm[f'CISA|{c}|{NEW[c]["g"]}'] - Sm[f'CBASE|{c}|{c}']

    inv1 = {}
    norms = {}
    for c in NEW:
        if smoke and f'CISA|{c}|{NEW[c]["g"]}' not in Sm:
            continue
        eo, oc = ent_op(c), op_c(c)
        inv1[c] = cos(unit(eo), unit(oc))
        norms[c] = float(np.linalg.norm(oc)
                         / max(float(np.linalg.norm(eo)), 1e-12))
    res = {'inv1_new': inv1, 'norm_ratio': norms,
           'embed_zero': ez}

    if smoke:
        for c in ('碳酸饮料', '植物饮料'):
            assert -1.0000001 <= inv1[c] <= 1.0000001
        res['meta'] = {'mode': 'smoke'}
        (OUT / 'report_smoke.json').write_text(
            json.dumps(res, indent=1, default=float), encoding='utf-8')
        print('smoke ok', json.dumps(res, indent=1, default=float),
              flush=True)
        return

    # consistency: recompute 水果 pair from frozen 4031 states
    mat31 = json.loads((SRC31 / 'materials.json').read_text(
        encoding='utf-8'))
    st31 = np.load(SRC31 / 'states_new32.npy')
    keys31 = sorted(mat31['sentences'].keys())
    S31 = {k: st31[L, i] for i, k in enumerate(keys31)}
    mat20 = json.loads((SRC31.parent / 'p4020_cone_src' /
                        'materials.json').read_text(encoding='utf-8'))
    e2c20 = {p['e']: p['c'] for p in mat20['pairs']}
    cons = {}
    rep31 = json.loads((SRC31 / 'report_main.json').read_text(
        encoding='utf-8'))
    for c, ents in (('热带水果', ['芒果', '菠萝', '荔枝']),
                    ('浆果', ['蓝莓', '草莓', '桑葚'])):
        eo = np.mean([S31[f'Q0ISA|{e}|{c}'] - S31[f'Q0BASE|{e}|{e}']
                      for e in ents], axis=0)
        oc = (S31[f'CISA|{c}|水果'] - S31[f'CBASE|{c}|{c}'])
        v = cos(unit(eo), unit(oc))
        cons[c] = abs(v - rep31['inv1_per_class_16'][c])
        assert cons[c] < 1e-6, (c, cons[c])
    res['consistency_vs_4031'] = cons

    # ---- gates --------------------------------------------------------
    d1 = inv1['主食'] - inv1['腌制食品']
    d2 = inv1['零食'] - inv1['腌制食品']
    d3 = inv1['碳酸饮料'] - inv1['植物饮料']
    g_f1 = {'paired_diffs': {'主食-腌制食品': d1, '零食-腌制食品': d2,
                             '碳酸饮料-植物饮料': d3},
            'mean': float(np.mean([d1, d2, d3])),
            'pass': bool(min(d1, d2, d3) > 0
                         and float(np.mean([d1, d2, d3])) >= 0.15)}
    g_f2 = {'median_hf': float(np.median([inv1[c] for c in HF])),
            'pass': bool(np.median([inv1[c] for c in HF]) >= 0.6)}
    res['g_F1'] = g_f1
    res['g_F2'] = g_f2
    degenerate = [c for c in NEW if norms[c] < 0.2]
    res['degenerate_classes'] = degenerate
    if g_f1['pass'] and g_f2['pass']:
        verdict = 'FREQ_RICH_CLOSED'
    elif g_f2['pass']:
        verdict = 'FREQ_HF_ONLY'
    elif g_f1['pass']:
        verdict = 'FREQ_WITHIN_ONLY'
    else:
        verdict = 'FREQ_REJECT'
    res['verdict'] = verdict
    res['meta'] = {'mode': 'main', 'n_new_sentences': len(S),
                   'model': 'GLM4-9B', 'layer': L,
                   'prereg': 'P4033_FREQ_PREREG_v1.md',
                   't_start': time.strftime('%Y-%m-%d %H:%M:%S',
                                            time.localtime(t0))}
    (OUT / 'report_main.json').write_text(
        json.dumps(res, indent=1, default=float), encoding='utf-8')
    np.save(OUT / 'states_new40.npy', states)
    print(json.dumps({k: res[k] for k in ('g_F1', 'g_F2', 'verdict',
                                          'inv1_new', 'norm_ratio',
                                          'embed_zero')},
                     ensure_ascii=False, indent=1, default=float),
          flush=True)
    print(f'wall {(time.time() - t0) / 60:.1f} min', flush=True)


def selftest():
    # synthetic cos tripwire
    a = np.array([1.0, 0.0])
    b = np.array([np.cos(np.radians(45)), np.sin(np.radians(45))])
    assert abs(cos(a, b) - np.cos(np.radians(45))) < 1e-9
    S = build_sentences()
    assert len(S) == 40, len(S)
    assert S['Q0ISA|薯片|零食'] == '薯片是一种零食。'
    assert S['CISA|植物饮料|饮料'] == '植物饮料是一种饮料。'
    assert S['CBASE|主食|主食'] == '主食是一种主食。'
    assert set(HF) == {'零食', '主食', '碳酸饮料'}
    assert set(BOOKISH) == {'腌制食品', '植物饮料'}
    for c, d in NEW.items():
        assert len(d['entities']) == 3
    # cornerstone construction: r1 token identity in suffix frames
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('models/hf/glm4-9b-chat-hf',
                                        local_files_only=True)
    for e, c in (('芒果', '水果'), ('琵琶', '弦乐器'), ('薯片', '零食'),
                 ('豆浆', '植物饮料'), ('榨菜', '腌制食品')):
        isa = tok.encode(f'{e}是一种{c}{SUFFIX}', add_special_tokens=False)
        base = tok.encode(f'{e}是一种{e}{SUFFIX}', add_special_tokens=False)
        assert isa[-2] == base[-2], (e, c)
    assert (SRC31 / 'states_new32.npy').exists()
    assert (SRC31 / 'report_main.json').exists()
    assert (OUT / 'materials.json').exists()
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
