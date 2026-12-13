# -*- coding: utf-8 -*-
"""P4031 main: lexical-form hypothesis for INV1 closure.

New 32 sentences forward (GLM4-9B, L34, width-2) + frozen 4024/4030
states. INV1 per class with the SAME formula as P4030; gates G-L1
(paired within 水果) and G-L2 (exact vs non-exact containment groups,
exhaustive label permutation C(16,5)).

Prereg: research/glm5/docs/P4031_LEX_PREREG_v1.md
"""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3962_d2_qwen14_cross import build_batch       # noqa: E402
from p4031_lex_materials import NEW, build_sentences, groups_exact  # noqa

MAT = Path('tests/glm5/result/p4031_lex/materials.json')
SRC24 = Path('tests/glm5/result/p4024_eqsuf')
SRC30 = Path('tests/glm5/result/p4030_chain')
REP30 = SRC30 / 'report_main.json'
OUT = Path('tests/glm5/result/p4031_lex')
N_LAYERS = 40
L = 34
BATCH = 32

C2G_OLD = {'上衣': '服装', '裤子': '服装', '裙子': '服装', '帽子': '服装',
           '厨房电器': '家电', '清洁电器': '家电', '影音电器': '家电',
           '制冷电器': '家电', '弦乐器': '乐器', '管乐器': '乐器',
           '键盘乐器': '乐器', '打击乐器': '乐器'}


def capture_states(model, seqs_ids):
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


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-12)


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)
                                 + 1e-12))


def main(smoke=False):
    t0 = time.time()
    mat = json.loads(MAT.read_text(encoding='utf-8'))
    S = mat['sentences']
    keys = sorted(S.keys())
    if smoke:
        keep = [k for k in keys
                if k.split('|')[1] in ('浆果', '热带水果')
                or k.split('|')[1] in ('芒果', '蓝莓', '菠萝', '草莓',
                                       '荔枝', '桑葚')]
        keys = sorted(keep)
    OUT.mkdir(parents=True, exist_ok=True)
    from kv_bf_glm9 import Engine
    model = Engine()
    seqs = [model.tok.encode(S[k], add_special_tokens=False)
            for k in keys]
    print(f'forward {len(seqs)} sentences (smoke={smoke})', flush=True)
    states = capture_states(model, seqs)
    assert states.shape == (N_LAYERS, len(keys), model.width)
    Sm = {k: states[L, i] for i, k in enumerate(keys)}
    np.save(OUT / 'states_new32.npy', states)

    # ---- frozen old states ------------------------------------------
    mat24 = json.loads((SRC24 / 'materials.json').read_text(
        encoding='utf-8'))
    st24 = np.load(SRC24 / 'states_all_layers.npy')
    keys24 = sorted(mat24['sentences'].keys())
    S24 = {k: st24[L, i] for i, k in enumerate(keys24)}
    mat30 = json.loads((SRC30 / 'materials.json').read_text(
        encoding='utf-8'))
    st30 = np.load(SRC30 / 'states_new39.npy')
    keys30 = sorted(mat30['sentences'].keys())
    S30 = {k: st30[L, i] for i, k in enumerate(keys30)}
    e2c24 = {p['e']: p['c'] for p in mat24['pairs']}

    def ent_op_new(c):
        ce = NEW[c]['entities']
        d = np.mean([Sm[f'Q0ISA|{e}|{c}'] - Sm[f'Q0BASE|{e}|{e}']
                     for e in ce], axis=0)
        return d

    def ent_op_old(c):
        ce = sorted(e for e, cc in e2c24.items() if cc == c)
        d = np.mean([S24[f'Q0ISA|{e}'] - S24[f'Q0BASE|{e}']
                     for e in ce], axis=0)
        return d

    def op_c_new(c):
        return Sm[f'CISA|{c}|{NEW[c]["g"]}'] - Sm[f'CBASE|{c}|{c}']

    def op_c_old(c):
        return S30[f'CISA|{c}|{C2G_OLD[c]}'] - S30[f'CBASE|{c}|{c}']

    inv1 = {}
    norms = {}
    for c in list(C2G_OLD):
        eo, oc = ent_op_old(c), op_c_old(c)
        inv1[c] = cos(unit(eo), unit(oc))
        norms[c] = {'ent': float(np.linalg.norm(eo)),
                    'op': float(np.linalg.norm(oc))}
    if smoke:
        # consistency subset: recompute 2 old classes, compare to 4030
        rep30 = json.loads(REP30.read_text(encoding='utf-8'))
        for c in ('上衣', '打击乐器'):
            diff = abs(inv1[c] - rep30['cos_inv1_per_class'][c])
            assert diff < 1e-6, (c, diff)
        for c in ('浆果', '热带水果'):
            eo, oc = ent_op_new(c), op_c_new(c)
            v = cos(unit(eo), unit(oc))
            assert -1.0000001 <= v <= 1.0000001
        res = {'smoke': 'ok', 'inv1_subset': {c: inv1[c]
                                              for c in ('上衣', '打击乐器')}}
        res['meta'] = {'mode': 'smoke'}
        (OUT / 'report_smoke.json').write_text(
            json.dumps(res, indent=1, default=float), encoding='utf-8')
        print('smoke ok', res, flush=True)
        return

    for c in NEW:
        eo, oc = ent_op_new(c), op_c_new(c)
        inv1[c] = cos(unit(eo), unit(oc))
        norms[c] = {'ent': float(np.linalg.norm(eo)),
                    'op': float(np.linalg.norm(oc))}
    rep30 = json.loads(REP30.read_text(encoding='utf-8'))
    cons_max = max(abs(inv1[c] - rep30['cos_inv1_per_class'][c])
                   for c in C2G_OLD)
    assert cons_max < 1e-6, cons_max

    res = {'inv1_per_class_16': inv1, 'norm_ratio': {
        c: norms[c]['op'] / max(norms[c]['ent'], 1e-12)
        for c in norms}, 'consistency_vs_4030_maxabs': cons_max,
        'tok_len_subclass': {}}
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('models/hf/glm4-9b-chat-hf',
                                        local_files_only=True)
    allc = list(C2G_OLD) + list(NEW)
    for c in allc:
        res['tok_len_subclass'][c] = len(tok.encode(
            c, add_special_tokens=False))

    # degenerate flag: op_c much smaller than ent_op
    degenerate = [c for c in allc if norms[c]['op']
                  < 0.2 * norms[c]['ent']]
    res['degenerate_classes'] = degenerate

    # ---- G-L1 paired within 水果 ------------------------------------
    d_pair = inv1['浆果'] - inv1['热带水果']
    res['g_L1'] = {'paired_diff': d_pair, 'pass': bool(d_pair >= 0.15)}

    # ---- G-L2 exhaustive permutation --------------------------------
    exact, nonexact = groups_exact()
    vals = {c: inv1[c] for c in allc}
    assert set(exact) | set(nonexact) == set(allc)
    assert not (set(exact) & set(nonexact))
    obs = float(np.median([vals[c] for c in nonexact])
                - np.median([vals[c] for c in exact]))
    pool = sorted(vals.values())
    n_ex = len(exact)
    cnt = tot = 0
    for combo in itertools.combinations(pool, n_ex):
        rest = pool[:]
        for v in combo:
            rest.remove(v)
        st_ = float(np.median(rest) - np.median(combo))
        tot += 1
        if st_ >= obs:
            cnt += 1
    res['g_L2'] = {'median_nonexact': float(np.median(
        [vals[c] for c in nonexact])),
        'median_exact': float(np.median([vals[c] for c in exact])),
        'obs_stat': obs, 'p_one_sided': cnt / tot, 'pass': False}
    res['g_L2']['pass'] = bool(obs > 0 and cnt / tot <= 0.05)

    if res['g_L1']['pass'] and res['g_L2']['pass']:
        verdict = 'LEX_CONT_DECOUPLE'
    elif res['g_L1']['pass']:
        verdict = 'LEX_CONT_PARTIAL'
    else:
        verdict = 'LEX_CONT_REJECT'
    res['verdict'] = verdict
    res['meta'] = {'mode': 'main', 'n_new_sentences': len(
        json.loads(MAT.read_text(encoding='utf-8'))['sentences']),
        'model': 'GLM4-9B', 'layer': L,
        'prereg': 'P4031_LEX_PREREG_v1.md',
        't_start': time.strftime('%Y-%m-%d %H:%M:%S',
                                 time.localtime(t0))}
    (OUT / 'report_main.json').write_text(
        json.dumps(res, indent=1, default=float), encoding='utf-8')
    print(json.dumps({k: res[k] for k in
                      ('g_L1', 'g_L2', 'verdict',
                       'inv1_per_class_16', 'norm_ratio',
                       'degenerate_classes')},
                     ensure_ascii=False, indent=1, default=float),
          flush=True)
    print(f'wall {(time.time() - t0) / 60:.1f} min', flush=True)


def selftest():
    # synthetic angle tripwire
    a = np.array([1.0, 0.0])
    b = np.array([np.cos(np.radians(30)), np.sin(np.radians(30))])
    assert abs(cos(a, b) - np.cos(np.radians(30))) < 1e-9
    assert abs(np.degrees(np.arccos(cos(a, b))) - 30) < 1e-9
    S = build_sentences()
    assert len(S) == 32
    assert S['Q0ISA|芒果|热带水果'] == '芒果是一种热带水果。'
    assert S['CBASE|浆果|浆果'] == '浆果是一种浆果。'
    assert S['CISA|海水鱼|鱼类'] == '海水鱼是一种鱼类。'
    exact, nonexact = groups_exact()
    assert len(exact) == 5 and len(nonexact) == 11
    assert '热带水果' in exact and '浆果' in nonexact
    assert set(exact) | set(nonexact) == set(list(C2G_OLD) + list(NEW))
    # frozen artifacts present
    assert (SRC24 / 'states_all_layers.npy').exists()
    assert (SRC30 / 'states_new39.npy').exists()
    assert (REP30).exists()
    assert MAT.exists()
    # tokenizer sanity
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('models/hf/glm4-9b-chat-hf',
                                        local_files_only=True)
    for w in ('芒果', '浆果', '热带水果', '淡水鱼', '金枪鱼', '秋刀鱼',
              '桑葚', '鲢鱼'):
        ids = tok.encode(w, add_special_tokens=False)
        assert len(ids) >= 1 and tok.decode(ids) == w, w
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode in ('smoke', 'main'):
        main(smoke=(mode == 'smoke'))
    else:
        raise SystemExit(f'unknown mode {mode}')
