# -*- coding: utf-8 -*-
"""P4040: separate class-specific component of u_e (natural consumption step)
and persist P4039's logits for component-level decomposition.

A1: u~ = u - mean(u); cos(op, u~) vs cos(op, u)=0.161 (P4039).
A2: per-arm median dlogit_g / dlogit_dot persisted.
A3: 7-candidate margin replication at dose 1.0 (4036 anchor).
Gates G-C1 / G-C2 (descriptive) / G-C3 frozen in PREREG_v1.md.
"""
import argparse
import hashlib
import json
import sys
import time
from math import comb
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3962_d2_qwen14_cross import build_batch  # noqa: E402

OUT = Path('tests/glm5/result/p4040_usep')
OUT.mkdir(parents=True, exist_ok=True)
MAT20 = Path('tests/glm5/result/p4020_cone_src/materials.json')
N_LAYERS = 40
INJECT_L = 34
BATCH = 72
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
DOSES = (0.5, 1.0, 2.0)
PAIR_CLASS = {'上衣': '弦乐器', '裤子': '管乐器', '裙子': '键盘乐器', '帽子': '打击乐器',
              '厨房电器': '弦乐器', '清洁电器': '管乐器', '影音电器': '键盘乐器',
              '制冷电器': '打击乐器', '弦乐器': '上衣', '管乐器': '裤子',
              '键盘乐器': '裙子', '打击乐器': '帽子'}
SMOKE = '--smoke' in sys.argv
LOGF = OUT / ('smoke_log.txt' if SMOKE else 'run_log.txt')


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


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


def run_blocks_tail(model, xb, ids, pos, mask, width):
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
    return xb


def _batches(model, sentences):
    pad = model.tok.pad_token_id
    with model.t.no_grad():
        for st in range(0, len(sentences), BATCH):
            chunk = sentences[st:st + BATCH]
            ids_list = [model.tok.encode(s, add_special_tokens=False)
                        for s in chunk]
            ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
            yield st, ids, vb, pos, mask, width


def run_states(model, sentences, r_off):
    out = []
    for st, ids, vb, pos, mask, width in _batches(model, sentences):
        r = width - r_off
        assert bool(vb[:, r].all()), f'col {r} not all content'
        xb = forward_blocks(model, ids, pos, mask, width, INJECT_L)
        xb = run_blocks_tail(model, xb, ids, pos, mask, width)
        out.append(xb[range(ids.shape[0]), r].float()
                   .detach().cpu().numpy())
        log(f'packet {len(out)}')
    return np.concatenate(out, axis=0)


def run_logits(model, prompts, add_vecs=None, dose=1.0):
    out = []
    for st, ids, vb, pos, mask, width in _batches(model, prompts):
        r = width - 2
        assert bool(vb[:, r].all()), f'col {r} not all content'
        xb = forward_blocks(model, ids, pos, mask, width, INJECT_L)
        if add_vecs is not None:
            vecs = add_vecs[st:st + ids.shape[0]]
            nn = ids.shape[0]
            vt = torch.from_numpy(np.ascontiguousarray(
                np.asarray(vecs, dtype=np.float32))).to(xb.device)
            xb[range(nn), r] += (dose * vt).to(xb.dtype)
        xb = run_blocks_tail(model, xb, ids, pos, mask, width)
        lg = model.logits(xb[:, r]).float().detach().cpu().numpy()
        assert np.isfinite(lg).all(), 'logits not finite'
        out.append(lg)
        log(f'packet {len(out)}')
    return np.concatenate(out, axis=0)


def sign_test_pos(x):
    x = np.asarray(x, dtype=float)
    x = x[x != 0]
    n = len(x)
    if n == 0:
        return 1.0, 0
    npos = int((x > 0).sum())
    k = max(npos, n - npos)
    p = sum(comb(n, i) for i in range(k, n + 1)) / (2 ** n) * 2
    return min(1.0, p), npos


def cosv(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0


def selftest():
    res = {}
    # 1) mean-removal sanity: planted common + class-specific part
    rng = np.random.default_rng(5)
    hid = 8
    u = {}
    common = rng.normal(size=hid) * 10
    cls_dir = rng.normal(size=hid)
    cls_dir /= np.linalg.norm(cls_dir)
    ents = [f'e{i}' for i in range(6)]
    e2c = {e: ('A' if i < 3 else 'B') for i, e in enumerate(ents)}
    for i, e in enumerate(ents):
        u[e] = common + (2.0 * cls_dir if e2c[e] == 'A'
                         else 0.2 * rng.normal(size=hid))
    ubar = np.mean([u[e] for e in ents], axis=0)
    ut = {e: u[e] - ubar for e in ents}
    # class-A ops point along cls_dir
    ops = {e: (2.0 * cls_dir + 0.1 * rng.normal(size=hid))
           if e2c[e] == 'A' else 0.1 * rng.normal(size=hid) for e in ents}
    c_before = float(np.median([cosv(ops[e], u[e]) for e in ents]))
    c_after = float(np.median([cosv(ops[e], ut[e]) for e in ents]))
    assert c_after > c_before, (c_before, c_after)
    res['s1'] = 'ok'
    # 2) sign_test_pos zero handling
    p, npos = sign_test_pos([0.1, -0.1, 0.2, 0.3, 0])
    assert npos == 3
    res['s2'] = 'ok'
    # 3) cosv zero-guard
    assert cosv(np.zeros(3), np.ones(3)) == 0.0
    res['s3'] = 'ok'
    (OUT / 'selftest_sha.json').write_text(
        json.dumps({'results': res, 'sha_script': sha256(__file__)[:16]},
                   ensure_ascii=False), encoding='utf-8')
    log('selftest PASS: ' + json.dumps(res))


def main(smoke=False):
    t0 = time.time()
    from kv_bf_glm9 import Engine
    m20 = json.loads(MAT20.read_text(encoding='utf-8'))
    e2c = {p_['e']: p_['c'] for p_ in m20['pairs']}
    e2g = {p_['e']: p_['g'] for p_ in m20['pairs']}
    es = sorted(e2c)
    if smoke:
        keep_c = ['上衣', '裤子', '弦乐器', '管乐器']
        es = [e for e in es if e2c[e] in keep_c]
    model = Engine()
    tok = model.tok
    cand_ids = [tok.encode(g, add_special_tokens=False)[0] for g in PARENTS]
    assert len(set(cand_ids)) == 7
    pid_period = tok.encode('。', add_special_tokens=False)[0]
    log(f'entities={len(es)}')

    # ---- 1. ops (Q0 LOEO, 4027口径) ------------------------------------
    sents, keys = [], []
    for e in es:
        sents.append(f'{e}是一种{e2g[e]}。'); keys.append(('ISA', e))
        sents.append(f'{e}是一种{e2c[e]}。'); keys.append(('BASE', e))
    S = run_states(model, sents, r_off=2)
    D = {k: S[i] for i, k in enumerate(keys)}
    ops = {}
    for e in es:
        mates = [x for x in es if e2c[x] == e2c[e] and x != e]
        ops[e] = (D[('ISA', mates[0])] - D[('BASE', mates[0])]
                  + D[('ISA', mates[1])] - D[('BASE', mates[1])]) / 2
    rng = np.random.default_rng(4036)
    rand_v = {e: (lambda v: v / np.linalg.norm(v) * float(np.median(
        [np.linalg.norm(ops[x]) for x in es])))(
        rng.standard_normal(ops[e].shape[0])) for e in es}
    other_op = {}
    for e in es:
        pcl = PAIR_CLASS[e2c[e]]
        pool = [ops[x] for x in es if e2c[x] == pcl]
        other_op[e] = pool[0]

    # ---- 2. u_e + persistence ------------------------------------------
    pref = [f'{e}是一种' for e in es]
    full = [f'{e}是一种{e2g[e]}。' for e in es]
    S_pref = run_states(model, pref, r_off=1)
    S_full = run_states(model, full, r_off=2)
    np.save(OUT / 'states_pref.npy', S_pref)
    np.save(OUT / 'states_full.npy', S_full)
    u = {e: S_full[i] - S_pref[i] for i, e in enumerate(es)}

    # A1: class-specific separation
    ubar = np.mean([u[e] for e in es], axis=0)
    ut1 = {e: u[e] - ubar for e in es}
    ut2 = {}
    for e in es:
        mates = [x for x in es if e2c[x] == e2c[e]]
        ut2[e] = u[e] - np.mean([u[x] for x in mates], axis=0)
    c_raw = {e: cosv(ops[e], u[e]) for e in es}
    c_1 = {e: cosv(ops[e], ut1[e]) for e in es}
    c_2 = {e: cosv(ops[e], ut2[e]) for e in es}
    diffs = [c_1[e] - c_raw[e] for e in es]
    p_c1, npos = sign_test_pos(diffs)
    med1 = float(np.median(list(c_1.values())))
    med2 = float(np.median(list(c_2.values())))
    med_raw = float(np.median(list(c_raw.values())))
    g_c1 = bool(p_c1 < 0.01 and med1 >= 0.3)
    log(f'cos(op,u): raw={med_raw:.4f} u~={med1:.4f} u~2={med2:.4f} '
        f'signp={p_c1:.4f} npos={npos}/{len(diffs)}  G-C1={g_c1}')

    # ---- 3. cloze logits persisted + A2/A3 ------------------------------
    cloze = [f'{e}是一种{g}' for e in es for g in PARENTS]
    veccloth = {'same': np.concatenate(
        [np.tile(ops[e], (7, 1)) for e in es], axis=0),
        'other': np.concatenate(
        [np.tile(other_op[e], (7, 1)) for e in es], axis=0),
        'rand': np.concatenate(
        [np.tile(rand_v[e], (7, 1)) for e in es], axis=0)}
    Lb = run_logits(model, cloze)
    np.save(OUT / 'logits_base.npy', Lb)
    base_g, base_dot = {}, {}
    for i, e in enumerate(es):
        ci = PARENTS.index(e2g[e])
        row = Lb[i * 7 + ci]
        base_g[e] = float(row[cand_ids[ci]])
        base_dot[e] = float(row[pid_period])
    arms = {}
    for arm in ('same', 'rand', 'other'):
        doses = DOSES if arm in ('same', 'rand') else (1.0,)
        for d in doses:
            L = run_logits(model, cloze, add_vecs=veccloth[arm], dose=d)
            np.save(OUT / f'logits_{arm}_{d}.npy', L)
            dg, dd, marg = [], [], []
            rows = L.shape[0]
            assert rows == len(es) * 7
            mx = L.max(axis=1, keepdims=True)
            lse = np.log(np.exp(L - mx).sum(axis=1)) + mx[:, 0]
            lp_all = L[np.arange(rows), np.tile(cand_ids, len(es))] - lse
            for i, e in enumerate(es):
                ci = PARENTS.index(e2g[e])
                row = L[i * 7 + ci]
                dg.append(float(row[cand_ids[ci]]) - base_g[e])
                dd.append(float(row[pid_period]) - base_dot[e])
                lp7 = lp_all[i * 7:(i + 1) * 7]
                others = np.concatenate([lp7[:ci], lp7[ci + 1:]])
                omax = others.max()
                marg.append(float(lp7[ci] - (np.log(np.exp(others - omax)
                                                     .sum()) + omax)))
            arms[f'{arm}_{d}'] = {'dg_med': float(np.median(dg)),
                                  'dd_med': float(np.median(dd)),
                                  'margin_med': float(np.median(marg)),
                                  'margins': marg}
            log(f'{arm} {d}: dg={arms[f"{arm}_{d}"]["dg_med"]:.3f} '
                f'dd={arms[f"{arm}_{d}"]["dd_med"]:.3f} '
                f'margin={arms[f"{arm}_{d}"]["margin_med"]:.3f}')

    # A2 descriptive: same vs rand components
    comp = {}
    for d in DOSES:
        comp[d] = {
            'dg_same_lt_rand': bool(
                arms[f'same_{d}']['dg_med'] < arms[f'rand_{d}']['dg_med']),
            'dd_same_ge_rand': bool(
                arms[f'same_{d}']['dd_med'] >= arms[f'rand_{d}']['dd_med'])}
        log(f'A2 dose={d}: dg(same<rand)={comp[d]["dg_same_lt_rand"]} '
            f'dd(same>=rand)={comp[d]["dd_same_ge_rand"]}')
    g_c2 = bool(all(comp[d]['dd_same_ge_rand'] for d in (1.0, 2.0))
                and all(comp[d]['dg_same_lt_rand'] for d in (1.0, 2.0)))

    # A3: margin sign test same vs other at dose 1.0
    m_same = arms['same_1.0']['margins']
    m_other = arms['other_1.0']['margins']
    d3 = [a - b for a, b in zip(m_same, m_other)]
    p_c3, npos3 = sign_test_pos(d3)
    g_c3 = bool(np.median(d3) < 0 and p_c3 < 0.05)
    log(f'A3 same-other margin: med={np.median(d3):.4f} signp={p_c3:.4f} '
        f'npos={npos3}/{len(d3)}  G-C3={g_c3}')

    verdict = 'USEP_CLASSSPECIFIC_PASS' if g_c1 else \
        'USEP_CLASSSPECIFIC_REJECT'
    log(f'verdict: {verdict}  elapsed={time.time() - t0:.0f}s')

    report = {
        'verdict': verdict,
        'gates': {'G_C1': g_c1, 'G_C2': g_c2, 'G_C3': g_c3},
        'a1': {'cos_raw_med': med_raw, 'cos_u1_med': med1,
               'cos_u2_med': med2, 'sign_p': p_c1, 'n_pos': npos,
               'n': len(diffs),
               'per_entity': {e: [c_raw[e], c_1[e], c_2[e]] for e in es}},
        'a2': {'components': {str(d): comp[d] for d in DOSES},
               'arms': {k: {kk: vv for kk, vv in v.items() if kk != 'margins'}
                        for k, v in arms.items()}},
        'a3': {'same_other_margin_med': float(np.median(d3)),
               'sign_p': p_c3, 'n_pos': npos3,
               'margin_sames': arms['same_1.0']['margin_med'],
               'margin_other': arms['other_1.0']['margin_med']},
        'meta': {'mode': 'smoke' if smoke else 'main', 'n_entities': len(es),
                 'mat20_sha': sha256(MAT20)[:16],
                 'script_sha': sha256(__file__)[:16],
                 'elapsed_s': time.time() - t0},
    }
    (OUT / ('report_smoke.json' if smoke else 'report_main.json')).write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    log('report written')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    else:
        main(smoke=(a.stage == 'smoke'))
