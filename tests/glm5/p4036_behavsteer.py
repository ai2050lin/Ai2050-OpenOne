# -*- coding: utf-8 -*-
"""P4036 v2: behavioral steering — inject LOEO class ops at L34.

Mode Q (question, v1): saturated at baseline (mass>0.99) — recorded,
dose 1.0 arms confirm suppression sign.
Mode C (cloze, v2): teacher-forced scoring of f"{e}是一种{g}", g in 7
single-token parents; injection & readout at prefix-last token
(width-2). Gates G-B0v2..B3v2 (PREREG v2).
Ops: Q0-frame LOEO from ISA/BASE declarative sentences (4027口径).
"""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3962_d2_qwen14_cross import build_batch  # noqa: E402

OUT = Path('tests/glm5/result/p4036_behavsteer')
OUT.mkdir(parents=True, exist_ok=True)
MAT20 = Path('tests/glm5/result/p4020_cone_src/materials.json')
N_LAYERS = 40
INJECT_L = 34
BATCH = 72
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
PROMPTS_Q = {'PQ': '{e}属于哪一类？', 'PA': '{e}属于哪一大类？答：{e}属于'}
DOSES = (0.5, 1.0, 2.0)
PAIR_CLASS = {'上衣': '弦乐器', '裤子': '管乐器', '裙子': '键盘乐器', '帽子': '打击乐器',
              '厨房电器': '弦乐器', '清洁电器': '管乐器', '影音电器': '键盘乐器',
              '制冷电器': '打击乐器', '弦乐器': '上衣', '管乐器': '裤子',
              '键盘乐器': '裙子', '打击乐器': '帽子'}

LOGF = OUT / ('smoke_log.txt' if '--smoke' in sys.argv else 'run_log.txt')
def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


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


def run_states(model, sentences):
    """Declarative-sentence states at width-2 (4027口径)."""
    out = []
    for st, ids, vb, pos, mask, width in _batches(model, sentences):
        assert bool((vb[:, width - 2]).all()), 'width-2 not all content'
        xb = forward_blocks(model, ids, pos, mask, width, INJECT_L)
        xb = run_blocks_tail(model, xb, ids, pos, mask, width)
        out.append(xb[range(ids.shape[0]), width - 2].float()
                   .detach().cpu().numpy())
        log(f'packet {len(out)}')
    return np.concatenate(out, axis=0)


def run_logits(model, prompts, add_vecs=None, dose=1.0, col_off=0):
    """Logits at col width-1-col_off; injection at the same col."""
    out = []
    for st, ids, vb, pos, mask, width in _batches(model, prompts):
        r = width - 1 - col_off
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
        return 1.0, 0, 0
    npos = int((x > 0).sum())
    from math import comb
    k = max(npos, n - npos)
    p = sum(comb(n, i) for i in range(k, n + 1)) / (2 ** n) * 2
    return min(1.0, p), npos, n


def dd_metric(L, cand_ids, correct_pos):
    row = L[cand_ids]
    c = row[correct_pos]
    others = np.concatenate([row[:correct_pos], row[correct_pos + 1:]])
    lse = np.log(np.sum(np.exp(others - others.max()))) + others.max()
    return float(c - lse)


def softmax7(L, cand_ids):
    row = L[cand_ids].astype(np.float64)
    e = np.exp(row - row.max())
    return e / e.sum()


def cloze_margins(L, es, e2g, cand_ids):
    """L rows e-major (entity x 7 parents). Returns per-entity margin,
    rank, prob7. lp_row = log_softmax over vocab at readout col."""
    n = len(es)
    rows = L.shape[0]
    assert rows == n * 7, (rows, n)
    mx = L.max(axis=1, keepdims=True)
    lse = np.log(np.exp(L - mx).sum(axis=1)) + mx[:, 0]
    lp_all = L[np.arange(rows), np.tile(cand_ids, n)] - lse
    margins, ranks, probs = [], [], []
    for i in range(n):
        lp7 = lp_all[i * 7:(i + 1) * 7]
        ci = PARENTS.index(e2g[es[i]])
        others = np.concatenate([lp7[:ci], lp7[ci + 1:]])
        margins.append(float(lp7[ci] - (np.log(np.exp(others
                        - others.max()).sum()) + others.max())))
        pr = np.exp(lp7 - lp7.max()); pr /= pr.sum()
        probs.append(float(pr[ci]))
        ranks.append(1 + int(sum(1 for j in range(7) if j != ci
                                 and lp7[j] > lp7[ci])))
    return margins, ranks, probs


def selftest():
    log('selftest: begin')
    p, npos, n = sign_test_pos([1.0] * 30)
    assert p <= 4.7e-4 and npos == 30 and n == 30, (p, npos, n)
    p2, npos2, n2 = sign_test_pos([1.0] * 20 + [0.0] * 5 + [-1.0] * 3)
    assert npos2 == 20 and n2 == 23
    log('selftest1 (sign test) PASS')
    L = np.array([1.0, 3.0, 2.0, 0.5, 0.2, 4.0, 1.5])
    manual = 3.0 - np.log(np.exp(1.0) + np.exp(2.0) + np.exp(0.5)
                          + np.exp(0.2) + np.exp(4.0) + np.exp(1.5))
    assert abs(dd_metric(L, np.arange(7), 1) - manual) < 1e-10
    sm = softmax7(L, np.arange(7))
    assert abs(sm.sum() - 1.0) < 1e-12
    log('selftest2 (formulas) PASS')
    # cloze_margins synthetic: 2 entities x 7 rows (e-major, rows=n*7)
    lp7 = np.array([1.0, 3.0, 2.0, 0.5, 0.2, 4.0, 1.5])
    fake = np.tile(lp7, (14, 1))
    es_fake = ['x', 'y']
    e2g_fake = {'x': '家电', 'y': '食品'}  # 家电 pos1, 食品 pos5
    cand = list(range(7))
    m, r, pr = cloze_margins(fake, es_fake, e2g_fake, cand)
    assert abs(m[0] - manual) < 1e-10 and r[0] == 2 and m[0] < 0
    assert m[1] > 0 and pr[1] > pr[0] and 0 < pr[0] < 1
    assert abs(m[1] - (4.0 - (np.log(np.exp(1) + np.exp(3) + np.exp(2)
              + np.exp(0.5) + np.exp(0.2) + np.exp(1.5))))) < 1e-10
    log('selftest3 (cloze margins) PASS')
    tok = __import__('transformers').AutoTokenizer.from_pretrained(
        'models/hf/glm4-9b-chat-hf', local_files_only=True,
        trust_remote_code=True)
    ft = {g: tok.encode(g, add_special_tokens=False) for g in PARENTS}
    assert all(len(v) == 1 for v in ft.values()), ft
    assert len(set(v[0] for v in ft.values())) == 7
    m20 = json.loads(MAT20.read_text(encoding='utf-8'))
    e2c = {p_['e']: p_['c'] for p_ in m20['pairs']}
    es = sorted(e2c)
    assert len(es) == 36 and len(set(e2c.values())) == 12
    for e in es:
        mates = [x for x in es if e2c[x] == e2c[e] and x != e]
        assert len(mates) == 2, e
    assert set(PAIR_CLASS) == set(e2c.values())
    log('selftest4 (materials, 7 parents single-token) PASS')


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
    log(f'entities={len(es)}')

    # ---- 1. LOEO ops (Q0 frame, 4027口径) ----------------------------
    sents, keys = [], []
    for e in es:
        sents.append(f'{e}是一种{e2g[e]}。'); keys.append(('ISA', e))
        sents.append(f'{e}是一种{e2c[e]}。'); keys.append(('BASE', e))
    S = run_states(model, sents)
    D = {k: S[i] for i, k in enumerate(keys)}
    ops = {}
    for e in es:
        mates = [x for x in es if e2c[x] == e2c[e] and x != e]
        ops[e] = (D[('ISA', mates[0])] - D[('BASE', mates[0])]
                  + D[('ISA', mates[1])] - D[('BASE', mates[1])]) / 2
    op_med = float(np.median([np.linalg.norm(ops[e]) for e in es]))
    log(f'op_norm_med={op_med:.3f}')

    pe = es[0]
    ids, vb, pos, mask, width = build_batch(
        [tok.encode(PROMPTS_Q['PQ'].format(e=pe), add_special_tokens=False)],
        tok.pad_token_id, 'cuda')
    with model.t.no_grad():
        xb0 = forward_blocks(model, ids, pos, mask, width, INJECT_L)
        h_norm = float(np.linalg.norm(
            xb0[0, width - 1].float().detach().cpu().numpy()))
    alpha_nat = op_med / max(h_norm, 1e-6)
    assert 0.01 < alpha_nat < 10, f'alpha_nat abnormal {alpha_nat}'
    log(f'alpha_nat={alpha_nat:.4f}')

    # ---- 2. Mode Q: baseline + dose-1.0 arms (recorded, v1 saturated) -
    base_q = {}
    for pk, tpl in PROMPTS_Q.items():
        base_q[pk] = run_logits(model, [tpl.format(e=e) for e in es])
    mass, rank = {}, {}
    for pk in PROMPTS_Q:
        ms, rk = [], []
        for i, e in enumerate(es):
            pr = softmax7(base_q[pk][i], cand_ids)
            ci = PARENTS.index(e2g[e])
            ms.append(pr[ci])
            rk.append(1 + int(sum(1 for j in range(7) if j != ci and pr[j] > pr[ci])))
        mass[pk] = float(np.mean(ms)); rank[pk] = float(np.mean(rk))
    sel_q = max(PROMPTS_Q, key=lambda k: (mass[k], k == 'PQ'))
    log(f"Q baseline mass PQ={mass['PQ']:.4f} PA={mass['PA']:.4f} -> {sel_q}")
    rng = np.random.default_rng(4036)
    rand_v = {e: (lambda v: v / np.linalg.norm(v) * op_med)(
        rng.standard_normal(ops[e].shape[0])) for e in es}
    cls_entities = {}
    for e in es:
        cls_entities.setdefault(e2c[e], []).append(e)
    other_op = {}
    for e in es:
        pcl = PAIR_CLASS[e2c[e]]
        assert pcl != e2c[e]
        pool = [ops[x] for x in es if e2c[x] == pcl]
        assert pool, (e, pcl)
        other_op[e] = pool[0]
    mats_e = {'same': {e: ops[e] for e in es},
              'other': {e: other_op[e] for e in es},
              'rand': {e: rand_v[e] for e in es}}

    def arms_question(dose):
        tpl = PROMPTS_Q[sel_q]
        prompts = [tpl.format(e=e) for e in es]
        dd = {}
        for arm in ('same', 'other', 'rand'):
            av = np.stack([mats_e[arm][e] for e in es])
            L = run_logits(model, prompts, add_vecs=av, dose=dose)
            dd[arm] = [dd_metric(L[i], cand_ids, PARENTS.index(e2g[e]))
                       - dd_metric(base_q[sel_q][i], cand_ids,
                                   PARENTS.index(e2g[e]))
                       for i, e in enumerate(es)]
        return dd

    dd_q = arms_question(alpha_nat * 1.0)
    p_q1, nq1, nq1t = sign_test_pos(np.array(dd_q['same']) - np.array(dd_q['rand']))
    log(f"Q dose1.0 mean dd same={np.mean(dd_q['same']):.4f} "
        f"other={np.mean(dd_q['other']):.4f} rand={np.mean(dd_q['rand']):.4f} "
        f"p(same-rand)={p_q1:.3g}")

    # ---- 3. Mode C: cloze scoring -------------------------------------
    cloze_prompts = [f'{e}是一种{g}' for e in es for g in PARENTS]
    av_e = {arm: np.stack([mats_e[arm][e] for e in es for _ in PARENTS])
            for arm in ('same', 'other', 'rand')}
    Lb = run_logits(model, cloze_prompts, col_off=1)
    mb, rb, pb = cloze_margins(Lb, es, e2g, cand_ids)
    mean_mb, mean_rb, mean_pb = float(np.mean(mb)), float(np.mean(rb)), float(np.mean(pb))
    log(f'C baseline margin={mean_mb:.4f} rank={mean_rb:.2f} prob7={mean_pb:.4f}')
    g_b0 = bool(mean_mb > 0 and mean_rb <= 3.0 and mean_pb <= 0.95)
    dd_c = {arm: {} for arm in ('same', 'other', 'rand')}
    cmean = {arm: {} for arm in ('same', 'other', 'rand')}
    for d in DOSES:
        for arm in ('same', 'other', 'rand'):
            L = run_logits(model, cloze_prompts, add_vecs=av_e[arm],
                           dose=alpha_nat * d, col_off=1)
            ma, _, _ = cloze_margins(L, es, e2g, cand_ids)
            dd_c[arm][str(d)] = [ma[i] - mb[i] for i in range(len(es))]
            cmean[arm][str(d)] = float(np.mean(dd_c[arm][str(d)]))
        log(f"C dose {d}: same={cmean['same'][str(d)]:.4f} "
            f"other={cmean['other'][str(d)]:.4f} rand={cmean['rand'][str(d)]:.4f}")
    p_b1, npos1, n1 = sign_test_pos(np.array(dd_c['same']['1.0'])
                                    - np.array(dd_c['rand']['1.0']))
    p_b2, npos2, n2 = sign_test_pos(np.array(dd_c['same']['1.0'])
                                    - np.array(dd_c['other']['1.0']))
    g_b1 = bool(p_b1 < 0.01 and npos1 > n1 / 2)
    g_b2 = bool(p_b2 < 0.01 and npos2 > n2 / 2)
    mv = [cmean['same'][str(d)] for d in DOSES]
    mono = mv[1] >= mv[0] and mv[2] >= mv[1]
    ra = np.array([0, 1, 2], float)
    rbv = np.argsort(np.argsort([np.median(dd_c['same'][str(d)])
                                 for d in DOSES])).astype(float)
    sp = float(np.dot(ra - ra.mean(), rbv - rbv.mean())
               / (np.linalg.norm(ra - ra.mean())
                  * np.linalg.norm(rbv - rbv.mean()) + 1e-12))
    g_b3 = bool(mono or sp >= 0.8)
    if not g_b0:
        verdict = 'CLOZE_NO_CONTEXT'
    elif g_b1 and g_b2 and g_b3:
        verdict = 'BEHAV_CLOZE_PASS'
    elif g_b1 or g_b2:
        verdict = 'BEHAV_CLOZE_PARTIAL'
    else:
        verdict = 'BEHAV_CLOZE_REJECT'
    report = {'meta': {'phase': 4036, 'prereg': 'PREREG_v1.md (v2 amendment)',
                       'smoke': smoke, 'n_entities': len(es),
                       'alpha_nat': alpha_nat, 'op_norm_med': op_med,
                       'selected_prompt_q': sel_q,
                       'baseline_mass_q': mass, 'baseline_rank_q': rank,
                       'c_baseline': {'margin': mean_mb, 'rank': mean_rb,
                                      'prob7': mean_pb},
                       'elapsed_s': round(time.time() - t0, 1)},
              'mode_q_dose1': {'dd_mean': {a: float(np.mean(v)) for a, v in dd_q.items()},
                               'p_same_minus_rand': p_q1},
              'mode_c_dd_mean': cmean,
              'mode_c_dd_per_entity': {a: {d: [round(x, 6) for x in v]
                                           for d, v in dd_c[a].items()}
                                       for a in dd_c},
              'gates': {'G-B0v2': g_b0,
                        'G-B1v2': [g_b1, p_b1, npos1, n1],
                        'G-B2v2': [g_b2, p_b2, npos2, n2],
                        'G-B3v2': [g_b3, mv, sp]},
              'verdict': verdict}
    name = 'report_smoke.json' if smoke else 'report_main.json'
    json.dump(report, open(OUT / name, 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    log(f'verdict={verdict} g_b0={g_b0} p_b1={p_b1:.3g} p_b2={p_b2:.3g} '
        f'g_b3={g_b3} elapsed={time.time()-t0:.0f}s')


if __name__ == '__main__':
    ap = sys.argv
    if '--stage' not in ap:
        print('usage: --stage selftest|smoke|main [--smoke]'); sys.exit(1)
    stage = ap[ap.index('--stage') + 1]
    {'selftest': selftest, 'smoke': lambda: main(smoke=True),
     'main': lambda: main(smoke=False)}[stage]()
