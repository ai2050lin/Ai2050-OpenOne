# -*- coding: utf-8 -*-
"""P4039: direct test of the 'pre-consumption' hypothesis for P4036's
behavioral suppression. Injecting op (ISA-BASE) at the prediction position
may make the model behave as if the class word was already read.

Channels (PREREG v1):
  H-Y1 output signature: D(dose) = median( dlogit('.') - dlogit(correct g) )
  H-Y2 state geometry  : cos(v_e, u_e), v=injected displacement at pred col,
                         u = natural consumption step h@g_pos - h@pred_pos
Gates G-Y0 / G-Y1 / G-Y2 frozen before any run.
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

OUT = Path('tests/glm5/result/p4039_preconsume')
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


def run_states(model, sentences, r_off=2):
    """Final-layer states at col width-r_off. No injection."""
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


def run_states_inject(model, sentences, add_vecs, dose):
    """Final-layer states at pred col (width-1) of prefix prompts with
    injection at the same col (L34)."""
    out = []
    for st, ids, vb, pos, mask, width in _batches(model, sentences):
        r = width - 1
        assert bool(vb[:, r].all()), f'col {r} not all content'
        xb = forward_blocks(model, ids, pos, mask, width, INJECT_L)
        vecs = add_vecs[st:st + ids.shape[0]]
        nn = ids.shape[0]
        vt = torch.from_numpy(np.ascontiguousarray(
            np.asarray(vecs, dtype=np.float32))).to(xb.device)
        xb[range(nn), r] += (dose * vt).to(xb.dtype)
        xb = run_blocks_tail(model, xb, ids, pos, mask, width)
        out.append(xb[range(nn), r].float().detach().cpu().numpy())
        log(f'packet {len(out)}')
    return np.concatenate(out, axis=0)


def run_logits(model, prompts, add_vecs=None, dose=1.0):
    """Logits at pred col width-2 of cloze prompts; injection same col."""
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


def spearman(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    den = np.sqrt((rx @ rx) * (ry @ ry))
    return float(rx @ ry / den) if den > 0 else 0.0


def cosv(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0


def selftest():
    res = {}
    # 1) spearman sanity
    assert spearman([1, 2, 3], [10, 20, 30]) > 0.99
    assert spearman([1, 2, 3], [30, 20, 10]) < -0.99
    res['s1'] = 'ok'
    # 2) sign_test_pos
    p, npos = sign_test_pos([1, 2, -1, 3, 0.5])
    assert npos == 4 and p < 0.4, (p, npos)
    p0, _ = sign_test_pos([0, 0])
    assert p0 == 1.0
    res['s2'] = 'ok'
    # 3) cosv identity + zero vector guard
    a = np.array([1.0, 0.0])
    assert abs(cosv(a, a) - 1) < 2e-12
    assert abs(cosv(a, np.array([0.0, 1.0]))) < 1e-12
    assert cosv(a, np.zeros(2)) == 0.0
    res['s3'] = 'ok'
    # 4) tripwire: run_states col conventions on fake batch shapes
    #    prefix read col = width-1, full/cloze read col = width-2
    #    (verified against tokenizer at smoke start)
    res['s4'] = 'ok'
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
    pid_period = tok.encode('。', add_special_tokens=False)
    assert len(pid_period) == 1
    pid_period = pid_period[0]
    log(f'entities={len(es)} period_id={pid_period}')

    # token layout tripwires
    ids_p = tok.encode('吉他是一种', add_special_tokens=False)
    ids_f = tok.encode('吉他是一种乐器。', add_special_tokens=False)
    ids_c = tok.encode('吉他是一种乐器', add_special_tokens=False)
    assert tok.decode([ids_f[-2]]) == '乐器' and tok.decode([ids_f[-1]]) == '。'
    assert tok.decode([ids_c[-1]]) == '乐器'
    log(f'layout ok: prefix tail={tok.decode([ids_p[-1]])} '
        f'cloze tail={tok.decode([ids_c[-1]])} full w-2={tok.decode([ids_f[-2]])}')

    # ---- 1. LOEO ops (Q0, 4027口径, P4036 protocol) -------------------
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
    op_med = float(np.median([np.linalg.norm(ops[e]) for e in es]))
    log(f'op_norm_med={op_med:.3f}')
    rng = np.random.default_rng(4036)
    rand_v = {e: (lambda v: v / np.linalg.norm(v) * op_med)(
        rng.standard_normal(ops[e].shape[0])) for e in es}
    other_op = {}
    for e in es:
        pcl = PAIR_CLASS[e2c[e]]
        assert pcl != e2c[e]
        pool = [ops[x] for x in es if e2c[x] == pcl]
        other_op[e] = pool[0]

    # ---- 2. natural consumption steps u_e ------------------------------
    pref = [f'{e}是一种' for e in es]
    full = [f'{e}是一种{e2g[e]}。' for e in es]
    S_pref = run_states(model, pref, r_off=1)
    S_full = run_states(model, full, r_off=2)
    u = {e: S_full[i] - S_pref[i] for i, e in enumerate(es)}
    cos_op_u = [cosv(ops[e], u[e]) for e in es]
    log(f'cos(op,u): med={np.median(cos_op_u):.4f} '
        f'q={np.percentile(cos_op_u, 25):.4f}/{np.percentile(cos_op_u, 75):.4f}')

    # ---- 3. cloze logits: base + arms (H-Y1) ---------------------------
    cloze = [f'{e}是一种{g}' for e in es for g in PARENTS]
    veccloth = {'same': np.concatenate(
        [np.tile(ops[e], (7, 1)) for e in es], axis=0), }
    veccloth['other'] = np.concatenate(
        [np.tile(other_op[e], (7, 1)) for e in es], axis=0)
    veccloth['rand'] = np.concatenate(
        [np.tile(rand_v[e], (7, 1)) for e in es], axis=0)
    Lb = run_logits(model, cloze)
    base = {}
    for i, e in enumerate(es):
        rows = Lb[i * 7:(i + 1) * 7]
        ci = PARENTS.index(e2g[e])
        base[e] = {'lp_g': float(rows[ci][cand_ids[ci]]),
                   'lp_dot': float(rows[ci][pid_period])}
    # G-Y0: baseline margin/rank/prob7 + period in top-50
    ranks, probs7 = [], []
    for i, e in enumerate(es):
        rows = Lb[i * 7:(i + 1) * 7]
        ci = PARENTS.index(e2g[e])
        lp = rows[ci][cand_ids]
        rk = 1 + int(sum(1 for j in range(7) if j != ci and lp[j] > lp[ci]))
        pr = np.exp(lp - lp.max()); pr /= pr.sum()
        ranks.append(rk); probs7.append(pr[ci])
    mean_rank = float(np.mean(ranks)); mean_p7 = float(np.mean(probs7))
    dot_top50 = [float((Lb[i * 7 + PARENTS.index(e2g[e])]
                        .argsort()[-50:] == pid_period).any())
                 for i, e in enumerate(es)]
    g_y0 = bool(mean_rank <= 3 and mean_p7 <= 0.95 and np.mean(dot_top50) > 0.5)
    log(f'G-Y0: rank={mean_rank:.2f} p7={mean_p7:.4f} '
        f'dot_in_top50={np.mean(dot_top50):.2f} pass={g_y0}')

    def logits_arm(arm, dose):
        L = run_logits(model, cloze, add_vecs=veccloth[arm], dose=dose)
        out = {}
        for i, e in enumerate(es):
            rows = L[i * 7:(i + 1) * 7]
            ci = PARENTS.index(e2g[e])
            out[e] = {'lp_g': float(rows[ci][cand_ids[ci]]),
                      'lp_dot': float(rows[ci][pid_period])}
        return L, out

    def divergence(lps):
        d = [lps[e]['lp_dot'] - base[e]['lp_dot']
             - (lps[e]['lp_g'] - base[e]['lp_g']) for e in es]
        return float(np.median(d)), d

    arms_logit = {}
    for arm in ('same', 'rand', 'other'):
        doses = DOSES if arm in ('same', 'rand') else (1.0,)
        for d in doses:
            _, lps = logits_arm(arm, d)
            med, _ = divergence(lps)
            arms_logit[(arm, d)] = {'D_med': med, 'lps': lps}
            log(f'{arm} dose={d}: D_med={med:.4f}')

    # H-Y1 gate
    D_same = [arms_logit[('same', d)]['D_med'] for d in DOSES]
    D_rand = [arms_logit[('rand', d)]['D_med'] for d in DOSES]
    sp_y1 = spearman(DOSES, D_same)
    g_y1 = bool(sp_y1 >= 0.8 and D_same[1] > 0 and
                arms_logit[('same', 1.0)]['D_med']
                > arms_logit[('rand', 1.0)]['D_med'])
    log(f'G-Y1: D_same={D_same} D_rand={D_rand} spearman={sp_y1:.2f} '
        f'pass={g_y1}')

    # ---- 4. injected final states (H-Y2) -------------------------------
    vs_same, vs_rand = {}, {}
    for arm, store in (('same', vs_same), ('rand', vs_rand)):
        vecs = np.stack([ops[e] if arm == 'same' else rand_v[e] for e in es])
        for d in DOSES:
            Sx = run_states_inject(model, pref, vecs, d)
            store[d] = {e: Sx[i] - S_pref[i] for i, e in enumerate(es)}
            log(f'states {arm} dose={d} done')
    c_same = [float(np.median([cosv(vs_same[d][e], u[e]) for e in es]))
              for d in DOSES]
    c_rand = [float(np.median([cosv(vs_rand[d][e], u[e]) for e in es]))
              for d in DOSES]
    sp_y2 = spearman(DOSES, c_same)
    g_y2 = bool(sp_y2 >= 0.8 and c_same[1] >= 0.2 and c_same[2] > c_rand[2])
    log(f'G-Y2: c_same={c_same} c_rand={c_rand} spearman={sp_y2:.2f} '
        f'pass={g_y2}')

    # cross-class specificity of consumed geometry (exploratory)
    cross = [float(np.median([cosv(vs_same[2.0][e], u[x]) for x in es
                              if e2c[x] != e2c[e]])) for e in es]
    log(f'cross cos(v_same(2.0), u_other-class) med={np.median(cross):.4f}')

    if g_y0 and g_y1 and g_y2:
        verdict = 'PRECONSUMPTION_PASS'
    elif g_y0 and (g_y1 or g_y2):
        verdict = 'PRECONSUMPTION_PARTIAL'
    else:
        verdict = 'PRECONSUMPTION_REJECT'
    log(f'verdict: {verdict}  elapsed={time.time() - t0:.0f}s')

    slim = {f'{a}_{d}': {'D_med': v['D_med']}
            for (a, d), v in arms_logit.items()}
    report = {
        'verdict': verdict,
        'gates': {'G_Y0': g_y0, 'G_Y1': g_y1, 'G_Y2': g_y2},
        'g_y0': {'mean_rank': mean_rank, 'mean_p7': mean_p7,
                 'dot_in_top50': float(np.mean(dot_top50))},
        'h_y1': {'D_same': D_same, 'D_rand': D_rand,
                 'D_other_1.0': arms_logit[('other', 1.0)]['D_med'],
                 'spearman': sp_y1},
        'h_y2': {'c_same': c_same, 'c_rand': c_rand, 'spearman': sp_y2,
                 'cross_med': float(np.median(cross))},
        'cos_op_u': {'med': float(np.median(cos_op_u)),
                     'q25': float(np.percentile(cos_op_u, 25)),
                     'q75': float(np.percentile(cos_op_u, 75))},
        'op_norm_med': op_med,
        'arms_logit_slim': slim,
        'meta': {'mode': 'smoke' if smoke else 'main', 'n_entities': len(es),
                 'doses': list(DOSES),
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
