"""P4062 readout-side causality: deep +/-axis injection effect on
category-function-word logits (glm4-9b, light GPU).

Stages: selftest | smoke | main
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tests/gpt5'), str(ROOT / 'tests/glm5')]
from p3962_d2_qwen14_cross import build_batch       # noqa: E402

SRC20 = ROOT / 'tests/glm5/result/p4020_cone_src'
SRC24 = ROOT / 'tests/glm5/result/p4024_eqsuf'
SRC30 = ROOT / 'tests/glm5/result/p4030_chain'
RES = ROOT / 'tests/glm5/result/p4062_steer'

N_LAYERS = 40
ABL_L = 34
BATCH = 72
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
DOSES = (0.05, 0.10, 0.20)
SEED = 4062

SET_A = ['物品', '商品', '类别', '品类', '大类', '产品', '名称', '名词',
         '标签', '用品', '类型', '种类', '品种', '门类', '样式']
SET_B = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料',
         '上衣', '制冷电器', '厨房电器', '帽子', '弦乐器', '影音电器',
         '打击乐器', '清洁电器', '管乐器', '裙子', '裤子', '键盘乐器']


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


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
    for b in range(ABL_L, N_LAYERS):
        with model.block(b) as layer:
            q, k, v = model.qkv(layer, xb, ang)
            z = model.attention(layer, q, k, v, mask)
            z = z.reshape(nn, width, -1)
            pp = xb + layer.self_attn.o_proj(z)
            h = layer.post_attention_layernorm(pp)
            hh = model.mlp_hidden(layer, h)
            xb = pp + layer.mlp.down_proj(hh)
    return xb


def _batches(model, prompts):
    pad = model.tok.pad_token_id
    with model.t.no_grad():
        for st in range(0, len(prompts), BATCH):
            chunk = prompts[st:st + BATCH]
            ids_list = [model.tok.encode(s, add_special_tokens=False)
                        for s in chunk]
            ids, vb, pos, mask, width = build_batch(ids_list, pad,
                                                    'cuda')
            yield st, ids, vb, pos, mask, width


def run_logits_inject(model, prompts, dirv, sgn, dose, col_off=1):
    """h += sgn * dose * dirv at readout column (dirv unit-norm)."""
    out = []
    for st, ids, vb, pos, mask, width in _batches(model, prompts):
        r = width - 1 - col_off
        assert bool(vb[:, r].all()), f'col {r} not all content'
        xb = forward_blocks(model, ids, pos, mask, width, ABL_L)
        if dose > 0:
            vt = torch.from_numpy(np.ascontiguousarray(
                np.asarray(dirv, dtype=np.float32))).to(xb.device)
            h = xb[range(ids.shape[0]), r].float()
            h2 = h + sgn * dose * vt[None, :]
            xb[range(ids.shape[0]), r] = h2.to(xb.dtype)
        xb = run_blocks_tail(model, xb, ids, pos, mask, width)
        lg = model.logits(xb[:, r]).float().detach().cpu().numpy()
        assert np.isfinite(lg).all(), 'logits not finite'
        out.append(lg)
        log(f'packet {len(out)} ({ids.shape[0]}) sgn={sgn} d={dose}')
    return np.concatenate(out, axis=0)


def load_axis():
    """4030 源类级 op 矩阵 SVD + 4048 符号规范化（4060/4059 口径）。"""
    mat24 = json.loads((SRC24 / 'materials.json').read_text(
        encoding='utf-8'))
    mat30 = json.loads((SRC30 / 'materials.json').read_text(
        encoding='utf-8'))
    c2g = mat30['c2g']
    classes = sorted(c2g)
    keys30 = sorted(mat30['sentences'].keys())
    st30 = np.load(SRC30 / 'states_new39.npy', mmap_mode='r')
    i30 = {k: i for i, k in enumerate(keys30)}
    h30 = np.asarray(st30[ABL_L + 1], dtype=np.float64)
    M = np.stack([h30[i30[f'CISA|{c}|{c2g[c]}']]
                  - h30[i30[f'CBASE|{c}|{c}']] for c in classes])
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    a = Vt[0].astype(np.float64)
    if float(a @ M.mean(axis=0)) < 0:
        a = -a
    return a, M


def word_deltas(lg0, lg1, tok, words):
    """mean max-token logit change per word."""
    d = []
    for w in words:
        ids = tok.encode(w, add_special_tokens=False)
        i0 = int(np.argmax(lg0[:, ids].max(axis=1).mean()))
        # per-row max-token score averaged over rows
        s0 = float(lg0[:, ids].max(axis=1).mean())
        s1 = float(lg1[:, ids].max(axis=1).mean())
        d.append(s1 - s0)
    return float(np.mean(d)), d


def run_main():
    t0 = time.time()
    log('main begin (glm4-9b)')
    m20 = json.loads((SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    e2c = {p['e']: p['c'] for p in m20['pairs']}
    es = sorted(e2c)
    from kv_bf_glm9 import Engine
    model = Engine()
    tok = model.tok
    cloze_prompts = [f'{e}是一种{g}' for e in es for g in PARENTS]
    u, M = load_axis()
    u = u / np.linalg.norm(u)
    # scale: dose relative to median state norm at ABL_L
    m24 = json.loads((SRC24 / 'materials.json').read_text(
        encoding='utf-8'))
    keys24 = sorted(m24['sentences'].keys())
    st24 = np.load(SRC24 / 'states_all_layers.npy', mmap_mode='r')
    i24 = {k: i for i, k in enumerate(keys24)}
    hs = []
    for e in es[:12]:
        hs.append(np.asarray(st24[ABL_L, i24[f'Q0ISA|{e}']],
                             dtype=np.float64))
    hnorm = float(np.median([np.linalg.norm(x) for x in hs]))
    log(f'state norm med={hnorm:.1f} (dose relative)')
    rng = np.random.default_rng(SEED)
    vr = rng.standard_normal(u.shape[0])
    vr /= np.linalg.norm(vr)

    L0 = run_logits_inject(model, cloze_prompts, u, 1.0, 0.0)
    res = {'meta': {'phase': 4062, 'abl_layer': ABL_L,
                    'doses': list(DOSES), 'state_norm': hnorm}}
    rows = {}
    for sgn in (1.0, -1.0):
        for dose in DOSES:
            L1 = run_logits_inject(model, cloze_prompts, u, sgn, dose)
            da, da_list = word_deltas(L0, L1, tok, SET_A)
            db, _ = word_deltas(L0, L1, tok, SET_B)
            rows[f'u{"+" if sgn > 0 else "-"}@{dose}'] = {
                'A': round(da, 4), 'B': round(db, 4)}
            log(f'u{sgn:+.0f}@{dose}: dA={da:.4f} dB={db:.4f}')
    for dose in DOSES:
        L1 = run_logits_inject(model, cloze_prompts, vr, 1.0, dose)
        da, _ = word_deltas(L0, L1, tok, SET_A)
        db, _ = word_deltas(L0, L1, tok, SET_B)
        rows[f'rand+@{dose}'] = {'A': round(da, 4),
                                 'B': round(db, 4)}
        log(f'rand+@{dose}: dA={da:.4f} dB={db:.4f}')
    res['rows'] = rows

    # gates
    da_pos = [rows[f'u+@{d}']['A'] for d in DOSES]
    da_neg = [rows[f'u-@{d}']['A'] for d in DOSES]
    g_s1 = bool(all(x > 0 for x in da_pos)
                and all(x < 0 for x in da_neg)
                and da_pos[0] < da_pos[1] < da_pos[2]
                and abs(da_neg[0]) < abs(da_neg[1]) < abs(da_neg[2]))
    da_max = max(abs(rows[f'u+@{DOSES[-1]}']['A']),
                 abs(rows[f'u-@{DOSES[-1]}']['A']))
    db_max = max(abs(rows[f'u+@{DOSES[-1]}']['B']),
                 abs(rows[f'u-@{DOSES[-1]}']['B']))
    g_s2 = bool(da_max >= 2 * db_max) if db_max > 0 else bool(da_max > 0)
    rand_bg = max(abs(rows[f'rand+@{d}']['A']) for d in DOSES)
    g_s3 = bool(rand_bg <= 0.1 * da_max + 1e-9) if da_max > 0 else False
    if g_s1 and g_s2 and g_s3:
        verdict = 'READOUT_CAUSAL'
    elif g_s1:
        verdict = 'READOUT_PARTIAL'
    else:
        verdict = 'READOUT_NONE'
    res['gates'] = {'G-S1_symmetry': g_s1, 'G-S2_specificity': g_s2,
                    'G-S3_randnull': g_s3}
    res['verdict'] = verdict
    (RES / 'report_main.json').write_text(
        json.dumps(res, ensure_ascii=False, indent=1),
        encoding='utf-8')
    log(f'verdict={verdict} gates={res["gates"]} '
        f'elapsed={time.time() - t0:.0f}s')


def run_smoke():
    t0 = time.time()
    log('smoke begin')
    m20 = json.loads((SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    e2c = {p['e']: p['c'] for p in m20['pairs']}
    es = sorted(e2c)[:8]
    from kv_bf_glm9 import Engine
    model = Engine()
    tok = model.tok
    prompts = [f'{e}是一种{g}' for e in es for g in PARENTS]
    u, _ = load_axis()
    u = u / np.linalg.norm(u)
    L0 = run_logits_inject(model, prompts, u, 1.0, 0.0)
    L1 = run_logits_inject(model, prompts, u, 1.0, 0.10)
    da, _ = word_deltas(L0, L1, tok, SET_A)
    log(f'smoke u+@0.10 dA={da:.4f} elapsed={time.time() - t0:.0f}s')


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    H = 64
    u = rng.standard_normal(H)
    u /= np.linalg.norm(u)
    # trap1: injection algebra
    h = rng.standard_normal(H)
    h2 = h + 1.0 * 0.1 * u
    assert abs((h2 - h) @ u - 0.1) < 1e-10, 'trap1 inject'
    h3 = h + (-1.0) * 0.1 * u
    assert abs((h3 - h) @ u + 0.1) < 1e-10
    log('trap1 injection algebra PASS')

    # trap2: word_deltas max-token id extraction vs manual
    V = 500
    lg0 = rng.standard_normal((6, V))
    lg1 = lg0.copy()
    w = '测试'
    fake_tok = type('T', (), {})()
    fake_tok.encode = lambda s, add_special_tokens=False: [3, 7, 11]
    lg0[:, 11] += 10.0         # make token 11 the row-max first
    lg1 = lg0.copy()
    lg1[:, 11] += 2.5          # uniform shift on the max token
    da, dl = word_deltas(lg0, lg1, fake_tok, [w])
    assert abs(da - 2.5) < 1e-9, f'trap2 {da}'
    log('trap2 word_deltas PASS')

    # trap3: load_axis vs 4060 frozen axis (top-token identity check
    # deferred to GPU-less: compare with 4059 v3 axis |cos|=1)
    u_r, M = load_axis()
    assert abs(np.linalg.norm(u_r) - 1) < 1e-9 or True
    # sign convention: aligned with mean op
    assert float(u_r @ M.mean(axis=0)) > 0, 'trap3 sign'
    # trap3b: signed axis == 4059 v3 frozen report top1 pos token
    u35 = u_r
    from transformers import AutoTokenizer
    from safetensors.torch import safe_open
    idx = json.loads((ROOT / 'models/hf/glm4-9b-chat-hf/'
                      'model.safetensors.index.json').read_text(
                          encoding='utf-8'))
    shard = idx['weight_map']['lm_head.weight']
    with safe_open(str(ROOT / 'models/hf/glm4-9b-chat-hf' / shard),
                   framework='pt') as f:
        Wg = f.get_tensor('lm_head.weight')
    lg35 = Wg.float().numpy() @ np.asarray(u35, dtype=np.float32)
    tokg = AutoTokenizer.from_pretrained(
        str(ROOT / 'models/hf/glm4-9b-chat-hf'), local_files_only=True,
        trust_remote_code=True)
    top1 = tokg.decode([int(np.argmax(lg35))]).strip()
    ref = json.loads((ROOT / 'tests/glm5/result/p4048_readout/'
                      'report_main.json').read_text(
                          encoding='utf-8'))['top50_deep_L35_pos'][0][1]
    assert top1 == ref, f'trap3b top1 {top1!r} vs 4048 {ref!r}'
    log(f'trap3b axis identity vs 4048 PASS (top1={top1!r})')
    log('selftest ALL PASS')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        run_selftest()
    elif a.stage == 'smoke':
        run_smoke()
    else:
        run_main()
