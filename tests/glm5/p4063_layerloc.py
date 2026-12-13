"""P4063 enablement layer localization: per-layer axis ablation
behavioral damage profile (glm4-9b, light GPU).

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
RES = ROOT / 'tests/glm5/result/p4063_layerloc'

N_LAYERS = 40
BATCH = 72
PARENTS = ['服装', '家电', '乐器', '水果', '鱼类', '食品', '饮料']
ABL_LAYERS = (20, 24, 26, 28, 30, 32, 34, 36)
DOSE = 0.5
SEED = 4063


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def cloze_margins(L, es, e2g, cand_ids):
    n = len(es)
    rows = L.shape[0]
    assert rows == n * 7, (rows, n)
    mx = L.max(axis=1, keepdims=True)
    lse = np.log(np.exp(L - mx).sum(axis=1)) + mx[:, 0]
    lp_all = L[np.arange(rows), np.tile(cand_ids, n)] - lse
    margins = []
    for i in range(n):
        lp7 = lp_all[i * 7:(i + 1) * 7]
        ci = PARENTS.index(e2g[es[i]])
        others = np.concatenate([lp7[:ci], lp7[ci + 1:]])
        margins.append(float(lp7[ci] - (np.log(np.exp(others
                        - others.max()).sum()) + others.max())))
    return margins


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


def run_blocks_tail(model, xb, ids, pos, mask, width, abl_l):
    nn = ids.shape[0]
    ang = model.rope(xb, pos)
    for b in range(abl_l, N_LAYERS):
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


def run_logits_ablate(model, prompts, mode, dirv, dose, abl_l,
                      col_off=1):
    """mode: none | axis | perp | rand at layer abl_l."""
    out = []
    for st, ids, vb, pos, mask, width in _batches(model, prompts):
        r = width - 1 - col_off
        assert bool(vb[:, r].all()), f'col {r} not all content'
        xb = forward_blocks(model, ids, pos, mask, width, abl_l)
        if mode != 'none' and dose > 0:
            ut = torch.from_numpy(np.ascontiguousarray(
                np.asarray(dirv, dtype=np.float32))).to(xb.device)
            h = xb[range(ids.shape[0]), r].float()
            uc = h @ ut
            if mode == 'axis' or mode == 'rand':
                h2 = h - dose * uc[:, None] * ut[None, :]
            elif mode == 'perp':
                h2 = h - dose * (h - uc[:, None] * ut[None, :])
            else:
                raise ValueError(mode)
            xb[range(ids.shape[0]), r] = h2.to(xb.dtype)
        xb = run_blocks_tail(model, xb, ids, pos, mask, width, abl_l)
        lg = model.logits(xb[:, r]).float().detach().cpu().numpy()
        assert np.isfinite(lg).all(), 'logits not finite'
        out.append(lg)
        log(f'packet {len(out)} ({ids.shape[0]}) {mode} L={abl_l}')
    return np.concatenate(out, axis=0)


def load_axis_at(L):
    """4030 源类级 op 矩阵 SVD + 4048 符号规范化（该层轴）。"""
    mat30 = json.loads((SRC30 / 'materials.json').read_text(
        encoding='utf-8'))
    c2g = mat30['c2g']
    classes = sorted(c2g)
    keys30 = sorted(mat30['sentences'].keys())
    st30 = np.load(SRC30 / 'states_new39.npy', mmap_mode='r')
    i30 = {k: i for i, k in enumerate(keys30)}
    h30 = np.asarray(st30[L], dtype=np.float64)
    M = np.stack([h30[i30[f'CISA|{c}|{c2g[c]}']]
                  - h30[i30[f'CBASE|{c}|{c}']] for c in classes])
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    a = Vt[0].astype(np.float64)
    if float(a @ M.mean(axis=0)) < 0:
        a = -a
    return a


def run_main():
    t0 = time.time()
    log('main begin (glm4-9b)')
    m20 = json.loads((SRC20 / 'materials.json').read_text(
        encoding='utf-8'))
    e2c = {p['e']: p['c'] for p in m20['pairs']}
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2c)
    from kv_bf_glm9 import Engine
    model = Engine()
    tok = model.tok
    cand_ids = [tok.encode(g, add_special_tokens=False)[0]
                for g in PARENTS]
    assert len(set(cand_ids)) == 7
    cloze_prompts = [f'{e}是一种{g}' for e in es for g in PARENTS]
    rng = np.random.default_rng(SEED)

    L0 = run_logits_ablate(model, cloze_prompts, 'none', None, 0.0, 34)
    mb = cloze_margins(L0, es, e2g, cand_ids)
    log(f'A0 margin mean={np.mean(mb):.4f}')

    res = {'meta': {'phase': 4063, 'dose': DOSE,
                    'abl_layers': list(ABL_LAYERS),
                    'n_prompts': len(cloze_prompts)},
           'margins_A0_mean': float(np.mean(mb))}
    profile = {}
    for L in ABL_LAYERS:
        u = load_axis_at(L)
        La = run_logits_ablate(model, cloze_prompts, 'axis', u, DOSE, L)
        ma = cloze_margins(La, es, e2g, cand_ids)
        profile[f'axis@{L}'] = float(np.mean(
            [ma[i] - mb[i] for i in range(len(es))]))
        Lp = run_logits_ablate(model, cloze_prompts, 'perp', u, DOSE, L)
        mp = cloze_margins(Lp, es, e2g, cand_ids)
        profile[f'perp@{L}'] = float(np.mean(
            [mp[i] - mb[i] for i in range(len(es))]))
        log(f'L{L}: axis dm={profile[f"axis@{L}"]:.4f} '
            f'perp dm={profile[f"perp@{L}"]:.4f}')
    for L in (30, 34):
        u = load_axis_at(L)
        vr = rng.standard_normal(u.shape[0])
        vr -= u * (vr @ u)
        vr /= np.linalg.norm(vr)
        Lr = run_logits_ablate(model, cloze_prompts, 'rand', vr, DOSE, L)
        mr = cloze_margins(Lr, es, e2g, cand_ids)
        profile[f'rand@{L}'] = float(np.mean(
            [mr[i] - mb[i] for i in range(len(es))]))
        log(f'L{L}: rand dm={profile[f"rand@{L}"]:.4f}')
    res['profile'] = {k: round(v, 4) for k, v in profile.items()}

    # gates
    ax_dm = {L: profile[f'axis@{L}'] for L in ABL_LAYERS}
    dmg = [L for L in ABL_LAYERS if ax_dm[L] <= -0.10]
    # G-L1: band across >= 2 adjacent sampled layers
    g_l1 = False
    for i in range(len(ABL_LAYERS) - 1):
        if (ax_dm[ABL_LAYERS[i]] <= -0.10
                and ax_dm[ABL_LAYERS[i + 1]] <= -0.10):
            g_l1 = True
    deep = [L for L in dmg if L >= 32]
    shallow = [L for L in dmg if L <= 28]
    g_l2 = bool(deep) and not shallow
    pp = [profile[f'perp@{L}'] for L in ABL_LAYERS]
    g_l3 = all(v > -0.10 for v in pp)
    if g_l1 and g_l2 and g_l3:
        verdict = 'ENABLE_BAND'
    elif dmg:
        verdict = 'ENABLE_LOCAL'
    else:
        verdict = 'ENABLE_NONE'
    res['gates'] = {'G-L1_band': g_l1, 'G-L2_deepfront': g_l2,
                    'G-L3_perpspecific': g_l3}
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
    e2g = {p['e']: p['g'] for p in m20['pairs']}
    es = sorted(e2c)[:8]
    from kv_bf_glm9 import Engine
    model = Engine()
    tok = model.tok
    cand_ids = [tok.encode(g, add_special_tokens=False)[0]
                for g in PARENTS]
    prompts = [f'{e}是一种{g}' for e in es for g in PARENTS]
    u = load_axis_at(34)
    L0 = run_logits_ablate(model, prompts, 'none', None, 0.0, 34)
    mb = cloze_margins(L0, es, e2g, cand_ids)
    log(f'A0 smoke mean={np.mean(mb):.4f}')
    La = run_logits_ablate(model, prompts, 'axis', u, DOSE, 34)
    ma = cloze_margins(La, es, e2g, cand_ids)
    dm_sm = np.mean([ma[i] - mb[i] for i in range(len(es))])
    log(f'axis@34 smoke dm={dm_sm:.4f}')
    log(f'smoke done elapsed={time.time() - t0:.0f}s')


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(SEED)
    H = 64
    u = rng.standard_normal(H)
    u /= np.linalg.norm(u)
    # trap1: ablation algebra for 3 modes
    h = rng.standard_normal(H)
    uc = h @ u
    h_axis = h - 0.5 * uc * u
    assert abs(h_axis @ u - 0.5 * uc) < 1e-10, 'trap1 axis'
    h_perp = h - 0.5 * (h - uc * u)
    assert abs(h_perp @ u - uc) < 1e-10, 'trap1 perp keeps axis'
    g = rng.standard_normal(H)
    g /= np.linalg.norm(g)
    h_rand = h - 0.5 * (h @ g) * g
    assert abs(h_rand @ g - 0.5 * (h @ g)) < 1e-10, \
        'trap1 rand halves own component'
    log('trap1 ablation algebra PASS')

    # trap2: cloze_margins manual (4060 trap3 same)
    es_f = ['夹克']
    e2g_f = {'夹克': '服装'}
    fake = rng.standard_normal((7, 200))
    ci = PARENTS.index('服装')
    fake[ci] += 3.0
    m = cloze_margins(fake, es_f, e2g_f, list(range(7)))
    mx = fake.max(axis=1, keepdims=True)
    lse = np.log(np.exp(fake - mx).sum(axis=1)) + mx[:, 0]
    lp_all = fake[np.arange(7), np.arange(7)] - lse
    others = np.concatenate([lp_all[:ci], lp_all[ci + 1:]])
    lse_o = np.log(np.exp(others - others.max()).sum()) + others.max()
    assert abs(m[0] - (lp_all[ci] - lse_o)) < 1e-9, 'trap2 margins'
    log('trap2 cloze_margins manual PASS')

    # trap3: L35 axis identity vs 4048 frozen report top1
    u35 = load_axis_at(35)
    from transformers import AutoTokenizer
    from safetensors.torch import safe_open
    gdir = ROOT / 'models/hf/glm4-9b-chat-hf'
    idx = json.loads((gdir / 'model.safetensors.index.json').read_text(
        encoding='utf-8'))
    with safe_open(str(gdir / idx['weight_map']['lm_head.weight']),
                   framework='pt') as f:
        Wg = f.get_tensor('lm_head.weight')
    lg35 = Wg.float().numpy() @ np.asarray(u35, dtype=np.float32)
    tokg = AutoTokenizer.from_pretrained(str(gdir), local_files_only=True,
                                         trust_remote_code=True)
    top1 = tokg.decode([int(np.argmax(lg35))]).strip()
    ref = json.loads((ROOT / 'tests/glm5/result/p4048_readout/'
                      'report_main.json').read_text(
                          encoding='utf-8'))['top50_deep_L35_pos'][0][1]
    assert top1 == ref, f'trap3 top1 {top1!r} vs 4048 {ref!r}'
    log(f'trap3 axis identity PASS (top1={top1!r})')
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
