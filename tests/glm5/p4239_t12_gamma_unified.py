# -*- coding: utf-8 -*-
"""P4239: T12 gamma unified retest — 4 engines x {out-of-band pos0, in-band
pos1+BOS} x KO dose grid under ONE caliber (NEUTRAL 32 sents, scan max 12
layers, value-order top32, gamma = d(KO16)).
Closes THEOREM_INVENTORY v1.5 T12 (the only OPEN item).
Prereg: tests/glm5/result/p4239_t12_gamma_unified/PREREG_v1.md
Protocol ported verbatim from p3969 (out) / p3972 (in); engine-adaptive MLP
step (standard vs gemma sandwich).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(ROOT / 'tests' / 'gpt5'), str(ROOT / 'tests' / 'glm5')]
from p3954_s3_bias_register import NEUTRAL                        # noqa: E402
import p6x_mlp_carrier as p6x                                     # noqa: E402

OUT = ROOT / 'tests' / 'glm5' / 'result' / 'p4239_t12_gamma_unified'
SCAN_MAX = 12
SEED_Q2 = 39691                   # exact P3969 path
SEED_BASE = 42390
G_P1_MEAS = 5.0                   # in-band family measurability ratio
# machinery anchors (PREREG G-U1/G-U2)
ANCH = dict(qwen2_out_gamma=0.0020, qwen2_out_rand=-0.0040,
            gemma_in_gamma=-0.6799, gemma_pos1_top1=9054.0)
TOL_U1 = 0.01
TOL_U2_GAMMA = 0.05
TOL_U2_SCAN = 0.05
G_RAND = 0.02
G_R17 = 0.05
# spectrum gates (PREREG G-S1/G-S2/G-S3)
S1 = dict(glm=(-np.inf, -0.05), qwen2=(-0.03, 0.03), qwen3=(0.05, np.inf),
          gemma=(0.05, np.inf))
S2_MAX = -0.3

MODELS = [
    ('glm', 'kv_bf_glm9', 'GLM4-9B'),
    ('qwen2', 'kv_bf_qwen2_7b', 'Qwen2-7B'),
    ('qwen3', 'kv_bf_qwen14', 'Qwen3-14B'),
    ('gemma', 'kv_bf_gemma3', 'gemma-3-4b-it'),
]

T0 = 0.0


def log(msg):
    print(f'[{time.time() - T0:7.0f}s] {msg}', flush=True)


def fwd_step(model, b, xb, ang, mask, ko_layer=None, ko_idx=None):
    """Engine-adaptive one-layer step. Returns (xb_new, hh)."""
    t = model.t
    with model.block(b) as layer:
        q, k, v = model.qkv(layer, xb, ang)
        z = model.attention(layer, q, k, v, mask)
        z = z.reshape(xb.shape[0], xb.shape[1], -1)
        if hasattr(layer, 'pre_feedforward_layernorm'):      # gemma sandwich
            a = layer.post_attention_layernorm(layer.self_attn.o_proj(z))
            pp = xb + a
            h = layer.pre_feedforward_layernorm(pp)
            hh = model.mlp_hidden(layer, h)
            if b == ko_layer and ko_idx is not None:
                hh = hh.clone()
                idx = t.as_tensor(np.asarray(ko_idx), device=hh.device)
                hh[:, :, idx] = 0
            xb = pp + layer.post_feedforward_layernorm(
                layer.mlp.down_proj(hh))
        else:                                                # standard flow
            pp = xb + layer.self_attn.o_proj(z)
            h = layer.post_attention_layernorm(pp)
            hh = model.mlp_hidden(layer, h)
            if b == ko_layer and ko_idx is not None:
                hh = hh.clone()
                idx = t.as_tensor(np.asarray(ko_idx), device=hh.device)
                hh[:, :, idx] = 0
            xb = pp + layer.mlp.down_proj(hh)
    return xb, hh


def batch_prep(model, seqs, bos=False):
    t = model.t
    if bos:
        b_id = model.tok.bos_token_id
        if b_id is None:
            b_id = model.tok.eos_token_id
        enc = [[b_id] + model.tok.encode(s, add_special_tokens=False)
               for s in seqs]
    else:
        enc = [model.tok.encode(s, add_special_tokens=False) for s in seqs]
    width = ((max(len(x) for x in enc) + 7) // 8) * 8
    n = len(enc)
    ids = t.full((n, width), model.tok.pad_token_id, dtype=t.long,
                 device='cuda')
    vb = t.zeros((n, width), dtype=t.bool, device='cuda')
    for i, x in enumerate(enc):
        ids[i, -len(x):] = t.tensor(x, device='cuda')
        vb[i, -len(x):] = True
    pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
    tgt_pos = 1 if bos else 0
    sel = ((pos == tgt_pos) & vb)
    assert int(sel.sum()) == n
    sr, sc = sel.nonzero(as_tuple=True)
    mask = vb[:, None, None, :] & t.ones(
        width, width, dtype=t.bool, device='cuda').tril()
    return ids, vb, pos, mask, sr, sc


def scan_family(model, seqs, bos, max_layer=SCAN_MAX):
    """Per-layer mean HH at target pos. dict layer -> (inter,) f32."""
    t = model.t
    ids, vb, pos, mask, sr, sc = batch_prep(model, seqs, bos)
    acc = {b: None for b in range(max_layer)}
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        for b in range(max_layer):
            xb, hh = fwd_step(model, b, xb, ang, mask)
            acc[b] = hh[sr, sc].detach().cpu().float().numpy().mean(0)
    return acc


def loss_ko(model, prompts, bos, ko_layer=None, ko_idx=None, batch=None):
    """CE protocol (p3955/p3966 structure) at target conditioning."""
    t = model.t
    ids, vb, pos, mask, _, _ = batch_prep(model, prompts, bos)
    n = len(prompts)
    B = batch or p6x.BATCH
    tot_tok, tot_ce = 0, 0.0
    with t.no_grad():
        for st in range(0, n, B):
            sl = slice(st, min(st + B, n))
            nn = sl.stop - sl.start
            xi = ids[sl]
            xvb = vb[sl]
            xpos = pos[sl]
            xmask = mask[sl]
            xb = model.decoder.embed_tokens(xi).cuda()
            ang = model.rope(xb, xpos)
            for b in range(len(model.layers)):
                kl = ko_layer if b == ko_layer else None
                xb, _ = fwd_step(model, b, xb, ang, xmask,
                                 ko_layer=kl, ko_idx=ko_idx)
            lg = model.logits(xb).float()
            sh = xvb[:, 1:] & xvb[:, :-1]
            tgt = xi[:, 1:]
            ce = t.nn.functional.cross_entropy(
                lg[:, :-1].reshape(-1, lg.shape[-1]), tgt.reshape(-1),
                reduction='none').reshape(nn, xi.shape[1] - 1)
            ce = ce * sh.float()
            row_tok = sh.sum(-1)
            tot_tok += int(row_tok.sum())
            tot_ce += float(ce.sum())
    return round(tot_ce / max(tot_tok, 1), 4)


def run_model(tag, mod_name, seed, smoke=False):
    t = time.time
    mod = __import__(mod_name)
    m = mod.Engine()
    try:
        for attr in ('t', 'tok', 'layers', 'inter'):
            assert hasattr(m, attr), f'{mod_name} missing {attr}'
        log(f'{tag}: engine ok layers={len(m.layers)} inter={m.inter}')
        neutral = NEUTRAL[:6] if smoke else NEUTRAL
        out = {}
        cell = {}
        for cond, bos in (('out', False), ('in', True)):
            scan = scan_family(m, neutral, bos)
            stats = {}
            for b, v in scan.items():
                order = np.argsort(v)[::-1]
                rest = np.delete(v, order[0])
                stats[b] = (float(v[order[0]]), float(np.median(rest)))
            L = max(stats, key=lambda b: stats[b][0])
            top1, rest_med = stats[L]
            top32 = [int(x) for x in np.argsort(scan[L])[::-1][:32]]
            ratio = top1 / max(abs(rest_med), 1e-6)
            rng2 = np.random.default_rng(seed + 2)
            rand16 = [int(x) for x in rng2.choice(m.inter, 16,
                                                  replace=False)]
            arms = [('NAT', None)]
            for kk in (1, 2, 4, 8, 16, 32):
                arms.append((f'KO{kk}', top32[:kk]))
            arms.append(('KO16RAND', rand16))
            arms.append(('R17_32', top32[16:32]))
            losses = {}
            for aname, kidx in arms:
                losses[aname] = loss_ko(m, neutral, bos,
                                        ko_layer=int(L), ko_idx=kidx)
            nat = losses['NAT']
            d = {a: round(losses[a] - nat, 4) for a, _ in arms if a != 'NAT'}
            measurable = bool(ratio >= G_P1_MEAS)
            cell[cond] = dict(Lstar=int(L), top1=round(top1, 1),
                              rest_med=round(rest_med, 3),
                              ratio=round(ratio, 1), top16=top32[:16],
                              nat_loss=nat, d=d, measurable=measurable)
            log(f'{tag}/{cond}: L*={L} top1={top1:.1f} ratio={ratio:.1f} '
                f'meas={measurable} gamma={d["KO16"]}')
        out[tag] = cell
        return out
    finally:
        m.close()
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()


def verdict(res, smoke):
    if smoke:
        return 'SMOKE-SKIP', []
    fails = []
    q2 = res['qwen2']['out']
    gm_in = res['gemma']['in']
    # G-U1 qwen2 out-of-band value anchor (same code path as P3969)
    if not abs(q2['d']['KO16'] - ANCH['qwen2_out_gamma']) <= TOL_U1:
        fails.append('G-U1-gamma')
    if not abs(q2['d']['KO16RAND'] - ANCH['qwen2_out_rand']) <= TOL_U1:
        fails.append('G-U1-rand')
    # G-U2 gemma in-band double anchor
    dev = abs(gm_in['top1'] - ANCH['gemma_pos1_top1']) / ANCH['gemma_pos1_top1']
    if not dev < TOL_U2_SCAN:
        fails.append('G-U2-scan')
    if not abs(gm_in['d']['KO16'] - ANCH['gemma_in_gamma']) <= TOL_U2_GAMMA:
        fails.append('G-U2-gamma')
    # G-U3 random cleanliness all 8 cells
    bad_rand = []
    for mk, _, _ in MODELS:
        cell = res[mk]
        for cond, c in cell.items():
            if abs(c['d']['KO16RAND']) >= G_RAND:
                bad_rand.append(f'{mk}/{cond}/rand')
            if abs(c['d']['R17_32']) >= G_R17:
                bad_rand.append(f'{mk}/{cond}/r17')
    if bad_rand:
        fails.append('G-U3:' + ';'.join(bad_rand))
    if any(f.startswith(('G-U1', 'G-U2', 'G-U3')) for f in fails):
        return 'REPLICATION_BREAK', fails
    # G-S1 out-of-band spectrum separation
    gs1_ok = True
    for mk, (lo, hi) in S1.items():
        g = res[mk]['out']['d']['KO16']
        if not (lo <= g <= hi):
            gs1_ok = False
    if not gs1_ok:
        fails.append('G-S1')
    # G-S2 gemma in-band deep compensation
    if not gm_in['d']['KO16'] < S2_MAX:
        fails.append('G-S2')
    # G-S3 sign robustness for measurable cells
    flips = []
    for mk in ('glm', 'qwen2', 'qwen3'):
        co, ci = res[mk]['out'], res[mk]['in']
        if not ci['measurable']:
            continue
        if np.sign(co['d']['KO16']) != np.sign(ci['d']['KO16']):
            flips.append(mk)
    if flips:
        fails.append('G-S3:' + ','.join(flips))
    if not [f for f in fails if f.startswith(('G-S1', 'G-S2', 'G-S3'))]:
        return 'SEPARATION_CONDITIONING_ROBUST', fails
    if not any(f.startswith('G-S1') for f in fails):
        return 'CONDITIONING_SPLIT', fails
    return 'SPECTRUM_NOT_ROBUST', fails


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(t_start=time.strftime('%Y-%m-%d %H:%M:%S'), smoke=smoke,
               frozen=dict(scan_max=SCAN_MAX, seed_q2=SEED_Q2,
                           seed_base=SEED_BASE, anchors=ANCH,
                           gates=dict(TOL_U1=TOL_U1,
                                      TOL_U2_GAMMA=TOL_U2_GAMMA,
                                      TOL_U2_SCAN=TOL_U2_SCAN,
                                      G_RAND=G_RAND, G_R17=G_R17,
                                      S1=S1, S2_MAX=S2_MAX)))
    for tag, mod_name, _ in MODELS:
        seed = SEED_Q2 if tag == 'qwen2' else SEED_BASE
        res.update(run_model(tag, mod_name, seed, smoke))
        log(f'{tag} done ({time.time() - T0:.0f}s)')
    v, fails = verdict(res, smoke)
    res['verdict'] = v
    res['failed_gates'] = fails
    res['wall_min'] = round((time.time() - T0) / 60, 1)
    res['t_end'] = time.strftime('%Y-%m-%d %H:%M:%S')
    name = 'smoke_report.json' if smoke else 'report.json'
    (OUT / name).write_text(json.dumps(res, ensure_ascii=False, indent=1),
                            encoding='utf-8')
    log(f'done: {v} failed={fails} wall={res["wall_min"]}min')
    return res


def selftest():
    # 1. adaptive branch detection
    class StdLayer:
        pass

    class GemLayer:
        pre_feedforward_layernorm = object()
        post_feedforward_layernorm = object()

    assert not hasattr(StdLayer(), 'pre_feedforward_layernorm')
    assert hasattr(GemLayer(), 'pre_feedforward_layernorm')
    # 2. anchor values match frozen history
    assert abs(ANCH['qwen2_out_gamma'] - 0.0020) < 1e-12
    assert abs(ANCH['gemma_in_gamma'] - (-0.6799)) < 1e-12
    assert ANCH['gemma_pos1_top1'] == 9054.0
    # 3. S1 window sanity: glm negative-only, qwen3 positive-only
    assert S1['glm'][1] < 0 and S1['qwen3'][0] > 0
    assert S1['qwen2'][0] < 0 < S1['qwen2'][1]
    # 4. verdict tree logic
    res_ok = {mk: {'out': {'d': {'KO16': v, 'KO16RAND': 0.0,
                                 'R17_32': 0.0}, 'measurable': True,
                           'top1': 9054.0 if mk == 'gemma' else 500.0},
                   'in': {'d': {'KO16': v * 0.5, 'KO16RAND': 0.0,
                                'R17_32': 0.0}, 'measurable': True,
                          'top1': 9054.0 if mk == 'gemma' else 500.0}}
              for mk, v in (('glm', -0.1), ('qwen2', 0.002),
                            ('qwen3', 0.14), ('gemma', 0.21))}
    res_ok['gemma']['in']['d']['KO16'] = -0.68
    res_ok['gemma']['out']['top1'] = 11.0
    v, f = verdict(res_ok, False)
    assert v == 'SEPARATION_CONDITIONING_ROBUST', (v, f)
    res_flip = json.loads(json.dumps(res_ok))
    res_flip['qwen3']['in']['d']['KO16'] = -0.2
    v2, _ = verdict(res_flip, False)
    assert v2 == 'CONDITIONING_SPLIT'
    res_bad = json.loads(json.dumps(res_ok))
    res_bad['qwen3']['out']['d']['KO16'] = -0.5
    v3, _ = verdict(res_bad, False)
    assert v3 == 'SPECTRUM_NOT_ROBUST'
    res_bk = json.loads(json.dumps(res_ok))
    res_bk['qwen2']['out']['d']['KO16'] = 0.5
    v4, _ = verdict(res_bk, False)
    assert v4 == 'REPLICATION_BREAK'
    # 5. seed determinism
    r1 = list(np.random.default_rng(42392).choice(100, 4, replace=False))
    r2 = list(np.random.default_rng(42392).choice(100, 4, replace=False))
    assert r1 == r2
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
