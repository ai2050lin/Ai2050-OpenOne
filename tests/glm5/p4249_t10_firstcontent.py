# -*- coding: utf-8 -*-
"""P4249: T10 cross-model first-content-position giant-discharge test.
Ports the P3971 dual-scan caliber (HH, MLP-intermediate) onto the kv_bf
4-engine framework (scan_family machine reused from p4239). Arms per model:
noBOS@pos0 / BOS@pos1 / BOS@pos0. Gates: G-A0 dev=0, G-MEAS ratio>=5,
G-ABS top1>=1000 (qwen3/gemma), G-ANCH gemma pos1 dev<5% vs 9054,
G-P3 scan2>=10x scan3 (follows first content, not absolute pos0),
G-NAT gemma BOS in-band (nat_in <= nat_out - 0.5).
Prereg: tests/glm5/result/p4249_t10_firstcontent/PREREG_v1.md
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
import p4239_t12_gamma_unified as P39                             # noqa: E402

OUT = ROOT / 'tests' / 'glm5' / 'result' / 'p4249_t10_firstcontent'
OUT.mkdir(parents=True, exist_ok=True)
SCAN_MAX = 12
SEED = 42490
G_MEAS = 5.0
G_ABS = 1000.0
TOL_ANCH = 0.05
ANCH_GEMMA_POS1 = 9054.0
G_P3 = 10.0
G_NAT = 0.5

MODELS = [
    ('glm', 'kv_bf_glm9'),
    ('qwen2', 'kv_bf_qwen2_7b'),
    ('qwen3', 'kv_bf_qwen14'),
    ('gemma', 'kv_bf_gemma3'),
]
JUDGED = ('qwen3', 'gemma')

T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:7.0f}s] {msg}', flush=True)


def batch_prep_tgt(model, seqs, bos, tgt):
    """batch_prep variant with explicit target content-position index."""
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
    sel = ((pos == tgt) & vb)
    assert int(sel.sum()) == n, (tgt, int(sel.sum()), n)
    sr, sc = sel.nonzero(as_tuple=True)
    mask = vb[:, None, None, :] & t.ones(
        width, width, dtype=t.bool, device='cuda').tril()
    return ids, vb, pos, mask, sr, sc


def scan_pos(model, seqs, bos, tgt, max_layer=SCAN_MAX):
    """Per-layer mean HH at content-position `tgt`. dict layer -> f32 vec."""
    t = model.t
    ids, vb, pos, mask, sr, sc = batch_prep_tgt(model, seqs, bos, tgt)
    acc = {b: None for b in range(max_layer)}
    with t.no_grad():
        xb = model.decoder.embed_tokens(ids).cuda()
        ang = model.rope(xb, pos)
        for b in range(max_layer):
            xb, hh = P39.fwd_step(model, b, xb, ang, mask)
            acc[b] = hh[sr, sc].detach().cpu().float().numpy().mean(0)
    return acc


def scan_stats(scan):
    stats = {}
    for b, v in scan.items():
        order = np.argsort(v)[::-1]
        rest = np.delete(v, order[0])
        stats[b] = (float(v[order[0]]), float(np.median(rest)))
    L = max(stats, key=lambda b: stats[b][0])
    top1, rest_med = stats[L]
    return dict(Lstar=int(L), top1=round(top1, 1),
                rest_med=round(rest_med, 3),
                ratio=round(top1 / max(abs(rest_med), 1e-6), 1))


def nat_loss(model, prompts, bos):
    return P39.loss_ko(model, prompts, bos, ko_layer=None, ko_idx=None)


def run_model(tag, mod_name, sents, smoke=False):
    mod = __import__(mod_name)
    m = mod.Engine()
    try:
        for attr in ('t', 'tok', 'layers', 'inter'):
            assert hasattr(m, attr), f'{mod_name} missing {attr}'
        log(f'{tag}: engine ok layers={len(m.layers)} inter={m.inter}')
        out = {'engine': mod_name, 'n_sents': len(sents)}
        # G-A0 determinism (6-sent subset, scan1 double-run)
        if not smoke:
            s1a = scan_pos(m, sents[:6], False, 0)
            s1b = scan_pos(m, sents[:6], False, 0)
            dev = max(float(np.max(np.abs(s1a[b] - s1b[b])))
                      for b in s1a)
            out['ga0_dev'] = dev
            assert dev == 0.0, f'G-A0 determinism dev={dev}'
        # three scan arms
        scans = {
            'noBOS_pos0': scan_stats(scan_pos(m, sents, False, 0)),
            'BOS_pos1': scan_stats(scan_pos(m, sents, True, 1)),
            'BOS_pos0': scan_stats(scan_pos(m, sents, True, 0)),
        }
        out['scans'] = scans
        # NAT loss both conditions (descriminative + G-NAT)
        out['nat_out'] = nat_loss(m, sents, False)
        out['nat_in'] = nat_loss(m, sents, True)
        log(f'{tag}: noBOS@p0 L={scans["noBOS_pos0"]["Lstar"]} '
            f'top1={scans["noBOS_pos0"]["top1"]} | '
            f'BOS@p1 top1={scans["BOS_pos1"]["top1"]} | '
            f'BOS@p0 top1={scans["BOS_pos0"]["top1"]} | '
            f'nat {out["nat_out"]}->{out["nat_in"]}')
        return out
    finally:
        m.close()
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()


def verdict_model(tag, d):
    """Per-model PRESENT/ABSENT/SHIFTED per PREREG; None = descriptive."""
    if tag not in JUDGED:
        return None, []
    s1, s2, s3 = (d['scans']['noBOS_pos0'], d['scans']['BOS_pos1'],
                  d['scans']['BOS_pos0'])
    fails = []
    meas1 = s1['ratio'] >= G_MEAS
    meas2 = s2['ratio'] >= G_MEAS
    if not meas1:
        fails.append('G-MEAS-noBOS')
    if not meas2:
        fails.append('G-MEAS-BOS')
    if not (s2['top1'] >= G_ABS):
        fails.append('G-ABS')
    if tag == 'gemma':
        dev = abs(s2['top1'] - ANCH_GEMMA_POS1) / ANCH_GEMMA_POS1
        if not dev < TOL_ANCH:
            fails.append(f'G-ANCH(dev={dev:.4f})')
        if not d['nat_in'] <= d['nat_out'] - G_NAT:
            fails.append('G-NAT')
    follows = s2['top1'] >= G_P3 * max(s3['top1'], 1e-6)
    if not follows:
        fails.append('G-P3')
    if not meas1:
        return 'ABSENT', fails
    if not (meas2 and follows):
        return 'SHIFTED', fails
    return 'PRESENT', fails


def verdict(res):
    per = {}
    all_fails = {}
    for tag in JUDGED:
        v, f = verdict_model(tag, res[tag])
        per[tag] = v
        if f:
            all_fails[tag] = f
    if all(v == 'PRESENT' for v in per.values()):
        name = 'T10_FIRSTCONTENT_CLOSED_PRESENT'
    elif any(v == 'ABSENT' for v in per.values()):
        name = 'T10_FIRSTCONTENT_' + '_'.join(
            f'{t.upper()}_{v}' for t, v in per.items())
    else:
        name = 'T10_FIRSTCONTENT_' + '_'.join(
            f'{t.upper()}_{v}' for t, v in per.items())
    return name, per, all_fails


def selftest():
    log('selftest: material + gate logic + json roundtrip')
    assert len(NEUTRAL) >= 32, f'NEUTRAL={len(NEUTRAL)}'
    # verdict branches on synthetic scan dicts
    def mk(top1, ratio):
        return dict(Lstar=5, top1=top1, rest_med=0.1, ratio=ratio)
    d = dict(scans={'noBOS_pos0': mk(9000, 50.0),
                    'BOS_pos1': mk(9054.0, 50.0),
                    'BOS_pos0': mk(6.6, 1.2)},
             nat_out=9.15, nat_in=5.11)
    v, f = verdict_model('gemma', d)
    assert v == 'PRESENT' and not f, (v, f)
    d2 = dict(d, scans=dict(d['scans'],
                            BOS_pos1=mk(6.0, 1.1)))
    v2, f2 = verdict_model('qwen3', d2)
    assert v2 == 'SHIFTED' and 'G-ABS' in f2, (v2, f2)
    d3 = dict(d, scans=dict(d['scans'], noBOS_pos0=mk(3.0, 1.0)))
    v3, _ = verdict_model('qwen3', d3)
    assert v3 == 'ABSENT', v3
    # numpy bool json
    json.dumps({'a': bool(np.bool_(True))})
    # gated-arm smoke truncation happens at construction site (run_model
    # receives sents), not at aggregation
    log('selftest OK')
    return True


def main(smoke=False):
    res = {}
    for tag, mod_name in MODELS:
        sents = NEUTRAL[:6] if smoke else NEUTRAL[:32]
        res[tag] = run_model(tag, mod_name, sents, smoke=smoke)
        # discipline: write after each model capture (P4239 lesson)
        with open(OUT / 'report_capture.json', 'w', encoding='utf-8') as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
    if smoke:
        name, per, fails = 'SMOKE-SKIP', {}, {}
    else:
        name, per, fails = verdict(res)
    report = dict(verdict=name, per_model=per, gate_fails=fails,
                  detail=res, prereg='PREREG_v1.md',
                  seed=SEED, smoke=smoke)
    with open(OUT / 'report_main.json', 'w', encoding='utf-8') as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1, default=float)
    log(f'VERDICT: {name} per={per} fails={fails}')
    return name


if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else '--stage'
    if stage == 'selftest' or (len(sys.argv) > 2 and sys.argv[2] == 'selftest'):
        selftest()
    elif 'smoke' in sys.argv:
        main(smoke=True)
    elif 'main' in sys.argv:
        main(smoke=False)
    else:
        print('usage: p4249_t10_firstcontent.py [--stage selftest|smoke|main]')
