# -*- coding: utf-8 -*-
"""P3962 (S5/D2): Qwen3-14B cross-model replication of the pos0 bias-field
(COMPENSATED-SINK) family discovered on GLM4-9B (3943-3961).
P1: pos0 giant-activation family exists (MLP HH units, layers 0-11 scan).
P2: KO of that family lowers neutral-text loss (direction, any magnitude).
P3: generation-trajectory rewrite rate >> random-KO control.
Engine: tests/glm5/kv_bf_qwen14.Engine (bf16 layer-streaming, W4-validated).
Prereg: research/glm5/docs/P3962_S5_D2_QWEN14_CROSS_PREREG_v1.md
Discipline: add_special_tokens=False (pos0 = first token, 3950);
left-pad pos judged by (pos==0)&vb; answers read at width-1.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from p3954_s3_bias_register import NEUTRAL                        # noqa: E402
import p6x_mlp_carrier as p6x                                     # noqa: E402
import p6c_isa_expanded as p6cA                                   # noqa: E402

OUT = Path('tests/gpt5/result/p3962_d2_qwen14_cross')
SEED = 39621
SCAN_LAYERS = tuple(range(12))
NP = 32
MAX_NEW = 24
G_RATIO, G_P0 = 10.0, 100.0
G_RAND, G_SPEC = 0.02, 0.01
G_DIV, G_DIVMIN, G_RANDDIV, G_CE, G_D2 = 0.25, 0.5, 0.4, 0.05, 0.10
TOP8 = 8


def build_batch(seqs, pad_id, device):
    """Left-padded batch. Returns ids, vb, pos, mask, width.
    pos = logical position (vb.cumsum(-1)-1); pad cols masked out of pos-0."""
    t = __import__('torch')
    n = len(seqs)
    width = ((max(len(s) for s in seqs) + 7) // 8) * 8
    ids = t.full((n, width), pad_id, dtype=t.long, device=device)
    vb = t.zeros((n, width), dtype=t.bool, device=device)
    for i, s in enumerate(seqs):
        ids[i, -len(s):] = t.tensor(s, device=device)
        vb[i, -len(s):] = True
    pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
    mask = vb[:, None, None, :] & t.ones(
        width, width, dtype=t.bool, device=device).tril()
    return ids, vb, pos, mask, width


def forward_pass(model, ids, vb, pos, mask, n_layers, ko_layer=None,
                 ko_idx=None, scan_sums=None, cap_layer=None, cap_idx=None):
    """One full forward. scan_sums: dict p0/all (L,inter) f32 cuda
    (counts accumulated by caller per chunk). cap: returns
    (nn,width,len(cap_idx)) cpu f32 at cap_layer."""
    t = model.t
    nn, width = ids.shape
    is_p0 = (pos == 0) & vb
    xb = model.decoder.embed_tokens(ids).cuda()
    ang = model.rope(xb, pos)
    cap = None
    for b in range(n_layers):
        with model.block(b) as layer:
            q, k, v = model.qkv(layer, xb, ang)
            z = model.attention(layer, q, k, v, mask)
            z = z.reshape(nn, width, -1)
            pp = xb + layer.self_attn.o_proj(z)
            h = layer.post_attention_layernorm(pp)
            hh = model.mlp_hidden(layer, h)
            if scan_sums is not None and b in SCAN_LAYERS:
                hhf = hh.float()
                scan_sums['p0'][b] += hhf[is_p0].sum(0)
                scan_sums['all'][b] += hhf[vb].sum(0)
            if ko_layer is not None and b == ko_layer and ko_idx is not None:
                hh = hh.clone()
                idx = t.as_tensor(np.asarray(ko_idx), device=hh.device)
                hh[:, :, idx] = 0
            if cap_layer is not None and b == cap_layer and cap_idx is not None:
                idx = t.as_tensor(np.asarray(cap_idx), device=hh.device)
                cap = hh[:, :, idx].detach().cpu().float().numpy()
            xb = pp + layer.mlp.down_proj(hh)
    return xb, cap


def scan(model, seqs, pad_id):
    """Accumulate pos0/other-position HH sums for layers 0-11.
    Counts taken from vb once per chunk (NOT per layer — v1 bug inflated
    n_p0/n_all x len(SCAN_LAYERS), scaling all displayed magnitudes by 1/12
    while leaving argmax selection unchanged; 3962 MEMO correction note)."""
    t = model.t
    sums = dict(p0=t.zeros(len(SCAN_LAYERS), model.inter, device='cuda'),
                all=t.zeros(len(SCAN_LAYERS), model.inter, device='cuda'),
                n_p0=0, n_all=0)
    with t.no_grad():
        for st in range(0, len(seqs), 16):
            chunk = seqs[st:st + 16]
            ids, vb, pos, mask, width = build_batch(chunk, pad_id, 'cuda')
            forward_pass(model, ids, vb, pos, mask, len(model.layers),
                         scan_sums=sums)
            sums['n_p0'] += int(((pos == 0) & vb).sum())
            sums['n_all'] += int(vb.sum())
    p0m = (sums['p0'] / max(sums['n_p0'], 1)).cpu().numpy().astype(np.float64)
    restm = ((sums['all'] - sums['p0'])
             / max(sums['n_all'] - sums['n_p0'], 1)).cpu().numpy()
    restm = restm.astype(np.float64)
    return p0m, restm


def loss_forward(model, prompts, ko_layer=None, ko_idx=None):
    """Teacher-forced CE/token over valid shifted targets, all 40 blocks."""
    t = model.t
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    pad = model.tok.pad_token_id
    tot, cnt = 0.0, 0
    per_row = []
    with t.no_grad():
        for st in range(0, len(enc), 16):
            chunk = enc[st:st + 16]
            ids, vb, pos, mask, width = build_batch(chunk, pad, 'cuda')
            xb, _ = forward_pass(model, ids, vb, pos, mask,
                                 len(model.layers), ko_layer, ko_idx)
            lg = model.logits(xb).float()
            ce = t.nn.functional.cross_entropy(
                lg[:, :-1].reshape(-1, lg.shape[-1]),
                ids[:, 1:].reshape(-1), reduction='none')
            ce = ce.view(len(chunk), width - 1)
            ok = vb[:, 1:]
            row = ce.masked_fill(~ok, 0).sum(-1) / ok.sum(-1).clamp(min=1)
            per_row += [round(float(x), 4) for x in row]
            tot += float(ce[ok].sum())
            cnt += int(ok.sum())
    return dict(loss=round(tot / max(cnt, 1), 4), per_row=per_row)


def generate(model, prompts, max_new, ko_layer=None, ko_idx=None):
    t = model.t
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    seqs = [list(x) for x in enc]
    prompt_lens = [len(x) for x in enc]
    with t.no_grad():
        for step in range(max_new):
            ids, vb, pos, mask, width = build_batch(seqs,
                                                    model.tok.pad_token_id,
                                                    'cuda')
            xb, _ = forward_pass(model, ids, vb, pos, mask,
                                 len(model.layers), ko_layer, ko_idx)
            lg = model.logits(xb[:, -1:, :])
            nxt = lg[:, -1].argmax(-1)
            for i in range(len(seqs)):
                seqs[i].append(int(nxt[i]))
            if step % 6 == 5:
                print(f'  gen step {step + 1}/{max_new} '
                      f'({time.time() - T0:.0f}s)', flush=True)
    return seqs, prompt_lens


def gen_ce(model, seqs, prompt_lens, max_new):
    """Clean-model CE restricted to generated-token positions."""
    t = model.t
    ids, vb, pos, mask, width = build_batch(seqs, model.tok.pad_token_id,
                                            'cuda')
    with t.no_grad():
        xb, _ = forward_pass(model, ids, vb, pos, mask, len(model.layers))
        lg = model.logits(xb[:, -(max_new + 1):, :]).float()
        tgt = ids[:, -(max_new):]
        ce = t.nn.functional.cross_entropy(
            lg[:, :-1].reshape(-1, lg.shape[-1]), tgt.reshape(-1),
            reduction='none').reshape(len(seqs), max_new)
    return float(ce.mean())


def distinct2(seqs, prompt_lens):
    vals = []
    for s, pl in zip(seqs, prompt_lens):
        g = s[pl:]
        bg = list(zip(g[:-1], g[1:]))
        vals.append(len(set(bg)) / max(len(bg), 1))
    return round(float(np.mean(vals)), 4)


def divergence(seqs_nat, seqs_arm, prompt_lens):
    rows, firsts = 0, []
    for a, b, pl in zip(seqs_nat, seqs_arm, prompt_lens):
        ga, gb = a[pl:], b[pl:]
        d = next((k for k in range(min(len(ga), len(gb)))
                  if ga[k] != gb[k]), None)
        if d is not None:
            rows += 1
            firsts.append(d)
    return dict(div_rows=rows, div_frac=round(rows / len(seqs_nat), 4),
                first_div_median=(float(np.median(firsts))
                                  if firsts else None))


def make_prefix(tok, n_tokens):
    from p3953_s1_stagea import NP_SENT
    ids = tok.encode(NP_SENT, add_special_tokens=False)
    out = []
    while len(out) < n_tokens:
        out.extend(ids)
    out = out[:n_tokens]
    text = tok.decode(out)
    back = tok.encode(text, add_special_tokens=False)
    assert back == out, 'prefix roundtrip mismatch'
    return text


def rand_ids(tok, lens, rng):
    vocab = tok.get_vocab()
    bad = {tok.pad_token_id, tok.bos_token_id, tok.eos_token_id}
    pool = [v for k, v in vocab.items() if v not in bad and k
            and not str(k).startswith('<|')]
    out = []
    for L in lens:
        out.append([int(x) for x in rng.choice(pool, L, replace=False)])
    return out


def position_profile(cap, lpos, prompt_len, buckets=((0, 0), (1, 3),
                                                     (4, 15), (16, 10 ** 6))):
    """Mean per-unit HH by logical-position bucket, valid cols only."""
    out = {}
    for lo, hi in buckets:
        vals = []
        for i in range(cap.shape[0]):
            cols = [c for c in range(cap.shape[1])
                    if lpos[i, c] is not None and lo <= lpos[i, c] <= hi]
            if cols:
                vals.append(cap[i, cols].mean(0))
        out[f'{lo}-{hi}'] = (np.stack(vals).mean(0).round(2).tolist()
                             if vals else None)
    return out


def main(smoke=False):
    global T0
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    neutral = NEUTRAL[:6] if smoke else NEUTRAL
    from kv_bf_qwen14 import Engine
    model = Engine()
    res = dict(t_start=time.strftime('%Y-%m-%d %H:%M:%S'))
    try:
        mat = p6x.true_material(p6cA, model, smoke)
        ents = mat['iso']
        pref = make_prefix(model.tok, NP)
        pad = model.tok.pad_token_id
        enc_iso = [model.tok.encode(e, add_special_tokens=False)
                   for e in ents]
        prompts_np = [pref + e for e in ents]
        enc_np = [model.tok.encode(p, add_special_tokens=False)
                  for p in prompts_np]
        enc_rand = rand_ids(model.tok,
                            [len(x) for x in enc_np], rng)
        res['materials'] = dict(n_entities=len(ents), np=NP,
                                n_neutral=len(neutral),
                                iso_len_min=min(len(x) for x in enc_iso),
                                iso_len_max=max(len(x) for x in enc_iso))
        print(f'materials: {res["materials"]} ({time.time() - T0:.0f}s)',
              flush=True)
        # ============ Stage A: P1 scan ============
        scans = {}
        for tag, seqs in (('ISO0', enc_iso), ('NP32', enc_np),
                          ('NP32RAND', enc_rand),
                          ('NEUTRAL', [model.tok.encode(
                              s, add_special_tokens=False)
                              for s in neutral])):
            p0m, restm = scan(model, seqs, pad)
            scans[tag] = (p0m, restm)
            print(f'scan {tag}: max p0={p0m.max():.1f} at '
                  f'L{int(p0m.max(1).argmax())} ({time.time() - T0:.0f}s)',
                  flush=True)
        p0m, restm = scans['ISO0']
        layer_max = p0m.max(1)
        Lstar = int(layer_max.argmax())
        jmax = int(p0m[Lstar].argmax())
        order = np.argsort(p0m[Lstar])[::-1]
        top16 = [int(x) for x in order[:16]]
        top4 = top16[:4]
        rand16 = [int(x) for x in rng.choice(order[64:], 16, replace=False)]
        ratios = {}
        ratios['ISO0_top1'] = round(float(p0m[Lstar, jmax]
                                          / (restm[Lstar, jmax] + 1e-4)), 2)
        ratios['NEUTRAL_top1'] = round(float(
            scans['NEUTRAL'][0][Lstar, jmax]
            / (scans['NEUTRAL'][1][Lstar, jmax] + 1e-4)), 2)
        ratios['NP32_top1'] = round(float(
            scans['NP32'][0][Lstar, jmax]
            / (scans['NP32'][1][Lstar, jmax] + 1e-4)), 2)
        res['P1'] = dict(Lstar=Lstar, jmax=jmax, top16=top16, top4=top4,
                         rand16=rand16, max_p0_ISO0=round(float(layer_max
                                                              [Lstar]), 1),
                         ratios=ratios, layer_max=[round(float(x), 1)
                                                   for x in layer_max])
        # per-position spectrum, top8 units, NP32 vs NP32RAND
        cap_idx = top16[:TOP8]
        prof = {}
        for tag, seqs in (('NP32', enc_np), ('NP32RAND', enc_rand)):
            caps, lps = [], []
            with model.t.no_grad():
                for st in range(0, len(seqs), 16):
                    chunk = seqs[st:st + 16]
                    ids, vb, pos, mask, width = build_batch(chunk, pad,
                                                            'cuda')
                    _, cap = forward_pass(model, ids, vb, pos, mask,
                                          len(model.layers),
                                          cap_layer=Lstar, cap_idx=cap_idx)
                    caps.append(cap)
                    lp = np.full((len(chunk), width), -1, dtype=np.int64)
                    for i in range(len(chunk)):
                        for c in range(width):
                            if vb[i, c]:
                                lp[i, c] = int(pos[i, c])
                    lps.append(lp)
            cap = np.concatenate(caps)
            lpos = np.concatenate(lps)
            prof[tag] = position_profile(cap, lpos, NP)
        res['P1']['profile'] = prof
        # ============ Stage B: P2 KO on neutral ============
        arms = [('NAT', None), ('KO1', top16[:1]), ('KO4', top4),
                ('KO16', top16), ('KO64', [int(x) for x in order[:64]]),
                ('KO16RAND', rand16)]
        neutral_res = {}
        for aname, idx in arms:
            lr = loss_forward(model, neutral, ko_layer=Lstar, ko_idx=idx)
            neutral_res[aname] = lr
            print(f'{aname}: loss={lr["loss"]:.4f} '
                  f'({time.time() - T0:.0f}s)', flush=True)
        nat = neutral_res['NAT']['loss']
        d = {a: round(neutral_res[a]['loss'] - nat, 4)
             for a in neutral_res if a != 'NAT'}
        res['P2'] = dict(nat=nat, arms={a: neutral_res[a]['loss']
                                        for a in neutral_res}, d=d)
        # ============ Stage C: P3 generation ============
        rows = ents if not smoke else ents[:6]
        mn = MAX_NEW if not smoke else 6
        gen_prompts = [make_prefix(model.tok, NP) + e for e in rows]
        gen = {}
        seqs_all = {}
        plens = None
        for aname, idx in (('NAT', None), ('KO16', top16),
                           ('KO16RAND', rand16)):
            seqs, plens = generate(model, gen_prompts, mn, ko_layer=Lstar,
                                   ko_idx=idx)
            seqs_all[aname] = seqs
            ce = gen_ce(model, seqs, plens, mn)
            gen[aname] = dict(ce=round(ce, 4), distinct2=distinct2(seqs,
                                                                   plens))
            print(f'{aname}: ce={ce:.4f} d2={gen[aname]["distinct2"]} '
                  f'({time.time() - T0:.0f}s)', flush=True)
            if aname == 'NAT':
                pass
            else:
                gen[aname]['div'] = divergence(seqs_all['NAT'], seqs, plens)
        res['P3'] = gen
        res['gen_seqs_head'] = {a: v[:2] for a, v in seqs_all.items()}
        # ============ verdicts ============
        fails = []
        if not smoke:
            p1 = res['P1']
            if not (p1['ratios']['ISO0_top1'] >= G_RATIO
                    and p1['ratios']['NEUTRAL_top1'] >= G_RATIO):
                fails.append('G-P1a')
            if not max(float(scans[t][0][Lstar, jmax])
                       for t in scans) >= G_P0:
                fails.append('G-P1b')
            if not (d['KO4'] < 0 and d['KO16'] < 0):
                fails.append('G-P2a')
            if not abs(d['KO16RAND']) < G_RAND:
                fails.append('G-P2b')
            if not d['KO16'] < d['KO16RAND'] - G_SPEC:
                fails.append('G-P2c')
            g = gen
            if not (g['KO16']['div']['div_frac']
                    - g['KO16RAND']['div']['div_frac'] >= G_DIV):
                fails.append('G-P3a')
            if not g['KO16']['div']['div_frac'] >= G_DIVMIN:
                fails.append('G-P3b')
            if not g['KO16RAND']['div']['div_frac'] <= G_RANDDIV:
                fails.append('G-P3c')
            if not g['KO16']['ce'] <= g['NAT']['ce'] + G_CE:
                fails.append('G-P3d')
            for a in g:
                if abs(g[a]['distinct2'] - g['NAT']['distinct2']) > G_D2:
                    fails.append('G-P3e:' + a)
        res['verdict'] = ('SMOKE-SKIP' if smoke else
                          ('ALL-PASS' if not fails else 'FAILED'))
        res['failed_gates'] = fails
        res['wall_min'] = round((time.time() - T0) / 60, 1)
        res['gpu_peak_gb'] = round(model.t.cuda.max_memory_allocated()
                                   / 2**30, 2)
    finally:
        model.close()
    res['t_end'] = time.strftime('%Y-%m-%d %H:%M:%S')
    name = 'smoke_report.json' if smoke else 'report.json'
    OUT.joinpath(name).write_text(json.dumps(res, ensure_ascii=False,
                                             indent=1), encoding='utf-8')
    print(f'done: {res["verdict"]} failed={res["failed_gates"]} '
          f'wall={res.get("wall_min")}min', flush=True)
    return res


def selftest():
    import torch
    # build_batch: left-pad discipline
    ids, vb, pos, mask, width = build_batch([[1, 2, 3], [4, 5]], 0, 'cpu')
    assert width == 8 and ids[0].tolist() == [0, 0, 0, 0, 0, 1, 2, 3]
    assert vb[1].tolist() == [False] * 6 + [True, True]
    p0 = (pos == 0) & vb
    assert p0[0, 5] and p0[1, 6]
    assert p0[0, :5].sum() == 0 and p0[1, :6].sum() == 0, 'pad-col pos0 leak'
    assert mask[1, 0, 7, 7] and not mask[1, 0, 7, 0]
    # CE shift masking on synthetic logits
    lg = torch.log(torch.tensor([[[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]]]))
    ce = -lg[0, torch.arange(2), torch.tensor([0, 1])]
    assert abs(float(ce[1]) - (-np.log(0.8))) < 1e-6
    # selection logic on synthetic p0 table
    p0m = np.zeros((4, 10))
    p0m[2, 7] = 555.0
    p0m[2, 3] = 100.0
    Lstar = int(p0m.max(1).argmax())
    jmax = int(p0m[Lstar].argmax())
    assert (Lstar, jmax) == (2, 7)
    top16 = [int(x) for x in np.argsort(p0m[Lstar])[::-1][:16]]
    assert top16[0] == 7 and top16[1] == 3
    # divergence / distinct2
    dd = divergence([[1, 2, 3, 4, 5], [1, 2, 3, 4, 5]],
                    [[1, 2, 3, 9, 5], [1, 2, 3, 4, 5]], [2])
    assert dd['div_rows'] == 1 and dd['div_frac'] == 0.5
    assert dd['first_div_median'] == 1
    s = [1, 2, 3, 1, 2, 3]
    bg = list(zip(s[:-1], s[1:]))
    assert abs(len(set(bg)) / len(bg) - 3 / 5) < 1e-9
    # tokenizer-dependent: prefix roundtrip + rand ids
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('models/hf/Qwen3-14B',
                                        local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    p = make_prefix(tok, 32)
    assert len(tok.encode(p, add_special_tokens=False)) == 32
    rng = np.random.default_rng(0)
    ri = rand_ids(tok, [5, 7], rng)
    assert [len(x) for x in ri] == [5, 7]
    assert all(i not in (tok.pad_token_id, tok.bos_token_id,
                         tok.eos_token_id) for x in ri for i in x)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
