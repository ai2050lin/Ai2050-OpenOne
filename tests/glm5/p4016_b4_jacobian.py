"""P4016: B4 Jacobian baseline -- single-prompt first-order operator J.delta
vs C1 multi-entity fitted class operator, isa lockbox (LRE transplant, GLM).
Prereg: research/glm5/docs/P4016_B4_JACOBIAN_PREREG_v1.md
Main gate G-B4 (frozen): gap = mu_cos(C1) - mu_cos(B4a) on 48 isa lock pairs;
  >=+0.05 C1_WIN / <=-0.05 B4_WIN / else TIE_COVERED.
"""
import sys
sys.path[:0] = ['tests/gpt5', 'tests/glm5']
import hashlib
import json

import numpy as np
import torch as _t

from p3962_d2_qwen14_cross import build_batch
from kv_bf_glm9 import Engine
from p4007_t2_exam import capture_states, mu_cos

N_LAYERS = 40
MAIN_LAYER = 34
EPS = 1e-6

MAT_PATH = 'tests/glm5/result/p4007_t2_composite_exam/materials.json'
MAT_SHA = 'ea80f6a8f8dd3698'
RESULT_DIR = 'tests/glm5/result/p4016_b4_jacobian'


# ------------------------------------------------------- tangent machinery
def rms_tangent(mod, x, dx):
    """Tangent of y = x*rsqrt(mean(x^2)+eps)*w (frozen bf16 trace, fp32 dx)."""
    w = mod.weight.float()
    X = x.float()
    n = X.shape[-1]
    v = X.pow(2).mean(-1, keepdim=True) + EPS
    r = v.sqrt()
    dv = 2.0 * (X * dx).sum(-1, keepdim=True) / n
    dy = dx / r - X * dv / (v * r)
    return dy * w


def silu_tangent(g, dg):
    s = _t.sigmoid(g)
    return s * (1.0 + g * (1.0 - s)) * dg


def attention_tangent(a, q, k, v, dq, dk, dv, mask, scale):
    s = (q.float() @ k.float().transpose(-1, -2)) * scale
    ds = ((dq.float() @ k.float().transpose(-1, -2)
           + q.float() @ dk.float().transpose(-1, -2)) * scale)
    ds = ds.masked_fill(~mask, 0.0)
    da = a.float() * (ds - (a.float() * ds).sum(-1, keepdim=True))
    do = da @ v.float() + a.float() @ dv.float()
    B, H, L, _ = do.shape
    return do.transpose(1, 2).reshape(B, L, H * 128)


def twin_forward(model, ids, vb, pos, mask, width, r1, delta_rows,
                 main_layer=MAIN_LAYER):
    """Frozen bf16 forward + fp32 tangent propagation for a batch.
    delta_rows: fp32 [B, d]; row i injected at column r1 (zeros allowed).
    Returns (out, dh): bf16 states at main_layer [B,width,d] (trace) and
    fp32 tangent [B,d] at (main_layer, r1)."""
    t = model.t
    B = ids.shape[0]
    hd = 128
    scale = hd ** -0.5
    groups = model.groups
    xb = model.decoder.embed_tokens(ids).cuda()
    ang = model.rope(xb, pos)
    dx = _t.zeros((B, width, xb.shape[-1]), dtype=_t.float32, device='cuda')
    dx[:, r1] = delta_rows
    for b in range(main_layer + 1):
        with model.block(b) as layer:
            m = layer.self_attn
            xbn = layer.input_layernorm(xb)
            dxbn = rms_tangent(layer.input_layernorm, xb, dx)
            q = m.q_proj(xbn).view(B, width, 32, hd).transpose(1, 2)
            k = m.k_proj(xbn).view(B, width, 2, hd).transpose(1, 2)
            v = m.v_proj(xbn).view(B, width, 2, hd).transpose(1, 2)
            q, k = model.rotate(q, k, *ang)
            dq = _t.einsum('oi,bli->blo', m.q_proj.weight.float(),
                           dxbn).view(B, width, 32, hd).transpose(1, 2)
            dq, _ = model.rotate(dq, dq, *ang)
            dk = _t.einsum('oi,bli->blo', m.k_proj.weight.float(),
                           dxbn).view(B, width, 2, hd).transpose(1, 2)
            dk, _ = model.rotate(dk, dk, *ang)
            dv = _t.einsum('oi,bli->blo', m.v_proj.weight.float(),
                           dxbn).view(B, width, 2, hd).transpose(1, 2)
            krep = k.repeat_interleave(groups, dim=1)
            vrep = v.repeat_interleave(groups, dim=1)
            s = (q.float() @ krep.float().transpose(-1, -2)) * scale
            s = s.masked_fill(~mask, float('-inf'))
            a = _t.softmax(s, -1)
            a = _t.nan_to_num(a, nan=0.0)          # pad query rows
            dkrep = dk.repeat_interleave(groups, dim=1)
            dvrep = dv.repeat_interleave(groups, dim=1)
            dz = attention_tangent(a, q, krep, vrep, dq, dkrep, dvrep,
                                   mask, scale)
            do = _t.einsum('oi,bli->blo', m.o_proj.weight.float(), dz)
            z = (a.to(_t.bfloat16) @ vrep).transpose(1, 2).reshape(
                B, width, -1)
            pp = xb + m.o_proj(z)
            dpp = dx + do
            h2 = layer.post_attention_layernorm(pp)
            dh2 = rms_tangent(layer.post_attention_layernorm, pp, dpp)
            gu = layer.mlp.gate_up_proj(h2)
            g, u = gu.chunk(2, dim=-1)
            act = layer.mlp.activation_fn(g) * u
            dgu = _t.einsum('oi,bli->blo',
                            layer.mlp.gate_up_proj.weight.float(), dh2)
            dg, du = dgu.chunk(2, dim=-1)
            dact = (silu_tangent(g.float(), dg) * u.float()
                    + _t.sigmoid(g.float()) * g.float() * du)
            dmlp = _t.einsum('oi,bli->blo',
                             layer.mlp.down_proj.weight.float(), dact)
            out = pp + layer.mlp.down_proj(act)
            dx = dpp + dmlp
            xb = out
    return out, dx[:, r1]


# --------------------------------------------------------------- pipeline
def build_isa_tables(mat):
    """isa sentences + index, fit/lock split, class/g tables."""
    sent = mat['sentences']
    isa_d = [d for d in mat['fit']]
    lock_d = mat['lock']
    seqs, index = [], {}

    def add(key, text):
        if key in index:
            return index[key]
        ids = TOK.encode(text, add_special_tokens=False)
        index[key] = len(seqs)
        seqs.append(ids)
        return index[key]

    cg = {}
    for d in isa_d + lock_d:
        e, c, g = d['e'], d['c'], d['g']
        cg[(e, g)] = (c, g)
        add(f'E|{e}|{c}', sent[f'E|{e}|{c}'])
        pre = 'D|' if any(dd['e'] == e and dd['g'] == g
                          for dd in isa_d) else 'DL|'
        add(f'{pre}{e}|{g}', sent[f'{pre}{e}|{g}'])
    return seqs, index, isa_d, lock_d, cg


def collect_pairs(mat, isa_d, lock_d, smoke):
    rows = []                                   # (tag, E-sent row, delta)
    emb = MODEL.decoder.embed_tokens.weight
    for d in isa_d:
        e, c, g = d['e'], d['c'], d['g']
        rows.append(('fit', INDEX[f'E|{e}|{c}'],
                     (emb[TOK.encode(g, add_special_tokens=False)[0]]
                      - emb[TOK.encode(c, add_special_tokens=False)[0]])
                     .float()))
    for d in ([] if smoke else lock_d):
        e, c, g = d['e'], d['c'], d['g']
        rows.append(('lock', INDEX[f'E|{e}|{c}'],
                     (emb[TOK.encode(g, add_special_tokens=False)[0]]
                      - emb[TOK.encode(c, add_special_tokens=False)[0]])
                     .float()))
    return rows


def run(smoke):
    global MODEL, TOK, INDEX
    mat = json.load(open(MAT_PATH, encoding='utf-8'))
    sha = hashlib.sha256(open(MAT_PATH, 'rb').read()).hexdigest()[:16]
    assert sha == MAT_SHA, f'materials hash {sha} != {MAT_SHA}'
    MODEL = Engine()
    TOK = MODEL.tok
    seqs, index, isa_d, lock_d, cg = build_isa_tables(mat)
    INDEX = index
    # prereg v1.1 scope: g always single token; exclude multi-token c
    for d in isa_d + lock_d:
        assert len(TOK.encode(d['g'], add_special_tokens=False)) == 1,             d['g']
    st_ok = [d for d in isa_d
             if len(TOK.encode(d['c'], add_special_tokens=False)) == 1]
    excl_c = {d['c'] for d in isa_d} - {d['c'] for d in st_ok}
    lock_d = [d for d in lock_d if d['c'] not in excl_c]
    isa_d = st_ok
    print('scope: classes', len({d['c'] for d in isa_d}),
          'lock pairs', len(lock_d), 'excluded classes', excl_c)

    pad = TOK.pad_token_id
    t = MODEL.t
    # ---- reference states (sdpa trace) ---------------------------------
    states, _, _ = capture_states(MODEL, seqs)
    L = MAIN_LAYER
    S = {k: states[L, i] for k, i in index.items()}

    # ---- true deltas ----------------------------------------------------
    d_fit = {d['e']: S[f'D|{d["e"]}|{d["g"]}'] - S[f'E|{d["e"]}|{d["c"]}']
             for d in isa_d}
    d_lock = {(d['e'], d['g']): S[f'DL|{d["e"]}|{d["g"]}']
              - S[f'E|{d["e"]}|{d["c"]}'] for d in lock_d}

    # ---- twin-forward tangent predictions -------------------------------
    rows = collect_pairs(mat, isa_d, lock_d, smoke)
    b4a, tags, keys = [], [], []
    with t.no_grad():
        for st in range(0, len(rows), 16):
            chunk = rows[st:st + 16]
            mx = max(len(seqs[r[1]]) for r in chunk)
            sub = [seqs[r[1]] for r in chunk]
            ids, vb, pos, mask, width = build_batch(sub, pad, 'cuda')
            r1 = width - 2
            assert bool(vb[:, width - 1].all()) and bool(
                vb[:, width - 2].all())
            # remap E-row index to sub-batch row
            rowmap = {r[1]: i for i, r in enumerate(chunk)}
            drows = _t.stack([r[2].cuda() for r in chunk])
            out, dh = twin_forward(MODEL, ids, vb, pos, mask, width, r1,
                                   drows)
            for i, r in enumerate(chunk):
                b4a.append(dh[i].float().cpu().numpy())
                tags.append(r[0])
                keys.append(r[1])
            print(f'twin packet {st // 16 + 1}'
                  f'/{(len(rows) + 15) // 16}', flush=True)

    # ---- B4a per-entity predictions on lock pairs ------------------------
    res = {'mat_sha': sha, 'smoke': smoke}
    if not smoke:
        pred_a, true_a = [], []
        for v, tg, r in zip(b4a, tags, keys):
            if tg != 'lock':
                continue
            # find the (e,g) whose E-row == r
            for d in lock_d:
                if INDEX[f'E|{d["e"]}|{d["c"]}'] == r:
                    pred_a.append(v)
                    true_a.append(d_lock[(d['e'], d['g'])])
                    break
        mu_b4a = mu_cos(np.stack(pred_a), np.stack(true_a))

        # ---- B4b class-level: fit-entity tangent applied to lock pairs --
        pred_b, true_b = [], []
        fit_by_class = {}
        for v, tg, r in zip(b4a, tags, keys):
            if tg != 'fit':
                continue
            for d in isa_d:
                if INDEX[f'E|{d["e"]}|{d["c"]}'] == r:
                    fit_by_class[d['c']] = v
        for d in lock_d:
            pred_b.append(fit_by_class[d['c']])
            true_b.append(d_lock[(d['e'], d['g'])])
        mu_b4b = mu_cos(np.stack(pred_b), np.stack(true_b))

        # ---- C1 (4007口径): fit-entity delta as class operator ----------
        pred_c, true_c = [], []
        fit_delta_by_class = {d['c']: d_fit[d['e']] for d in isa_d}
        for d in lock_d:
            pred_c.append(fit_delta_by_class[d['c']])
            true_c.append(d_lock[(d['e'], d['g'])])
        mu_c1 = mu_cos(np.stack(pred_c), np.stack(true_c))

        gap = mu_c1 - mu_b4a
        if gap >= 0.05:
            verdict = 'C1_WIN'
        elif gap <= -0.05:
            verdict = 'B4_WIN'
        else:
            verdict = 'TIE_COVERED'
        res.update({'mu_cos_B4a': mu_b4a, 'mu_cos_B4b': mu_b4b,
                    'mu_cos_C1': mu_c1, 'gap_C1_minus_B4a': float(gap),
                    'verdict': verdict})
        print(f"B4a mu_cos = {mu_b4a:.4f}")
        print(f"B4b mu_cos = {mu_b4b:.4f}")
        print(f"C1  mu_cos = {mu_c1:.4f}")
        print(f"gap = {gap:.4f}  verdict = {verdict}")
        # ---- G-LIN descriptive: first-order validity on fit entities ----
        cos_f, amp_f = [], []
        for v, tg, r in zip(b4a, tags, keys):
            if tg != 'fit':
                continue
            for d in isa_d:
                if INDEX[f'E|{d["e"]}|{d["c"]}'] == r:
                    tv = d_fit[d['e']]
                    cos_f.append(float(v @ tv / (np.linalg.norm(v)
                                                 * np.linalg.norm(tv)
                                                 + 1e-12)))
                    amp_f.append(float(np.linalg.norm(v)
                                       / np.linalg.norm(tv)))
        res['glin_fit'] = {'cos_med': float(np.median(cos_f)),
                           'cos_iqr': [float(np.percentile(cos_f, 25)),
                                       float(np.percentile(cos_f, 75))],
                           'amp_ratio_med': float(np.median(amp_f)),
                           'n': len(cos_f)}
        print('G-LIN fit cos med', res['glin_fit']['cos_med'],
              'amp med', res['glin_fit']['amp_ratio_med'])
    else:
        # smoke: fit self-eval only, descriptive
        cos_f = []
        for v, tg, r in zip(b4a, tags, keys):
            for d in isa_d:
                if INDEX[f'E|{d["e"]}|{d["c"]}'] == r:
                    tv = d_fit[d['e']]
                    cos_f.append(float(v @ tv / (np.linalg.norm(v)
                                                 * np.linalg.norm(tv)
                                                 + 1e-12)))
        res['smoke_fit_cos_med'] = float(np.median(cos_f))
        print('smoke fit cos med', res['smoke_fit_cos_med'])
    MODEL.close()
    return res


def selftest():
    # synthetic tangent traps on random linear-ish world are covered by
    # twin invariants; here: mu_cos arithmetic + hash + token checks
    P = np.array([[1.0, 0.0], [0.0, 1.0]])
    T = np.array([[1.0, 0.0], [1.0, 0.0]])
    assert abs(mu_cos(P, T) - 0.5) < 1e-9
    assert mu_cos(P, P) == 1.0
    mat = json.load(open(MAT_PATH, encoding='utf-8'))
    sha = hashlib.sha256(open(MAT_PATH, 'rb').read()).hexdigest()[:16]
    assert sha == MAT_SHA
    # single-token check without loading model (tokenizer only)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        'models/hf/glm4-9b-chat-hf', local_files_only=True,
        trust_remote_code=True)
    n_checked = 0
    for k, s in mat['sentences'].items():
        if k.startswith(('E|', 'DL|', 'D|')):
            n_checked += 1
    assert n_checked >= 64
    # prereg v1.1: g single token; count multi-token c classes
    multi_c = {d['c'] for d in mat['fit'] + mat['lock']
               if len(tok.encode(d['c'], add_special_tokens=False)) > 1}
    assert multi_c == {'哺乳动物', '柜子'}, multi_c
    for d in mat['fit'] + mat['lock']:
        assert len(tok.encode(d['g'], add_special_tokens=False)) == 1, \
            d['g']
    print('selftest OK (mu_cos, hash, single-token)')


if __name__ == '__main__':
    import os
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    else:
        os.makedirs(RESULT_DIR, exist_ok=True)
        res = run(smoke=(mode == 'smoke'))
        name = 'report_smoke.json' if mode == 'smoke' else 'report.json'
        with open(f'{RESULT_DIR}/{name}', 'w', encoding='utf-8') as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print('WROTE', name)
