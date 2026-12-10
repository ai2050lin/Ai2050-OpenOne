# -*- coding: utf-8 -*-
"""P3i (Phase 3851): GLM-9B high-rank multi-attribute material collection.

P3h (3849) PLANE-FREE: with the low-rank 11-point colour configuration the
frame rotation R is underdetermined and diffuse — the frame question needs
higher-rank material. This round collects full-layer last-position activations
for the P3g-designed multi-attribute material (v2 revision: each prompt STATES
all attributes — colour x size x texture — before the question, otherwise the
colour configuration has no textual source). 66 items x 4 asks = 264 prompts,
GLM-9B bf16 streaming engine, single GPU. Validation gate: centred cross-cov
sigma2/sigma1 >= 0.3 for colour (10-dim config) AND size (2-dim config) at L39.
Prereg: COLOUR_P3I_GLM9_HRANK_COLLECT_PREREG_v1.md
"""
import gc
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

from kv_bf_glm9 import Engine, FOLDER  # noqa: E402
from unaided_colour_p3g_glm9_frameid import COLORS, NOUNS, SIZES, TEXTURES  # noqa: E402
from unaided_colour_p3c_glm9_procrustes import centroids  # noqa: E402

OUT = REPO / 'tests/gpt5/result/unaided_colour_p3i_glm9_hrank_collect'
N_BLOCKS = 40
BATCH = 12
SIG_GATE = 0.3
SEED = 2026120908
ASKS = ('color', 'size', 'texture', 'combined')
MAIN_ARMS = ('color', 'combined')          # frozen primary arm pair
LAYERS_PROFILE = (0, 20, 39)               # block indices; 39 = last block output
LAYER_KEY = {0: 0, 20: 21, 39: 40}         # Hs[0]=embedding out, Hs[b+1]=block b out

TPL = {
    'color': 'Question: What color is the {noun}? Answer:',
    'size': 'Question: What size is the {noun}? Answer:',
    'texture': 'Question: What texture is the {noun}? Answer:',
    'combined': 'Question: What are the color, size and texture of the {noun}? Answer:',
}


# ---------- material v2 (grounding revision of P3g sec.4) ----------

def gen_material_v2():
    items = []
    for ci, col in enumerate(COLORS):
        for sz in SIZES:
            for tx in TEXTURES:
                noun = NOUNS[(ci * 6 + SIZES.index(sz) * 2 + TEXTURES.index(tx)) % len(NOUNS)]
                items.append(dict(color=col, size=sz, texture=tx, noun=noun,
                                  item_id=f'{col}-{sz}-{tx}-{noun}'))
    assert len(items) == 66 and len({it['item_id'] for it in items}) == 66
    rows = []
    for it in items:
        ground = f"The {it['noun']} is a {it['color']} {it['size']} {it['texture']} object."
        for ask in ASKS:
            prompt = ground + ' ' + TPL[ask].format(noun=it['noun'])
            # the whole attribute combination must be present in the text
            for w in (it['color'], it['size'], it['texture'], it['noun']):
                assert w in prompt, (w, prompt)
            rows.append(dict(item_id=it['item_id'], prompt=prompt, ask=ask,
                             color=it['color'], size=it['size'],
                             texture=it['texture'], noun=it['noun']))
    return rows


# ---------- GPU collection ----------

@contextmanager
def forward_all_layers(model, rows, collect_logits=True):
    """Right-padded causal forward; yields per-sample fp32 last-position hidden
    states for block outputs 0..40 (0 = embedding output, b = block b output)
    and fp16 final logits. Rows processed in fixed order."""
    t = model.t
    widths = [len(model.tok.encode(r['prompt'], add_special_tokens=False)) for r in rows]
    width = ((max(widths) + 7) // 8) * 8
    Hs = [[] for _ in range(N_BLOCKS + 1)]
    LG = []
    with t.no_grad():
        for st in range(0, len(rows), BATCH):
            chunk = rows[st:st + BATCH]
            n = len(chunk)
            padded = chunk + [chunk[-1]] * (BATCH - n)
            ids = t.full((BATCH, width), model.tok.pad_token_id, dtype=t.long, device='cuda')
            vb = t.zeros((BATCH, width), dtype=t.bool, device='cuda')
            for i, q in enumerate(padded):
                m = len(q['input_ids'])
                ids[i, -m:] = t.tensor(q['input_ids'], device='cuda')
                vb[i, -m:] = True
            pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
            mask = vb[:, None, None, :] & t.ones(width, width, dtype=t.bool, device='cuda').tril()
            x0 = model.decoder.embed_tokens(ids)
            ang = model.rope(x0.cuda(), pos)
            xb = x0.cuda()
            Hs[0].append(xb[:n, -1].float().cpu().numpy())
            for b in range(N_BLOCKS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask).reshape_as(xb)
                    p = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(p)
                    hh = model.mlp_hidden(layer, h)
                    xb = p + layer.mlp.down_proj(hh)
                Hs[b + 1].append(xb[:n, -1].float().cpu().numpy())
            if collect_logits:
                lg = model.model.lm_head(model.decoder.norm(xb))
                LG.append(lg[:n, -1].detach().cpu().float().numpy().astype(np.float16))
            print(f'packet {st // BATCH + 1}/{(len(rows) + BATCH - 1) // BATCH} done '
                  f'({len(rows)} rows)', flush=True)
    yield Hs, LG


# ---------- CPU validation machinery ----------

def sig_ratio(Ca_c, Cb_c):
    """Centred cross-cov sigma2/sigma1 on the joint row space (fp64). Returns
    (None, r) when the centred configuration is constant (rank < 2) — e.g. the
    embedding layer's last-position output is a constant token lookup."""
    _, sc, Vt = np.linalg.svd(np.concatenate([Ca_c, Cb_c], axis=0), full_matrices=False)
    r = int((sc > sc.max() * 1e-10).sum())
    if r < 2:
        return None, r
    P = Vt[:r]
    A, B = Ca_c @ P.T, Cb_c @ P.T
    s = np.linalg.svd(A.T @ B, compute_uv=False)
    return float(s[1] / s[0]), r


def attr_config(H, rows, attr, classes, arm_a, arm_b, layer_key):
    """Centred attribute configuration per arm (rows = items of one ask).
    H maps 'H_L{b}' -> (n, d) array; layer_key is the block index (0=emb)."""
    X_all = H[f'H_L{layer_key}']
    sel_a = [i for i, r in enumerate(rows) if r['ask'] == arm_a]
    sel_b = [i for i, r in enumerate(rows) if r['ask'] == arm_b]
    ra = [rows[i] for i in sel_a]
    rb = [rows[i] for i in sel_b]
    ya = np.array([classes.index(r[attr]) for r in ra])
    yb = np.array([classes.index(r[attr]) for r in rb])
    Xa, Xb = X_all[sel_a], X_all[sel_b]
    Ca_c = centroids(Xa, ya, list(range(len(classes))))
    Cb_c = centroids(Xb, yb, list(range(len(classes))))
    Ca_c -= Ca_c.mean(axis=0, keepdims=True)
    Cb_c -= Cb_c.mean(axis=0, keepdims=True)
    return Ca_c, Cb_c


def verdict_from(sig_color, sig_size):
    if sig_color >= SIG_GATE and sig_size >= SIG_GATE:
        return 'HRANK-READY'
    if sig_color >= SIG_GATE:
        return 'HRANK-WEAK'
    return 'HRANK-FLAT'


def report(vname, sig_c, sig_s, margin_c, margin_s):
    tag = lambda v, m: ('门缘达标' if m < 0.1 else '达标') if v >= SIG_GATE else '未达标'
    if vname == 'HRANK-READY':
        base = ('HRANK-READY（E1）：颜色与尺寸双属性中心化构型 sigma2/sigma1 均过 0.3 门——'
                '多属性材料高秩化成立，可支撑骨架/扰动场分解与坐标架重检。')
    elif vname == 'HRANK-WEAK':
        base = ('HRANK-WEAK（E1）：仅颜色构型过门——尺寸构型塌缩，材料部分可用'
                '（骨架分解限颜色域），坐标架重检降级为单属性。')
    else:
        base = ('HRANK-FLAT（E1）：颜色构型未过门——属性陈述不足以形成高维构型，'
                '材料回炉，需检验名词-属性绑定的表征可达性。')
    return (base + f" L39({MAIN_ARMS[0]}-ask vs {MAIN_ARMS[1]}-ask): color {sig_c:.4f} ({tag(sig_c, margin_c)}), "
            f"size {sig_s:.4f} ({tag(sig_s, margin_s)})。")


def selftest():
    rng = np.random.default_rng(31)
    # 1) material v2
    rows = gen_material_v2()
    assert len(rows) == 66 * 4
    assert {r['ask'] for r in rows} == set(ASKS)
    assert len({r['item_id'] for r in rows}) == 66
    assert all(rows[i]['prompt'].startswith('The ') for i in range(0, len(rows), 4))
    print(f'SELFTEST-1 material v2 ok ({len(rows)} rows, grounding asserted)')
    # 2) sigma machine: synthetic high-rank colour config (10-dim) + size config (2-dim)
    k_c, dd = 11, 96
    col_base = rng.normal(0, 1, (k_c, dd))                    # 10-dim after centering
    q = np.linalg.qr(rng.normal(size=(dd, dd)))[0]
    rot = np.eye(dd); rot[:2, :2] = [[.8, -.6], [.6, .8]]
    Xa_c = np.repeat(col_base, 6, axis=0) + rng.normal(0, .05, (66, dd))
    Xb_c = np.repeat((col_base @ rot.T), 6, axis=0) + rng.normal(0, .05, (66, dd))
    y = np.repeat(np.arange(k_c), 6)
    Ca = centroids(Xa_c, y, list(range(k_c))); Ca -= Ca.mean(0, keepdims=True)
    Cb = centroids(Xb_c, y, list(range(k_c))); Cb -= Cb.mean(0, keepdims=True)
    sc, r = sig_ratio(Ca, Cb)
    assert sc >= SIG_GATE and r <= 22, (sc, r)
    # size config: 3 classes -> rank 2 -> sigma ratio meaningful and high
    k_s = 3
    sz_base = rng.normal(0, 1, (k_s, dd))
    Xa_s = np.repeat(sz_base, 22, axis=0) + rng.normal(0, .05, (66, dd))
    Xb_s = np.repeat(sz_base @ rot.T, 22, axis=0) + rng.normal(0, .05, (66, dd))
    y_s = np.repeat(np.arange(k_s), 22)
    Ca2 = centroids(Xa_s, y_s, list(range(k_s))); Ca2 -= Ca2.mean(0, keepdims=True)
    Cb2 = centroids(Xb_s, y_s, list(range(k_s))); Cb2 -= Cb2.mean(0, keepdims=True)
    ss, r2 = sig_ratio(Ca2, Cb2)
    assert ss >= SIG_GATE and r2 <= 4, (ss, r2)  # concat of two rank-2 centred arms = 4
    # flat case: axis-dominant (1-dim) configuration -> cross-cov rank 1 -> ratio ~0
    e1 = rng.normal(size=dd); e1 /= np.linalg.norm(e1)
    coords = rng.normal(0, 1, (k_c, 1))
    Xa_f = np.repeat(coords * e1[None, :], 6, axis=0) + rng.normal(0, .05, (66, dd))
    y_f = np.repeat(np.arange(k_c), 6)
    Ca_f = centroids(Xa_f, y_f, list(range(k_c))); Ca_f -= Ca_f.mean(0, keepdims=True)
    sf, rf = sig_ratio(Ca_f.copy(), Ca_f.copy())
    assert sf < 0.05, (sf, rf)
    print(f'SELFTEST-2 sigma machine ok (color={sc:.4f} r={r}, size={ss:.4f} r={r2}, flat={sf:.4f})')
    # 3) verdict branches lazy
    for a, b, want in [(0.4, 0.4, 'HRANK-READY'), (0.4, 0.1, 'HRANK-WEAK'), (0.1, 0.4, 'HRANK-FLAT'), (0.1, 0.1, 'HRANK-FLAT')]:
        v = verdict_from(a, b)
        assert v == want, (a, b, v)
        assert isinstance(report(v, a, b, .1, .1), str)
    print('SELFTEST-3 verdict branches ok')
    # 4) tokenizer roundtrip on 8 prompts (tokenizer only, no model load)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(FOLDER, local_files_only=True, trust_remote_code=True)
    for r in rows[::33]:
        ids = tok.encode(r['prompt'], add_special_tokens=False)
        back = tok.decode(ids, skip_special_tokens=True)
        assert back == r['prompt'], (r['prompt'], back)
    print('SELFTEST-4 tokenizer roundtrip ok (8 rows)')
    print('P3I-SELFTEST-OK')


def analyse(H, rows, smoke=False):
    """Frozen validation analysis: main gate at the last block output (L39)
    on the MAIN_ARMS pair; profile layers L0/L20/L39."""
    color_classes, size_classes = list(COLORS), list(SIZES)
    res = {}
    for L in LAYERS_PROFILE:
        key = LAYER_KEY[L]
        sc_, rc = sig_ratio(*attr_config(H, rows, 'color', color_classes, *MAIN_ARMS, key))
        ss_, rs = sig_ratio(*attr_config(H, rows, 'size', size_classes, *MAIN_ARMS, key))
        res[f'L{L}'] = dict(color_sig=None if sc_ is None else round(sc_, 4), color_r=rc,
                            size_sig=None if ss_ is None else round(ss_, 4), size_r=rs)
        print(f"L{L}: color sig2/sig1={sc_} (r={rc}), size={ss_} (r={rs})", flush=True)
    # secondary arm pairs (profile only, D6 alternative)
    sec = {}
    for arms in (('color', 'size'), ('color', 'texture')):
        sc2, _ = sig_ratio(*attr_config(H, rows, 'color', color_classes, *arms, 40))
        sec['+'.join(arms)] = round(sc2, 4)
    # texture 1-dim energy profile (not gated)
    Ca_t, Cb_t = attr_config(H, rows, 'texture', list(TEXTURES), *MAIN_ARMS, 40)
    e = float((Ca_t @ Cb_t.T).sum() ** 2 / ((Ca_t ** 2).sum() * (Cb_t ** 2).sum()))
    # same-item cross-ask cosine at last layer
    X = H['H_L40']
    cs = []
    for it in {r['item_id'] for r in rows}:
        vs = [X[i] for i, r in enumerate(rows) if r['item_id'] == it and r['ask'] in MAIN_ARMS]
        if len(vs) == 2:
            cs.append(float(vs[0] @ vs[1] / (np.linalg.norm(vs[0]) * np.linalg.norm(vs[1]))))
    print(f"secondary pairs {sec}; texture energy={e:.4f}; cross-ask cos={np.mean(cs):.4f}", flush=True)
    return res, sec, round(e, 4), round(float(np.mean(cs)), 4)


def main(smoke=False):
    rows = gen_material_v2()
    if smoke:
        # item idx % 3 != 2 -> 44 items x 4 asks = 176 rows; covers all 11
        # colours (4 items each), all sizes (s0/s1/s2) and textures
        keep = {r['item_id'] for i, r in enumerate(rows) if (i // 4) % 3 != 2}
        rows = [r for r in rows if r['item_id'] in keep]
    model = Engine()
    try:
        # tokenizer roundtrip gate inside GPU run (frozen: 8 rows)
        for r in rows[::max(1, len(rows) // 8)]:
            back = model.tok.decode(model.tok.encode(r['prompt'], add_special_tokens=False),
                                    skip_special_tokens=True)
            assert back == r['prompt']
        for r in rows:
            r['input_ids'] = model.tok.encode(r['prompt'], add_special_tokens=False)
        with forward_all_layers(model, rows, collect_logits=not smoke) as (H, LG):
            out_dir = OUT
            out_dir.mkdir(parents=True, exist_ok=True)
            arrays = {f'H_L{b}': np.concatenate(h, axis=0).astype(np.float32)
                      for b, h in enumerate(H)}
            arrays['LOGITS'] = np.concatenate(LG, axis=0) if LG else np.zeros((len(rows), 1), np.float16)
            np.savez(out_dir / ('smoke_activations.npz' if smoke else 'activations.npz'), **arrays)
            meta = [dict(item_id=r['item_id'], ask=r['ask'], color=r['color'],
                         size=r['size'], texture=r['texture'], noun=r['noun'],
                         prompt=r['prompt']) for r in rows]
            (out_dir / ('smoke_meta.jsonl' if smoke else 'meta.jsonl')).write_text(
                '\n'.join(json.dumps(x, ensure_ascii=False) for x in meta) + '\n', encoding='utf-8')
        prof, sec, tex_e, xcos = analyse(arrays, rows, smoke)
        sig_c, sig_s = prof['L39']['color_sig'], prof['L39']['size_sig']
        mc, ms = (sig_c - SIG_GATE) / SIG_GATE, (sig_s - SIG_GATE) / SIG_GATE
        vname = verdict_from(sig_c, sig_s)
        vmsg = report(vname, sig_c, sig_s, mc, ms)
        eclass = 'E1' if vname != 'MIXED' else 'D16'
        ver = dict(verdict=vname, e_class=eclass, msg=vmsg, smoke=smoke,
                   detail=dict(profile=prof, secondary_pairs=sec, texture_energy=tex_e,
                               cross_ask_cos=xcos, n_rows=len(rows)),
                   prereg='COLOUR_P3I_GLM9_HRANK_COLLECT_PREREG_v1.md',
                   upstream='P3g (3848) material design; P3h (3849) PLANE-FREE -> high-rank necessity',
                   next_step='READY -> 骨架/扰动场三因子分解与坐标架重检；FLAT -> 检验名词-属性绑定表征')
        (out_dir / ('smoke_report.json' if smoke else 'report.json')).write_text(
            json.dumps(ver, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
        print('P3I-VERDICT:', vname, flush=True)
        print(vmsg, flush=True)
        print('p3i done ->', out_dir / ('smoke_report.json' if smoke else 'report.json'), flush=True)
    finally:
        model.close()
        gc.collect()


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'main'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    else:
        main()
