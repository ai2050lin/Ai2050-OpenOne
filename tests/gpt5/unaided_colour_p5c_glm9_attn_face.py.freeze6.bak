# -*- coding: utf-8 -*-
"""P5c (Phase 3861): GLM-9B attention face — per-head QK matching spectrum
across asks + KV span blocking.

P5a showed the pathway-band neuron backbone's W_down readout carries the colour
config (M3 14-20 sigma) while the storage band readout is absent (0.8-2.1):
what WRITES the storage-band geometry and how is the answer RETRIEVED?
Candidate channel = attention (QK matching + V carrying). This round:
  Pass A  per-head answer-position attention mass on token spans (grounding
          color/size/texture value words, asked attribute name, noun), cross-ask
          advantage with within-item ask-permutation nulls; dom profile picks
          the blocking windows (R-MET-56, windows frozen before Pass B launch).
  Pass B  KV span blocking: mask the answer row's attention to the asked value
          span at the chosen blocks (arms: asked / other / rand spans, sham
          window), full re-run per arm (P3l machine); margin/flip scoring on
          the asked attribute's value-token logits.
Verdicts: RETRIEVAL-VIA-ATTENTION / ATTENTION-BYPASS / NO-ASK-LOCKED-HEADS /
MIXED. Prereg: COLOUR_P5C_GLM9_ATTN_FACE_PREREG_v1.md
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

from kv_bf_glm9 import Engine, HEAD_DIM  # noqa: E402
from unaided_colour_p3i_glm9_hrank_collect import gen_material_v2  # noqa: E402

OUT = REPO / 'tests/gpt5/result/unaided_colour_p5c_glm9_attn_face'
SEED = 38611
BATCH = 12
N_BLOCKS = 40
BLOCKS_A = (8, 12, 16, 20, 24, 28, 32, 36, 38)
SINGLE_ASKS = ('color', 'size', 'texture')
N_PERM = 200
GATE = 3.0
COLORS = ['black', 'white', 'red', 'green', 'blue', 'yellow', 'purple',
          'orange', 'brown', 'pink', 'gray']
SIZES = ['small', 'medium', 'large']
TEXTURES = ['metal', 'wood']


# ---------- span machine (CPU, fast tokenizer offsets) ----------

def char_occurrences(prompt, word, lo=0, hi=None):
    """All [a, b) char spans of `word` (word-boundary, space-prefixed match)."""
    if hi is None:
        hi = len(prompt)
    out, start = [], lo
    pat = ' ' + word
    while True:
        j = prompt.find(pat, start, hi)
        if j < 0:
            break
        out.append((j + 1, j + 1 + len(word)))
        start = j + 1
    return out


def token_span(offs, a, b):
    return [i for i, (x, y) in enumerate(offs) if x < b and y > a]


_TOK = None


def get_tok():
    global _TOK
    if _TOK is None:
        from transformers import AutoTokenizer
        _TOK = AutoTokenizer.from_pretrained('models/hf/glm4-9b-chat-hf',
                                             local_files_only=True, trust_remote_code=True)
    return _TOK


def spans_for_row(prompt, ask):
    """Token-level spans via offset mapping. Returns dict of lists (may be empty)."""
    qpos = prompt.find('Question:')
    assert qpos > 0, prompt
    tok = get_tok()
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    offs = enc['offset_mapping']
    parts = prompt.split()
    color, size, texture, noun = parts[4], parts[5], parts[6], parts[1]
    assert prompt.startswith(f'The {noun} is a {color} {size} {texture} object.'), prompt
    sp = {}
    for name, word in (('ground_color', color), ('ground_size', size),
                       ('ground_texture', texture)):
        idx = []
        for a, b in char_occurrences(prompt, word, 0, qpos):
            idx += token_span(offs, a, b)
        sp[name] = sorted(set(idx))
    names = {'color': 'color', 'size': 'size', 'texture': 'texture'}
    if ask == 'combined':
        an = []
        for w in ('color', 'size', 'texture'):
            for a, b in char_occurrences(prompt, w, qpos):
                an += token_span(offs, a, b)
        sp['attr_name'] = sorted(set(an))
    else:
        w = names[ask]
        sp['attr_name'] = sorted(set(sum(
            [token_span(offs, a, b) for a, b in char_occurrences(prompt, w, qpos)], [])))
    idx = []
    for a, b in char_occurrences(prompt, noun):
        idx += token_span(offs, a, b)
    sp['noun'] = sorted(set(idx))
    return sp


# ---------- Pass A: attention capture ----------

def forward_attn_capture(model, rows, blocks):
    """Full forward; capture answer-row attention probs (n, heads, width) at the
    given blocks (manual GQA-expanded scores, identical masking)."""
    t = model.t
    prompts = [r['prompt'] for r in rows]
    P = {b: [] for b in blocks}
    wmax = 0
    with t.no_grad():
        for st in range(0, len(prompts), BATCH):
            ids, vb, pos, mask = None, None, None, None
            ids_list = [model.tok.encode(p, add_special_tokens=False) for p in prompts[st:st + BATCH]]
            width = ((max(len(x) for x in ids_list) + 7) // 8) * 8
            n = len(ids_list)
            ids = t.full((n, width), model.tok.pad_token_id, dtype=t.long, device='cuda')
            vb = t.zeros((n, width), dtype=t.bool, device='cuda')
            for i, x in enumerate(ids_list):
                ids[i, -len(x):] = t.tensor(x, device='cuda')
                vb[i, -len(x):] = True
            pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
            mask = vb[:, None, None, :] & t.ones(width, width, dtype=t.bool, device='cuda').tril()
            xb = model.decoder.embed_tokens(ids)
            ang = model.rope(xb.cuda(), pos)
            xb = xb.cuda()
            for b in range(N_BLOCKS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    k_exp = k.repeat_interleave(model.groups, dim=1)
                    sc = (q * HEAD_DIM ** -0.5) @ k_exp.transpose(-1, -2)
                    sc = sc.masked_fill(~mask, t.finfo(sc.dtype).min)
                    pr = t.softmax(sc, dim=-1)
                    if b in blocks:
                        P[b].append(pr[:, :, -1].detach().float().cpu().numpy())
                    z = model.attention(layer, q, k, v, mask).reshape_as(xb)
                    p = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(p)
                    hh = model.mlp_hidden(layer, h)
                    xb = p + layer.mlp.down_proj(hh)
            wmax = max(wmax, width)
            print(f'attn packet {st // BATCH + 1}/{(len(prompts) + BATCH - 1) // BATCH}',
                  flush=True)
    out = {}
    for b, v in P.items():
        wprev = v[0].shape[2]
        pad = [np.pad(a, ((0, 0), (0, 0), (0, wmax - wprev))) for a in v]
        out[b] = np.concatenate(pad, 0)
    return out


def span_mass(P_b, spans_by_row, names, n_toks):
    """(n, heads) mass summed over the span tokens for each row.
    spans are in sequence coordinates; P_b columns are padded (left-padded
    batches): column = seq_index + (width - n_tok)."""
    n, heads, width = P_b.shape
    M = np.zeros((n, heads), dtype=np.float64)
    for i in range(n):
        off = width - int(n_toks[i])
        toks = sorted(set(sum([spans_by_row[i][nm] for nm in names], [])))
        toks = [j + off for j in toks if j + off < width]
        if toks:
            M[i] = P_b[i][:, toks].sum(-1)
    return M


# ---------- Pass A analysis ----------

def pass_a_analysis(P, rows, n_perm, n_toks):
    """Per block, per head: asked-advantage over single-ask rows + permutation
    null (within-item permutation of the 3 single-ask labels)."""
    rng = np.random.default_rng(SEED + 1)
    idx3 = [i for i, r in enumerate(rows) if r['ask'] in SINGLE_ASKS]
    val_key = {'color': 'ground_color', 'size': 'ground_size', 'texture': 'ground_texture'}
    other = {'color': ('size', 'texture'),
             'size': ('color', 'texture'),
             'texture': ('color', 'size')}
    out = {}
    for b in sorted(P):
        Pb = P[b]
        Mv = {k: span_mass(Pb, [r['_spans'] for r in rows], (val_key[k],), n_toks)
              for k in SINGLE_ASKS}          # value spans
        ask_arr = np.array([rows[i]['ask'] for i in idx3])
        A = np.zeros((len(idx3), Pb.shape[1]))
        for j, i in enumerate(idx3):
            a = rows[i]['ask']
            A[j] = Mv[a][i] - np.mean([Mv[o][i] for o in other[a]], axis=0)
        stat = A.mean(0)                   # (heads,)
        null = np.zeros((n_perm, Pb.shape[1]))
        for pi in range(n_perm):
            Ap = np.zeros_like(A)
            by_item = {}
            for j, i in enumerate(idx3):
                by_item.setdefault(rows[i]['item_id'], []).append(j)
            for iid, js in by_item.items():
                labs = [rows[idx3[j]]['ask'] for j in js]
                pl = rng.permutation(len(js))
                for k, j in enumerate(js):
                    a = labs[pl[k]]
                    Ap[j] = Mv[a][idx3[j]] - np.mean(
                        [Mv[o][idx3[j]] for o in other[a]], axis=0)
            null[pi] = Ap.mean(0)
        nm, ns = null.mean(0), null.std(0) + 1e-12
        adj = (stat - nm) / ns
        # dom profile: asked value span mass, mean over rows & heads
        dom = float(np.mean([Mv[rows[i]['ask']][i].mean() for i in idx3]))
        out[b] = dict(stat_mean=round(float(stat.mean()), 6),
                      adj_max=round(float(adj.max()), 2),
                      adj_head=int(adj.argmax()),
                      adj_top=sorted([(round(float(a), 1), h) for h, a in enumerate(adj)],
                                     reverse=True)[:8],
                      dom=round(dom, 6))
        print(f'PassA L{b}: adj_max={out[b]["adj_max"]} (head {out[b]["adj_head"]}) '
              f'dom={dom:.4f}', flush=True)
    return out


def pick_windows(pa, rows):
    """Data-driven windows frozen before Pass B: top-2 dom blocks + lowest-dom
    sham, among BLOCKS_A."""
    doms = {b: pa[b]['dom'] for b in BLOCKS_A}
    order = sorted(BLOCKS_A, key=lambda b: -doms[b])
    wins = order[:2]
    sham = order[-1]
    return sorted(wins), sham


# ---------- Pass B: KV span blocking ----------

def forward_block_span(model, rows, b_block, span_kind, rand_spans, attr_by_row, n_toks):
    """Base-protocol forward but at block b_block the answer row's attention to
    the chosen span is masked out. span_kind: 'asked' | 'other' | 'rand'.
    Returns last-position logits (n, vocab)."""
    t = model.t
    prompts = [r['prompt'] for r in rows]
    LG = []
    with t.no_grad():
        for st in range(0, len(prompts), BATCH):
            ids_list = [model.tok.encode(p, add_special_tokens=False) for p in prompts[st:st + BATCH]]
            width = ((max(len(x) for x in ids_list) + 7) // 8) * 8
            n = len(ids_list)
            ids = t.full((n, width), model.tok.pad_token_id, dtype=t.long, device='cuda')
            vb = t.zeros((n, width), dtype=t.bool, device='cuda')
            for i, x in enumerate(ids_list):
                ids[i, -len(x):] = t.tensor(x, device='cuda')
                vb[i, -len(x):] = True
            pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
            mask = vb[:, None, None, :] & t.ones(width, width, dtype=t.bool, device='cuda').tril()
            xb = model.decoder.embed_tokens(ids)
            ang = model.rope(xb.cuda(), pos)
            xb = xb.cuda()
            for b in range(N_BLOCKS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    if b == b_block:
                        for i in range(n):
                            g = st + i
                            if attr_by_row[g] is None:
                                continue
                            if span_kind == 'asked':
                                toks = attr_by_row[g]['asked_value']
                            elif span_kind == 'other':
                                toks = attr_by_row[g]['other_values']
                            else:
                                toks = rand_spans[g]
                            off = width - int(n_toks[g])
                            toks = [j + off for j in toks if j + off < width]
                            if toks:
                                mask[i, 0, -1, toks] = False
                    z = model.attention(layer, q, k, v, mask).reshape_as(xb)
                    p = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(p)
                    hh = model.mlp_hidden(layer, h)
                    xb = p + layer.mlp.down_proj(hh)
            lg = model.model.lm_head(model.decoder.norm(xb))
            LG.append(lg[:, -1].detach().cpu().float().numpy())
            print(f'block[{b_block}:{span_kind}] packet '
                  f'{st // BATCH + 1}/{(len(prompts) + BATCH - 1) // BATCH}', flush=True)
    return np.concatenate(LG, 0)


def forward_base(model, rows):
    t = model.t
    prompts = [r['prompt'] for r in rows]
    LG = []
    with t.no_grad():
        for st in range(0, len(prompts), BATCH):
            ids_list = [model.tok.encode(p, add_special_tokens=False) for p in prompts[st:st + BATCH]]
            width = ((max(len(x) for x in ids_list) + 7) // 8) * 8
            n = len(ids_list)
            ids = t.full((n, width), model.tok.pad_token_id, dtype=t.long, device='cuda')
            vb = t.zeros((n, width), dtype=t.bool, device='cuda')
            for i, x in enumerate(ids_list):
                ids[i, -len(x):] = t.tensor(x, device='cuda')
                vb[i, -len(x):] = True
            pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
            mask = vb[:, None, None, :] & t.ones(width, width, dtype=t.bool, device='cuda').tril()
            xb = model.decoder.embed_tokens(ids)
            ang = model.rope(xb.cuda(), pos)
            xb = xb.cuda()
            xb = forward_blocks_ref(model, xb, ang, mask, 0, N_BLOCKS)
            lg = model.model.lm_head(model.decoder.norm(xb))
            LG.append(lg[:, -1].detach().cpu().float().numpy())
            print(f'base packet {st // BATCH + 1}/{(len(prompts) + BATCH - 1) // BATCH}',
                  flush=True)
    return np.concatenate(LG, 0)


def forward_blocks_ref(model, xb, ang, mask, b0, b1):
    for b in range(b0, b1):
        with model.block(b) as layer:
            q, k, v = model.qkv(layer, xb, ang)
            z = model.attention(layer, q, k, v, mask).reshape_as(xb)
            p = xb + layer.self_attn.o_proj(z)
            h = layer.post_attention_layernorm(p)
            hh = model.mlp_hidden(layer, h)
            xb = p + layer.mlp.down_proj(hh)
    return xb


def attr_values(row):
    """Per-row asked value word, other value words, and value token ids."""
    parts = row['prompt'].split()
    noun, color, size, texture = parts[1], parts[4], parts[5], parts[6]
    vals = {'color': color, 'size': size, 'texture': texture}
    a = row['ask']
    if a == 'combined':
        return None                     # Pass B restricted to single asks
    others = [vals[k] for k in SINGLE_ASKS if k != a]
    return dict(asked_val=vals[a], other_vals=others, attr=a)


def build_attr_by_row(rows, spans_all):
    """Combine token spans with asked/other semantics + word-token id table."""
    out = []
    for i, r in enumerate(rows):
        av = attr_values(r)
        if av is None:
            out.append(None)
            continue
        val_key = {'color': 'ground_color', 'size': 'ground_size',
                   'texture': 'ground_texture'}
        okeys = {'color': ('ground_size', 'ground_texture'),
                 'size': ('ground_color', 'ground_texture'),
                 'texture': ('ground_color', 'ground_size')}
        asked = spans_all[i][val_key[av['attr']]]
        other = sorted(set(sum([spans_all[i][k] for k in okeys[av['attr']]], [])))
        out.append(dict(asked_value=asked, other_values=other, attr=av['attr'],
                        asked_val=av['asked_val'], other_vals=av['other_vals']))
    return out


def rand_span_machine(rows, spans_all, n_toks, rng):
    """Random contiguous span, same length as the asked span, inside the valid
    token region, excluding the last 4 positions."""
    val_key = {'color': 'ground_color', 'size': 'ground_size',
               'texture': 'ground_texture'}
    out = []
    for i, r in enumerate(rows):
        av = attr_values(r)
        if av is None:
            out.append([])
            continue
        asked = spans_all[i][val_key[av['attr']]]
        L = max(1, len(asked))
        hi = int(n_toks[i]) - 4
        s = int(rng.integers(0, max(1, hi - L + 1)))
        out.append(list(range(s, s + L)))
    return out


# ---------- scoring ----------

def word_token_ids(model):
    tab = {}
    for w in COLORS + SIZES + TEXTURES:
        ids = model.tok.encode(' ' + w, add_special_tokens=False)
        assert len(ids) == 1, (w, ids)
        tab[w] = ids[0]
    return tab


def score_block(LG, LG_base, rows, tab):
    """Pooled over single-ask rows: margin change and flip for the asked value.
    margin = lg[val] - mean(lg[same-category other values])."""
    cats = {'color': COLORS, 'size': SIZES, 'texture': TEXTURES}
    dfs, fls = [], []
    for i, r in enumerate(rows):
        if r['ask'] not in SINGLE_ASKS:
            continue
        av = attr_values(r)
        cat = cats[av['attr']]
        val_id = tab[av['asked_val']]
        others = [tab[w] for w in cat if w != av['asked_val']]
        m_p = LG[i, val_id] - np.mean([LG[i, o] for o in others])
        m_b = LG_base[i, val_id] - np.mean([LG_base[i, o] for o in others])
        dfs.append(float(m_p - m_b))
        fls.append(int(int(np.argmax(LG[i, [tab[w] for w in cat]])) !=
                       int(np.argmax(LG_base[i, [tab[w] for w in cat]]))))
    return dict(med=round(float(np.median(dfs)), 6),
                sd=round(float(np.std(dfs, ddof=1)), 6),
                flip=round(float(np.mean(fls)), 6), dfs=dfs)


def gate_pass_b(sc_asked, sc_rand, sc_sham):
    """Blocking REMOVES information: the asked-span block must DROP the margin
    relative to the rand control (adj_drop >= GATE) and flip the argmax more
    than both controls (v1.1, direction fixed from smoke)."""
    adj = (sc_rand['med'] - sc_asked['med']) / max(sc_rand['sd'], 1e-12)
    passed = bool(adj >= GATE and
                  sc_asked['flip'] > max(sc_sham['flip'], sc_rand['flip']))
    return passed, round(adj, 3)


# ---------- verdict ----------

def verdict_from(pa_pass, pb_pass):
    if pa_pass and pb_pass:
        return 'RETRIEVAL-VIA-ATTENTION'
    if pa_pass and not pb_pass:
        return 'ATTENTION-BYPASS'
    if not pa_pass:
        return 'NO-ASK-LOCKED-HEADS'
    return 'MIXED'


def report(vname, pa, pb, wins, sham, smoke):
    if vname == 'RETRIEVAL-VIA-ATTENTION':
        msg = ('RETRIEVAL-VIA-ATTENTION（E2）：ask 锁定头存在且遮蔽 asked value span '
               '改变行为——答案直接经注意力从词位检索，投递通道=KV 匹配。')
    elif vname == 'ATTENTION-BYPASS':
        msg = ('ATTENTION-BYPASS（E2）：ask 锁定头存在但全部阻断窗不过门——头看词位而 '
               '答案不依赖该检索；写入经注意力、读出经 MLP 骨干（与 P5a/b 一致）。')
    elif vname == 'NO-ASK-LOCKED-HEADS':
        msg = ('NO-ASK-LOCKED-HEADS（E1 部分）：无 ask 锁定头——词位注意不按被问属性'
               '组织，投递通道假设需要重新定位。')
    else:
        msg = 'MIXED（D16）：门结果部分成立，如实并列。'
    return dict(verdict=vname, e_class='E2' if vname != 'NO-ASK-LOCKED-HEADS' else 'E1',
                msg=msg, smoke=smoke, phase=3861,
                prereg='COLOUR_P5C_GLM9_ATTN_FACE_PREREG_v1.1.md',
                windows=list(wins), sham=sham, pass_a=pa, pass_b=pb)


# ---------- selftest ----------

def selftest():
    rng = np.random.default_rng(SEED)
    # 1) span machine on a known prompt
    p = ('The kont is a black small metal object. '
         'Question: What color is the kont? Answer:')
    sp = spans_for_row(p, 'color')
    assert sp['ground_color'] == [4], sp['ground_color']
    assert sp['ground_size'] == [5] and sp['ground_texture'] == [6]
    assert sp['attr_name'] == [12], sp['attr_name']
    assert sp['noun'] == [1, 15], sp['noun']
    sp2 = spans_for_row(p, 'combined')
    assert sp2['attr_name'] == [12], sp2['attr_name']
    print('SELFTEST-1 span machine ok', flush=True)
    # 2) GQA expansion identity (small torch)
    import torch
    t = torch
    k = t.arange(8.).reshape(1, 2, 4, 1)      # (1, kv=2, w, 1)
    kx = k.repeat_interleave(4, dim=1)        # groups=4 -> 8 heads
    for h in range(8):
        assert t.equal(kx[0, h], k[0, h // 4])
    q = t.ones(1, 8, 4, 1)
    sc = (q * 0.5) @ kx.transpose(-1, -2)
    assert sc.shape == (1, 8, 4, 4) and t.isfinite(sc).all()
    pr = t.softmax(sc.masked_fill(t.zeros(1, 1, 4, 4, dtype=t.bool), -1e9), dim=-1)
    assert t.allclose(pr.sum(-1), t.ones(1, 8, 4))
    print('SELFTEST-2 GQA expansion + softmax ok', flush=True)
    # 3) mask row edit: only answer row affected
    m = t.ones(2, 1, 5, 5, dtype=t.bool).tril()
    m2 = m.clone()
    m2[0, 0, -1, [1, 2]] = False
    assert m2[0, 0, -1, 1] == False and m2[0, 0, 3, 1] == True
    assert m2[1, 0, -1, 1] == True and t.equal(m2[0, 0, :4], m[0, 0, :4])
    print('SELFTEST-3 mask row edit ok', flush=True)
    # 4) verdict branches
    assert verdict_from(True, True) == 'RETRIEVAL-VIA-ATTENTION'
    assert verdict_from(True, False) == 'ATTENTION-BYPASS'
    assert verdict_from(False, False) == 'NO-ASK-LOCKED-HEADS'
    assert isinstance(report('MIXED', {}, {}, (20, 24), 8, True), dict)
    print('SELFTEST-4 verdict branches ok', flush=True)
    # 5) materials + spans non-empty on every row
    rows = gen_material_v2()
    assert len(rows) == 264
    for r in rows[::40]:
        sp = spans_for_row(r['prompt'], r['ask'])
        for k in ('ground_color', 'ground_size', 'ground_texture', 'attr_name', 'noun'):
            assert sp[k], (r['prompt'], k)
    print('SELFTEST-5 materials + spans ok', flush=True)
    # 6) scoring machinery on synthetic logits
    tab = {w: 100 + j for j, w in enumerate(COLORS + SIZES + TEXTURES)}
    rows = gen_material_v2()[:8]
    LG = np.zeros((8, 300)); LGb = np.zeros((8, 300))
    r0 = rows[0]
    av = attr_values(r0)
    assert av is not None and av['attr'] == 'color'
    LG[0, tab[r0['color']]] = 10.0
    sc = score_block(LG, LGb, rows, tab)
    assert sc['dfs'][0] > 0 and 0.0 <= sc['flip'] <= 1.0
    passed, adj = gate_pass_b(dict(med=-1.0, sd=0.1, flip=0.5),
                              dict(med=0.0, sd=0.1, flip=0.1),
                              dict(med=0.0, flip=0.0))
    assert passed and adj >= 3
    notp, _ = gate_pass_b(dict(med=1.0, sd=0.1, flip=0.5),
                          dict(med=0.0, sd=0.1, flip=0.1),
                          dict(med=0.0, flip=0.0))
    assert not notp
    print('SELFTEST-6 scoring machinery ok', flush=True)
    # 7) pad-offset regression: spans in sequence coords, P in padded columns
    # synthetic: width 8, n_tok 5 -> offset 3; token 4 -> column 7
    Pb2 = np.zeros((1, 3, 8), dtype=np.float32)
    Pb2[0, :, 7] = 2.0
    M = span_mass(Pb2, [{'ground_color': [4]}], ('ground_color',), [5])
    assert np.allclose(M[0], 2.0), M
    M0 = span_mass(Pb2, [{'ground_color': [1]}], ('ground_color',), [5])
    assert np.allclose(M0[0], 0.0), M0
    print('SELFTEST-7 pad-offset mass regression ok', flush=True)
    print('P5C-SELFTEST-OK', flush=True)


# ---------- smoke / main ----------

def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = gen_material_v2()
    if smoke:
        keep = {r['item_id'] for i, r in enumerate(rows) if (i // 4) % 8 == 0}
        rows = [r for r in rows if r['item_id'] in keep]
    n_perm = 30 if smoke else N_PERM
    for r in rows:
        r['_spans'] = spans_for_row(r['prompt'], r['ask'])
    model = Engine()
    try:
        tab = word_token_ids(model)
        print('== Pass A: attention capture ==', flush=True)
        tok = get_tok()
        n_toks = [len(tok(r['prompt'], add_special_tokens=False)['input_ids'])
                  for r in rows]
        P = forward_attn_capture(model, rows, BLOCKS_A)
        pa = pass_a_analysis(P, rows, n_perm, n_toks)
        pa_pass = any(pa[b]['adj_max'] >= GATE for b in pa)
        wins, sham = pick_windows(pa, rows)
        print(f'windows={wins} sham={sham} pa_pass={pa_pass}', flush=True)
        print('== Pass B: KV span blocking ==', flush=True)
        LG_base = forward_base(model, rows)
        spans_all = [r['_spans'] for r in rows]
        attr_by_row = build_attr_by_row(rows, spans_all)
        rng = np.random.default_rng(SEED + 7)
        rand_spans = rand_span_machine(rows, spans_all, n_toks, rng)
        pb, raw = {}, {}
        arms = [(w, 'asked') for w in wins] + [(w, 'other') for w in wins] + \
               [(w, 'rand') for w in wins] + [(sham, 'asked')]
        for w, kind in arms:
            LG = forward_block_span(model, rows, w, kind, rand_spans, attr_by_row, n_toks)
            raw[f'L{w}:{kind}'] = LG
        for w in wins:
            sc_a = score_block(raw[f'L{w}:asked'], LG_base, rows, tab)
            sc_o = score_block(raw[f'L{w}:other'], LG_base, rows, tab)
            sc_r = score_block(raw[f'L{w}:rand'], LG_base, rows, tab)
            sc_sh = score_block(raw[f'L{sham}:asked'], LG_base, rows, tab)
            passed, adj = gate_pass_b(sc_a, sc_r, sc_sh)
            pb[w] = dict(passed=passed, adj=adj,
                         med_asked=sc_a['med'], med_rand=sc_r['med'],
                         med_other=sc_o['med'], flip_asked=sc_a['flip'],
                         flip_rand=sc_r['flip'], flip_other=sc_o['flip'],
                         flip_sham=sc_sh['flip'])
            print(f'PassB L{w}: adj={adj} med_a={sc_a["med"]} med_r={sc_r["med"]} '
                  f'flip_a={sc_a["flip"]} flip_r={sc_r["flip"]} '
                  f'flip_o={sc_o["flip"]} flip_sham={sc_sh["flip"]}', flush=True)
        pb_pass = any(pb[w]['passed'] for w in pb)
        vname = verdict_from(pa_pass, pb_pass)
        body = report(vname, pa, pb, wins, sham, smoke)
        tag = 'smoke_' if smoke else ''
        (OUT / f'{tag}report.json').write_text(
            json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
        print(f'VERDICT: {vname}', flush=True)
        print(f"GATES: pa_pass={pa_pass} pb_windows="
              f"{[w for w in pb if pb[w]['passed']]}", flush=True)
        return body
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
