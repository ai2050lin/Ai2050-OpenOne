# -*- coding: utf-8 -*-
"""P6ac (3938): what carries fewshot suppression — template syntax,
content semantics, or mere token set? Four prefix arms on TRUE_L1
material; supp profile per arm. Prereg P6AC_TEMPLATE_SUPP_PREREG_v1.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from kv_bf_glm9 import Engine                                    # noqa: E402
import p6x_mlp_carrier as p6x                                    # noqa: E402
import p6y_att_supply as p6y                                     # noqa: E402
import p6c_isa_expanded as p6cA                                  # noqa: E402
import p6h_seed_replication as p6hB                              # noqa: E402

OUT = Path('tests/gpt5/result/p6ac_template_supp')
PROFILE_BLOCKS = p6y.PROFILE_BLOCKS
INERT_GATE = 0.02
DROP_GATE = 0.03
SHUF_SEED = 39381
JUDGE_BLOCKS = (4, 8, 12)

SWAP_MAP_A = {'香蕉': '苹果', '沙发': '衣柜',
              '水果': '蔬菜', '家具': '电器'}
SWAP_MAP_B = {'章鱼': '海星', '台灯': '毛毯',
              '动物': '植物', '家具': '器具'}
VOCABS = (('A', p6cA), ('B', p6hB))


def swap_prefix(fs, swap_map):
    out = fs
    for k, v in swap_map.items():
        assert k in out, k
        out = out.replace(k, v)
    for k in swap_map:
        assert k not in out, k
    return out


def shuf_prefix(model, fs):
    """SHUF arm: token-id shuffle, string path only when round-trip is
    lossless; otherwise returns None and caller uses ids path (prereg
    v2 appendix: decode->encode is non-injective, BPE re-merges)."""
    ids = model.tok.encode(fs, add_special_tokens=False)
    rng = np.random.default_rng(SHUF_SEED)
    shuf = [int(ids[i]) for i in rng.permutation(len(ids))]
    s = model.tok.decode(shuf)
    back = model.tok.encode(s, add_special_tokens=False)
    if back == shuf:
        return s, None
    return None, shuf


def capture_ids(model, ids_list, spans_list, labels, blocks):
    """AM-only span capture from raw token ids (no string encode).
    Copy of p6x.forward_cap loop, need_full=False path."""
    t = model.t
    n = len(ids_list)
    widths = [len(x) for x in ids_list]
    width = ((max(widths) + 7) // 8) * 8
    caps_raw = {}
    with t.no_grad():
        for st in range(0, n, p6x.BATCH):
            chunk = list(range(st, min(st + p6x.BATCH, n)))
            nn = len(chunk)
            ids = t.full((nn, width), model.tok.pad_token_id,
                         dtype=t.long, device='cuda')
            vb = t.zeros((nn, width), dtype=t.bool, device='cuda')
            for i, x in enumerate([ids_list[i] for i in chunk]):
                ids[i, -len(x):] = t.tensor(x, device='cuda')
                vb[i, -len(x):] = True
            pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
            mask = vb[:, None, None, :] & t.ones(
                width, width, dtype=t.bool, device='cuda').tril()
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            w0s = [width - widths[i] for i in chunk]
            pos_idx = [[w0s[i] + j for j in spans_list[i]]
                       for i in range(nn)]

            def span_mean(xn_now):
                xn = xn_now.detach().float().cpu().numpy()
                out = np.zeros((nn, xn.shape[-1]), dtype=np.float32)
                for i in range(nn):
                    out[i] = xn[i, pos_idx[i]].mean(0)
                return out

            for b in range(max(blocks) + 1):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    xb = pp + layer.mlp.down_proj(hh)
                    if b in blocks:
                        caps_raw.setdefault((b, 'AM'), []).append(
                            span_mean(xb))
            print(f'packet {st // p6x.BATCH + 1}/'
                  f'{(n + p6x.BATCH - 1) // p6x.BATCH}', flush=True)
    return {k: np.concatenate(v, 0) for k, v in caps_raw.items()}


def make_arm(model, mod, rows, prefix):
    """rows with prefix replaced; entity spans re-derived."""
    n_fs = len(mod.FEWSHOT)
    new_rows = []
    spans = []
    for r in rows:
        assert r['prompt'][:n_fs] == mod.FEWSHOT
        nr = dict(r, prompt=prefix + r['prompt'][n_fs:])
        sp, _ = p6y.entity_span_prefix(model, prefix, r['entity'])
        assert len(sp) == len(model.tok.encode(r['entity'],
                                               add_special_tokens=False))
        new_rows.append(nr)
        spans.append(sp)
    return new_rows, spans


def verdict_arm(supp_arm, supp_full):
    d = {b: supp_arm[b] - supp_full[b] for b in JUDGE_BLOCKS}
    ds = {str(b): round(v, 4) for b, v in d.items()}
    if all(abs(d[b]) < INERT_GATE for b in JUDGE_BLOCKS):
        return 'INERT', ds
    if any(d[b] <= -DROP_GATE for b in JUDGE_BLOCKS):
        return 'REQUIRED', ds
    return 'PARTIAL', ds


def true_material_aa(mod, model, smoke=False):
    rows, ents, l1_names, gmap = mod.build_rows(False)
    rows = [r for r in rows if r['ptype'] == 'TRUE_L1']
    if smoke:
        keep = {e for e, _ in ents[::2]}          # 2 entities per class
        rows = [r for r in rows if r['entity'] in keep][:32]
        ents = ents[::2]
    spans = mod.spans_of(model, rows)
    return dict(rows=rows, spans=spans,
                prompts=[r['prompt'] for r in rows],
                labels=[r['l1'] for r in rows],
                iso=[e for e, _ in ents],
                ilabels=[li for _, li in ents])


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    model = Engine()
    res = {}
    try:
        for tag, mod in VOCABS if not smoke else VOCABS[:1]:
            mat = true_material_aa(mod, model, smoke)
            # ISO0 reference (entity alone)
            iso_enc = [model.tok.encode(e, add_special_tokens=False)
                       for e in mat['iso']]
            caps_iso, _ = p6x.forward_cap(
                model, mat['iso'], [list(range(len(x))) for x in iso_enc],
                mat['ilabels'], PROFILE_BLOCKS, need_full=False)
            r_iso = {b: p6x.r_of(caps_iso[(b, 'AM')], mat['ilabels'])
                     for b in PROFILE_BLOCKS}

            shuf_str, shuf_ids = shuf_prefix(model, mod.FEWSHOT)
            prefixes = dict(
                FULL=mod.FEWSHOT,
                SWAP=swap_prefix(mod.FEWSHOT, SWAP_MAP_A if tag == 'A'
                                 else SWAP_MAP_B),
                SHUF=shuf_str,
                NOFEWS='')
            supp, rprof = {}, {}
            for arm, pref in prefixes.items():
                if arm == 'SHUF' and pref is None:
                    # token-id passthrough (prereg v2 appendix)
                    rows_ids, spans_ids = [], []
                    for r in mat['rows']:
                        q = r['prompt'][len(mod.FEWSHOT):]
                        ee = model.tok.encode(r['entity'],
                                              add_special_tokens=False)
                        eq = model.tok.encode(q, add_special_tokens=False)
                        assert eq[:len(ee)] == ee, r['entity']
                        rows_ids.append(shuf_ids + eq)
                        spans_ids.append(list(range(
                            len(shuf_ids), len(shuf_ids) + len(ee))))
                    caps_a = capture_ids(
                        model, rows_ids, spans_ids, mat['labels'],
                        PROFILE_BLOCKS)
                else:
                    rows_a, spans_a = make_arm(model, mod, mat['rows'],
                                               pref)
                    caps_a, _ = p6x.forward_cap(
                        model, [r['prompt'] for r in rows_a], spans_a,
                        mat['labels'], PROFILE_BLOCKS, need_full=False)
                r_a = {b: p6x.r_of(caps_a[(b, 'AM')], mat['labels'])
                       for b in PROFILE_BLOCKS}
                supp[arm] = {b: r_iso[b] - r_a[b] for b in PROFILE_BLOCKS}
                rprof[arm] = {str(b): round(r_a[b], 4)
                              for b in PROFILE_BLOCKS}
                print(f'{tag} {arm} supp L4/8/12: '
                      f'{[round(supp[arm][b], 4) for b in JUDGE_BLOCKS]}',
                      flush=True)

            v1, d_shuf = verdict_arm(supp['SHUF'], supp['FULL'])
            v2, d_swap = verdict_arm(supp['SWAP'], supp['FULL'])
            v3 = ('REPLICATED' if all(abs(supp['NOFEWS'][b]) < INERT_GATE
                                      for b in JUDGE_BLOCKS)
                  else 'NOT-REPLICATED')
            body = dict(phase=3938, smoke=smoke,
                        verdict=dict(
                            V1_SHUF=f'SYNTAX-{v1}' if v1 != 'PARTIAL'
                            else 'PARTIAL-SYNTAX',
                            V2_SWAP=f'CONTENT-{v2}' if v2 != 'PARTIAL'
                            else 'PARTIAL-CONTENT',
                            V3_NOFEWS=v3),
                        prereg='research/glm5/docs/'
                               'P6AC_TEMPLATE_SUPP_PREREG_v1.md',
                        supp={a: {str(b): round(v, 4)
                                  for b, v in s.items()}
                              for a, s in supp.items()},
                        d_shuf=d_shuf, d_swap=d_swap, rprof=rprof)
            res[tag] = body
            print(f'{tag} verdict: {body["verdict"]}', flush=True)
    finally:
        model.close()
    out = res['A'] if smoke else res
    (OUT / ('smoke_report.json' if smoke else 'report.json')).write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    return out


def selftest():
    import p6c_isa_expanded as _p6c
    fs = _p6c.FEWSHOT
    sp = swap_prefix(fs, SWAP_MAP_A)
    for k in SWAP_MAP_A:
        assert k not in sp and SWAP_MAP_A[k] in sp, k
    assert sp.replace('苹果', '香蕉').replace('衣柜', '沙发') \
        .replace('蔬菜', '水果').replace('电器', '家具') == fs
    fsb = '章鱼是一种动物吗？答：是。\n台灯是一种家具吗？答：否。\n'
    spb = swap_prefix(fsb, SWAP_MAP_B)
    assert '章鱼' not in spb and '台灯' not in spb and '海星' in spb
    assert verdict_arm({4: 0.10, 8: 0.10, 12: 0.10},
                       {4: 0.10, 8: 0.10, 12: 0.10})[0] == 'INERT'
    assert verdict_arm({4: 0.04, 8: 0.10, 12: 0.10},
                       {4: 0.10, 8: 0.10, 12: 0.10})[0] == 'REQUIRED'
    assert verdict_arm({4: 0.08, 8: 0.10, 12: 0.10},
                       {4: 0.10, 8: 0.10, 12: 0.10})[0] == 'PARTIAL'
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
