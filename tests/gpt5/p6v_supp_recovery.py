# -*- coding: utf-8 -*-
"""P6v (3931): suppression-recovery localization on entity class geometry.
Fine-grained per-layer + per-sublayer (after-attn AA / after-MLP AM)
profiles on TRUE_L1 64-row subsets, A/B vocabularies; causal single-block
component ablation at attributed blocks vs block-1 control. Prereg
P6V_SUPP_RECOVERY_PREREG_v1.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from kv_bf_glm9 import Engine                                    # noqa: E402
import p6c_isa_expanded as p6c                                   # noqa: E402
import p6h_seed_replication as p6h                               # noqa: E402
from p6a_isa_first import entity_mean, r_between                 # noqa: E402

OUT = Path('tests/gpt5/result/p6v_supp_recovery')
BLOCKS = tuple(range(0, 18))               # L0..17 sub-layer capture
REF_L = 12                                  # causal reference layer
EVENT = 0.03                                # recovery-event threshold
CAUSAL_GATE = 0.03
CTRL_BLOCK = 1
MAX_CAUSAL = 4
BATCH = 12


def true_material(mod, model, smoke=False):
    rows, ents, l1_names, gmap = mod.build_rows(False)
    if smoke:
        keep = {e for e, _ in ents[::4]}      # 1 entity per class
        rows = [r for r in rows if r['entity'] in keep][:16]
    rows = [r for r in rows if r['ptype'] == 'TRUE_L1']
    spans = mod.spans_of(model, rows)
    prompts = [r['prompt'] for r in rows]
    labels = [r['l1'] for r in rows]
    iso = [e for e, _ in ents]
    ilabels = [li for _, li in ents]
    if smoke:
        iso = [e for e, _ in ents[::4]]
        ilabels = [li for _, li in ents[::4]]
    iso_spans = None  # built in caller (needs tokenizer widths)
    return dict(rows=rows, spans=spans, prompts=prompts, labels=labels,
                iso=iso, ilabels=ilabels)


def forward_sub(model, prompts, spans_list, blocks, ko=None):
    """Entity-span mean states at AA/AM per block; ko=(block,'attn'|'mlp')."""
    t = model.t
    n = len(prompts)
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    widths = [len(x) for x in enc]
    width = ((max(widths) + 7) // 8) * 8
    caps_raw = {}
    ko_b, ko_kind = ko if ko else (None, None)
    with t.no_grad():
        for st in range(0, n, BATCH):
            chunk = list(range(st, min(st + BATCH, n)))
            nn = len(chunk)
            ids = t.full((nn, width), model.tok.pad_token_id,
                         dtype=t.long, device='cuda')
            vb = t.zeros((nn, width), dtype=t.bool, device='cuda')
            for i, x in enumerate([enc[i] for i in chunk]):
                ids[i, -len(x):] = t.tensor(x, device='cuda')
                vb[i, -len(x):] = True
            pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
            mask = vb[:, None, None, :] & t.ones(
                width, width, dtype=t.bool, device='cuda').tril()
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            sp = [spans_list[i] for i in chunk]
            w0s = [width - widths[i] for i in chunk]

            def span_mean(xb_now):
                xn = xb_now.detach().float().cpu().numpy()
                out = np.zeros((nn, xn.shape[-1]), dtype=np.float32)
                for i in range(nn):
                    out[i] = xn[i, [w0s[i] + j for j in sp[i]]].mean(0)
                return out

            for b in range(max(blocks) + 1):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    if ko_b == b and ko_kind == 'attn':
                        z = t.zeros_like(z)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    if b in blocks:
                        caps_raw.setdefault((b, 'AA'), []).append(
                            span_mean(pp))
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    if ko_b == b and ko_kind == 'mlp':
                        hh = t.zeros_like(hh)
                    xb = pp + layer.mlp.down_proj(hh)
                    if b in blocks:
                        caps_raw.setdefault((b, 'AM'), []).append(
                            span_mean(xb))
            print(f'packet {st // BATCH + 1}/{(n + BATCH - 1) // BATCH}',
                  flush=True)
    caps = {k: np.concatenate(v, 0) for k, v in caps_raw.items()}
    return caps


def r_of(em, labels):
    return float(r_between(em, list(labels), sorted(set(labels))))


def phase_ab(model, mat, tag, smoke=False):
    """Profiles + supp + events + sub-layer attribution."""
    # ISO0
    esp0 = [list(range(len(model.tok.encode(p, add_special_tokens=False))))
            for p in mat['iso']]
    caps0 = forward_sub(model, mat['iso'], esp0, BLOCKS)
    capsF = forward_sub(model, mat['prompts'], mat['spans'], BLOCKS)
    prof0 = {b: r_of(caps0[(b, 'AM')], mat['ilabels']) for b in BLOCKS}
    profF = {b: r_of(capsF[(b, 'AM')], mat['labels']) for b in BLOCKS}
    supp = {b: round(prof0[b] - profF[b], 4) for b in BLOCKS}
    sub = {}
    for b in BLOCKS:
        aa = r_of(capsF[(b, 'AA')], mat['labels']) - \
            r_of(caps0[(b, 'AA')], mat['ilabels'])
        sub[b] = dict(supp_AA=round(aa, 4), supp_AM=supp[b])
    events = [(b, round(supp[b - 1] - supp[b], 4)) for b in BLOCKS[1:]
              if supp[b - 1] - supp[b] >= EVENT]
    print(f'{tag} r_iso0: {prof0}', flush=True)
    print(f'{tag} r_full: {profF}', flush=True)
    print(f'{tag} supp: {supp}', flush=True)
    print(f'{tag} events: {events}', flush=True)
    return dict(r_iso0={str(b): round(v, 4) for b, v in prof0.items()},
                r_full={str(b): round(v, 4) for b, v in profF.items()},
                supp={str(b): v for b, v in supp.items()},
                sub={str(b): v for b, v in sub.items()},
                events=events)


def phase_c(model, mat, blocks_attr):
    r_nat = r_of(forward_sub(model, mat['prompts'], mat['spans'],
                             (REF_L,))[(REF_L, 'AM')], mat['labels'])
    drops = {}
    for b in blocks_attr:
        drops[f'attn{b}'] = round(r_nat - r_of(
            forward_sub(model, mat['prompts'], mat['spans'], (REF_L,),
                        ko=(b, 'attn'))[(REF_L, 'AM')], mat['labels']), 4)
    drops[f'ctrl_attn{CTRL_BLOCK}'] = round(r_nat - r_of(
        forward_sub(model, mat['prompts'], mat['spans'], (REF_L,),
                    ko=(CTRL_BLOCK, 'attn'))[(REF_L, 'AM')],
        mat['labels']), 4)
    cand = [v for k, v in drops.items() if not k.startswith('ctrl')]
    dmax = max(cand) if cand else 0.0
    dctrl = drops[f'ctrl_attn{CTRL_BLOCK}']
    v = ('BLOCK-CAUSAL' if dmax - dctrl >= CAUSAL_GATE
         else 'RECOVERY-COMPONENT-INDEPENDENT')
    return dict(r_ref_nat=round(r_nat, 4), drops=drops, dmax=dmax,
                dctrl=dctrl, verdict=v)


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    cells = (('A', p6c),) if smoke else (('A', p6c), ('B', p6h))
    model = Engine()
    mats, res = {}, {}
    try:
        for tag, mod in cells:
            mat = true_material(mod, model, smoke)
            mats[tag] = mat
            res[tag] = phase_ab(model, mat, tag, smoke)
    finally:
        model.close()
    if smoke:
        (OUT / 'smoke_report.json').write_text(
            json.dumps(dict(phase=3931, smoke=True, cells=res),
                       ensure_ascii=False, indent=1), encoding='utf-8')
        print('smoke ok', flush=True)
        return res
    verdicts = {}
    model = Engine()
    try:
        for tag in res:
            blocks_attr = sorted({b - 1 for b, _ in res[tag]['events']})
            blocks_attr = [b for b in blocks_attr if 0 <= b <= REF_L - 1]
            if not blocks_attr:
                blocks_attr = [CTRL_BLOCK]
            verdicts[tag] = phase_c(model, mats[tag],
                                    blocks_attr[:MAX_CAUSAL])
            print(f'{tag} causal: {verdicts[tag]}', flush=True)
    finally:
        model.close()
    body = dict(phase=3931, smoke=smoke, cells=res, causal=verdicts,
                prereg='research/glm5/docs/P6V_SUPP_RECOVERY_PREREG_v1.md',
                verdict={k: v['verdict'] for k, v in verdicts.items()})
    (OUT / 'report.json').write_text(
        json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'VERDICTS: {body["verdict"]}', flush=True)
    return body


def selftest():
    assert BLOCKS[0] == 0 and BLOCKS[-1] == 17 and REF_L == 12
    rows, ents, l1n, gmap = p6c.build_rows(False)
    true_rows = [r for r in rows if r['ptype'] == 'TRUE_L1']
    assert len(true_rows) == 64, len(true_rows)
    assert all(r['cat'] in l1n for r in true_rows)
    rows_b, ents_b, l1n_b, _ = p6h.build_rows(False)
    assert len([r for r in rows_b if r['ptype'] == 'TRUE_L1']) == 64
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
