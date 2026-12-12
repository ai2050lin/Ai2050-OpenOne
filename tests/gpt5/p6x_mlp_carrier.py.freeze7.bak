# -*- coding: utf-8 -*-
"""P6x (3933): MLP suppression carrier anatomy on entity class geometry.
Phase A: per-block suppression-direction extraction (MLP delta / attention
delta alignment against restore direction, random-direction z baselines,
ISO0 leave-one-out control). Phase B: per-neuron contribution attribution
C_j = mean(hh_j * (W_down^T v_hat)_j) over blocks 4-12, then span-scoped
neuron KO (top-neg / top-pos / rand controls). Prereg
P6X_MLP_SUPP_CARRIER_PREREG_v1.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from kv_bf_glm9 import Engine                                    # noqa: E402
import p6c_isa_expanded as p6c                                   # noqa: E402
import p6h_seed_replication as p6h                               # noqa: E402
from p6a_isa_first import r_between                              # noqa: E402

OUT = Path('tests/gpt5/result/p6x_mlp_carrier')
BLOCKS = tuple(range(0, 18))
ATTR_BLOCKS = tuple(range(4, 13))          # tug-of-war window (P6v)
K_NEURON = 256
N_RAND_DIR = 200
SEED = 39331
KO_GATE = 0.02
Z_GATE = 2.0
BATCH = 12
VOCABS = (('A', p6c), ('B', p6h))


def true_material(mod, model, smoke=False):
    rows, ents, l1_names, gmap = mod.build_rows(False)
    if smoke:
        keep = {e for e, _ in ents[::4]}      # 1 entity per class
        rows = [r for r in rows if r['ptype'] == 'TRUE_L1'
                and r['entity'] in keep][:16]
        ents = ents[::4]
    rows = [r for r in rows if r['ptype'] == 'TRUE_L1']
    spans = mod.spans_of(model, rows)
    prompts = [r['prompt'] for r in rows]
    labels = [r['l1'] for r in rows]
    iso = [e for e, _ in ents]
    ilabels = [li for _, li in ents]
    return dict(rows=rows, spans=spans, prompts=prompts, labels=labels,
                iso=iso, ilabels=ilabels)


def forward_cap(model, prompts, spans_list, labels, blocks,
                iso_centroids=None, ko_map=None, need_full=True):
    """Span-mean captures AA/AM (+MD/AD/HH when need_full) per block.
    iso_centroids: {b: (n_cls, 4096)} -> accumulate per-neuron contributions
    C[b] = mean_rows(hh * (v_hat @ W_down)) at ATTR_BLOCKS (FULL forwards).
    ko_map: {b: idx(H)} zeroed at span positions on mlp hidden."""
    t = model.t
    n = len(prompts)
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    widths = [len(x) for x in enc]
    width = ((max(widths) + 7) // 8) * 8          # global fixed pad
    caps_raw = {}
    contrib = {} if iso_centroids is not None else None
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
            pos_idx = [[w0s[i] + j for j in sp[i]] for i in range(nn)]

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
                    od = layer.self_attn.o_proj(z)
                    pp = xb + od
                    if b in blocks and need_full:
                        caps_raw.setdefault((b, 'AA'), []).append(
                            span_mean(pp))
                        caps_raw.setdefault((b, 'AD'), []).append(
                            span_mean(od))
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    if ko_map is not None and b in ko_map:
                        idx = t.as_tensor(np.asarray(ko_map[b]),
                                          device=hh.device)
                        for i in range(nn):
                            pi = t.as_tensor(pos_idx[i],
                                             device=hh.device)[:, None]
                            hh[i, pi, idx[None, :]] = 0
                    md = layer.mlp.down_proj(hh)
                    xb = pp + md
                    if b in blocks:
                        caps_raw.setdefault((b, 'AM'), []).append(
                            span_mean(xb))
                        if need_full:
                            caps_raw.setdefault((b, 'MD'), []).append(
                                span_mean(md))
                            caps_raw.setdefault((b, 'HH'), []).append(
                                span_mean(hh))
                    if contrib is not None and b in ATTR_BLOCKS:
                        W = layer.mlp.down_proj.weight.detach().float()
                        am = caps_raw[(b, 'AM')][-1]
                        V = np.stack([am[i] for i in range(nn)])
                        Vc = np.stack([iso_centroids[b][labels[chunk[i]]]
                                       for i in range(nn)])
                        D = Vc - V
                        D /= (np.linalg.norm(D, axis=1, keepdims=True) + 1e-8)
                        G = D @ W.cpu().numpy().astype(np.float32)
                        Hm = caps_raw[(b, 'HH')][-1]
                        c = contrib.setdefault(
                            b, np.zeros(G.shape[1], dtype=np.float64))
                        c += (Hm.astype(np.float64) * G).sum(0)
            print(f'packet {st // BATCH + 1}/{(n + BATCH - 1) // BATCH}',
                  flush=True)
    caps = {k: np.concatenate(v, 0) for k, v in caps_raw.items()}
    if contrib is not None:
        for b in contrib:
            contrib[b] = contrib[b] / n
        return caps, contrib
    return caps, None


def r_of(em, labels):
    return float(r_between(em, list(labels), sorted(set(labels))))


def gate_check(caps, state_keys, delta_keys=()):
    """States: std>0 + norm>5 (P6v gate). Deltas: std>0 + norm>0 (delta
    magnitudes are legitimately sub-state scale, see dbg 0.2-6)."""
    for kk in state_keys:
        arr = caps[kk]
        assert np.std(arr) > 0 and np.linalg.norm(arr) > 5, kk
    for kk in delta_keys:
        arr = caps[kk]
        assert np.std(arr) > 0 and np.linalg.norm(arr) > 0, kk


def cent_simple(x, labels):
    cls = sorted(set(labels))
    return np.stack([x[[j for j, l in enumerate(labels) if l == c]].mean(0)
                     for c in cls])


def loo_rows(x, labels):
    """Per-row leave-one-out own-class centroid (n, dim)."""
    out = np.zeros_like(x)
    for c in sorted(set(labels)):
        rows = [j for j, l in enumerate(labels) if l == c]
        for j in rows:
            others = [r for r in rows if r != j]
            out[j] = x[others].mean(0) if others else x[j]
    return out


def phase_a(caps_iso, caps_full, mat):
    prof0 = {b: r_of(caps_iso[(b, 'AM')], mat['ilabels']) for b in BLOCKS}
    profF = {b: r_of(caps_full[(b, 'AM')], mat['labels']) for b in BLOCKS}
    supp = {b: round(prof0[b] - profF[b], 4) for b in BLOCKS}
    rng = np.random.default_rng(SEED)
    dim = caps_full[(0, 'AM')].shape[1]
    U = rng.standard_normal((N_RAND_DIR, dim)).astype(np.float32)
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    out = dict(r_iso0={str(b): round(v, 4) for b, v in prof0.items()},
               r_full={str(b): round(v, 4) for b, v in profF.items()},
               supp={str(b): v for b, v in supp.items()})
    cent_full = {b: cent_simple(caps_iso[(b, 'AM')], mat['ilabels'])
                 for b in BLOCKS}
    cls_idx = {c: i for i, c in enumerate(sorted(set(mat['ilabels'])))}
    for tag, caps, labels, cent_src in (
            ('full', caps_full, mat['labels'], 'class'),
            ('iso', caps_iso, mat['ilabels'], 'loo')):
        S, T, Sz, Tz, mag = {}, {}, {}, {}, {}
        for b in BLOCKS:
            d = caps[(b, 'MD')]
            a = caps[(b, 'AD')]
            x = caps[(b, 'AM')]
            if cent_src == 'class':
                Vc = np.stack([cent_full[b][cls_idx[labels[i]]]
                               for i in range(len(labels))])
            else:
                Vc = loo_rows(x, labels)
            Dv = Vc - x
            Dv /= (np.linalg.norm(Dv, axis=1, keepdims=True) + 1e-8)
            s = float((d * Dv).sum(1).mean())
            tv = float((a * Dv).sum(1).mean())
            sr = (d @ U.T).mean(0)
            tr = (a @ U.T).mean(0)
            S[b], T[b] = round(s, 4), round(tv, 4)
            Sz[b] = round(float((s - sr.mean()) / (sr.std() + 1e-8)), 2)
            Tz[b] = round(float((tv - tr.mean()) / (tr.std() + 1e-8)), 2)
            mag[b] = dict(d=float(np.linalg.norm(d, axis=1).mean()),
                          a=float(np.linalg.norm(a, axis=1).mean()))
        out[f'S_{tag}'] = S
        out[f'T_{tag}'] = T
        out[f'Sz_{tag}'] = Sz
        out[f'Tz_{tag}'] = Tz
        out[f'mag_{tag}'] = {str(b): {k: round(v, 2) for k, v in m.items()}
                             for b, m in mag.items()}
    return out


def dir_verdict(pa):
    sneg = sum(1 for b in ATTR_BLOCKS if pa['Sz_full'][b] <= -Z_GATE)
    tpos = sum(1 for b in ATTR_BLOCKS if pa['Tz_full'][b] >= Z_GATE)
    if sneg >= 5 and tpos >= 5:
        return 'TUG-OF-WAR-DIRECTIONAL'
    if sneg >= 5 or tpos >= 5:
        return 'HALF-ALIGNED'
    return 'NON-DIRECTIONAL'


def select_ko(contrib, seed):
    rng = np.random.default_rng(seed)
    H = len(contrib[ATTR_BLOCKS[0]])
    k = min(K_NEURON, H)
    ko = {}
    for arm in ('neg', 'pos', 'rand'):
        m = {}
        for b in ATTR_BLOCKS:
            c = contrib[b]
            if arm == 'neg':
                m[b] = np.argsort(c)[:k]
            elif arm == 'pos':
                m[b] = np.argsort(c)[-k:]
            else:
                m[b] = rng.choice(H, k, replace=False)
        ko[arm] = m
    return ko, H


def phase_b(model, mat, ko, profF):
    profF = {int(k): v for k, v in profF.items()}
    res = {}
    for arm, km in ko.items():
        caps_arm, _ = forward_cap(model, mat['prompts'], mat['spans'],
                                  mat['labels'], BLOCKS, ko_map=km,
                                  need_full=False)
        gate_check(caps_arm, [(5, 'AM'), (12, 'AM')])
        r_arm = {b: r_of(caps_arm[(b, 'AM')], mat['labels']) for b in BLOCKS}
        res[arm] = dict(
            r={str(b): round(v, 4) for b, v in r_arm.items()},
            dr={str(b): round(r_arm[b] - profF[b], 4) for b in BLOCKS})
    win = list(range(5, 13))
    dri = {arm: {int(k): v for k, v in res[arm]['dr'].items()}
           for arm in ('neg', 'pos', 'rand')}
    d_neg = float(np.mean([dri['neg'][b] for b in win]))
    d_rand = float(np.mean([dri['rand'][b] for b in win]))
    d_pos = float(np.mean([dri['pos'][b] for b in win]))
    margin = d_neg - d_rand
    verdict = 'CARRIER-CONCENTRATED' if (
        margin >= KO_GATE and d_pos - d_rand <= KO_GATE) else 'CARRIER-DIFFUSE'
    res['gates'] = dict(d_neg=round(d_neg, 4), d_rand=round(d_rand, 4),
                        d_pos=round(d_pos, 4), margin=round(margin, 4),
                        verdict=verdict)
    return res


def main(smoke=False):
    global K_NEURON, N_RAND_DIR
    if smoke:
        K_NEURON = 64
        N_RAND_DIR = 50
    OUT.mkdir(parents=True, exist_ok=True)
    cells = VOCABS if not smoke else VOCABS[:1]
    model = Engine()
    res = {}
    try:
        for vi, (tag, mod) in enumerate(cells):
            mat = true_material(mod, model, smoke)
            esp0 = [list(range(len(model.tok.encode(
                p, add_special_tokens=False)))) for p in mat['iso']]
            caps_iso, _ = forward_cap(model, mat['iso'], esp0,
                                      mat['ilabels'], BLOCKS, need_full=True)
            gate_check(caps_iso, [(4, 'AM'), (12, 'AM')],
                       [(4, 'MD'), (4, 'HH'), (12, 'MD'), (12, 'HH')])
            full_cent = {b: cent_simple(caps_iso[(b, 'AM')], mat['ilabels'])
                         for b in BLOCKS}
            caps_full, contrib = forward_cap(
                model, mat['prompts'], mat['spans'], mat['labels'], BLOCKS,
                iso_centroids={b: full_cent[b] for b in ATTR_BLOCKS},
                need_full=True)
            gate_check(caps_full, [(4, 'AM'), (12, 'AM')],
                       [(4, 'MD'), (4, 'HH'), (12, 'MD'), (12, 'HH')])
            pa = phase_a(caps_iso, caps_full, mat)
            ko, H = select_ko(contrib, SEED + vi)
            pb = phase_b(model, mat, ko, pa['r_full'])
            res[tag] = dict(phase_a=pa, phase_b=pb, H=H,
                            ko_blocks=list(ATTR_BLOCKS), K=K_NEURON)
            print(f'{tag} verdicts: dir={dir_verdict(pa)} '
                  f'carrier={pb["gates"]["verdict"]}', flush=True)
    finally:
        model.close()
    body = dict(phase=3933, smoke=smoke, prereg=
                'research/glm5/docs/P6X_MLP_SUPP_CARRIER_PREREG_v1.md',
                seed=SEED, cells=res,
                verdict={k: dict(dir=dir_verdict(v['phase_a']),
                                 carrier=v['phase_b']['gates']['verdict'])
                         for k, v in res.items()})
    name = 'smoke_report.json' if smoke else 'report.json'
    (OUT / name).write_text(json.dumps(body, ensure_ascii=False, indent=1),
                            encoding='utf-8')
    print(f'VERDICTS: {body["verdict"]}', flush=True)
    return body


def selftest():
    assert BLOCKS[0] == 0 and BLOCKS[-1] == 17
    assert ATTR_BLOCKS == tuple(range(4, 13)) and K_NEURON == 256
    assert N_RAND_DIR == 200 and SEED == 39331 and KO_GATE == 0.02
    rows, ents, l1n, gmap = p6c.build_rows(False)
    true_rows = [r for r in rows if r['ptype'] == 'TRUE_L1']
    assert len(true_rows) == 64, len(true_rows)
    assert len(l1n) == 16 and all(
        isinstance(r['l1'], int) and 0 <= r['l1'] < len(l1n)
        for r in true_rows)
    rows_b, ents_b, l1n_b, _ = p6h.build_rows(False)
    assert len([r for r in rows_b if r['ptype'] == 'TRUE_L1']) == 64
    x = np.random.default_rng(1).standard_normal((8, 4)).astype(np.float32)
    labels = ['a'] * 4 + ['b'] * 4
    loo = loo_rows(x, labels)
    full = cent_simple(x, labels)
    assert np.all(np.abs(loo[0] - full[0]) > 0)
    pa = {'Sz_full': {b: -3.0 for b in ATTR_BLOCKS},
          'Tz_full': {b: 3.0 for b in ATTR_BLOCKS}}
    assert dir_verdict(pa) == 'TUG-OF-WAR-DIRECTIONAL'
    pa2 = {'Sz_full': {b: 0.0 for b in ATTR_BLOCKS},
           'Tz_full': {b: 0.0 for b in ATTR_BLOCKS}}
    assert dir_verdict(pa2) == 'NON-DIRECTIONAL'
    contrib = {b: np.linspace(3.0, -3.0, 512) for b in ATTR_BLOCKS}
    ko, H = select_ko(contrib, 7)
    assert H == 512 and len(ko['neg'][4]) == 256
    assert not (set(ko['neg'][4]) & set(ko['pos'][4]))
    assert len(set(ko['rand'][4])) == 256
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
