# -*- coding: utf-8 -*-
"""P6ag (3945): anatomy of neuron #8833, the single-neuron carrier of the
L4 mega-mode (P6af). V1 activation spectrum / trigger condition across
FULL / ISO / cross-task natural sentences; V2 single-neuron KO necessity
with energy-rank gradient (top2-6) + random single-neuron controls;
V3 class-geometry sparing under single-neuron KO (eta^2 + held-out NC);
V4 injection sufficiency on ISO forwards.
Prereg: research/glm5/docs/P6AG_NEURON8833_PREREG_v1.md
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from kv_bf_glm9 import Engine                                    # noqa: E402
import p6x_mlp_carrier as p6x                                    # noqa: E402
import p6ad_commonmode as p6ad                                   # noqa: E402
import p6z_read_decode as p6z                                    # noqa: E402
import p6c_isa_expanded as p6cA                                  # noqa: E402
import p6h_seed_replication as p6hB                              # noqa: E402
import p6k_gap_attention as p6k                                  # noqa: E402

OUT = Path('tests/gpt5/result/p6ag_neuron8833')
L4 = 4
ISO_BLOCKS = (2, 4, 6, 8)
N_RAND1 = 20
N_RAND1_V3 = 10
SEED = 39451
N_PERM = 0                     # nc_decode internal permutations fixed
G_RATIO = 0.5
NG_RATIO = 0.8
D_ETA = 0.05
D_ACC = 0.05
VOCABS = (('A', p6cA), ('B', p6hB))


def load_n8833():
    d = json.loads(Path('tests/gpt5/result/p6af_megamode_identity/'
                        'report.json').read_text(encoding='utf-8'))
    a = d['A']['V2']['concentration']['top_idx'][0]
    b = d['B']['V2']['concentration']['top_idx'][0]
    assert a == b, (a, b)
    return int(a)


def eta2(X, y):
    classes = sorted(set(y))
    mu = X.mean(0)
    ss_t = float(((X - mu) ** 2).sum())
    ss_w = 0.0
    for c in classes:
        Xc = X[[i for i in range(len(y)) if y[i] == c]]
        ss_w += float(((Xc - Xc.mean(0)) ** 2).sum())
    return 1.0 - ss_w / max(ss_t, 1e-12)


def folds_stratified(y, seed=5):
    """Two-fold: within each class, half rows train / half test."""
    rng = np.random.default_rng(seed)
    tr = np.zeros(len(y), bool)
    for c in sorted(set(y)):
        idx = [i for i in range(len(y)) if y[i] == c]
        rng.shuffle(idx)
        tr[idx[:len(idx) // 2]] = True
    return [(tr, ~tr), (~tr, tr)]


def nc_acc(X, y):
    """Stratified 2-fold NC decode; returns nan if any fold/class
    degenerates (fewer than 1 train or 1 test row per class)."""
    folds = folds_stratified(y, SEED)
    accs = []
    for m_tr, m_te in folds:
        if len(set(np.array(y)[m_tr])) < len(set(y)):
            return float('nan')
        mu = X[m_tr].mean(0, keepdims=True)
        Xc = X - mu
        Xs = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-8)
        cents = {}
        for c in sorted(set(y)):
            rows = [i for i in range(len(y)) if m_tr[i] and y[i] == c]
            cents[c] = Xs[rows].mean(0)
        cents = {c: v / (np.linalg.norm(v) + 1e-12)
                 for c, v in cents.items()}
        cc = sorted(cents)
        M = np.stack([cents[c] for c in cc])
        pred = [cc[i] for i in (M @ Xs[m_te].T).argmax(0)]
        yte = [y[i] for i in range(len(y)) if m_te[i]]
        accs.append(np.mean([a == b for a, b in zip(pred, yte)]))
    return float(np.mean(accs))


def spans_all(model, prompts):
    return [list(range(len(model.tok.encode(p, add_special_tokens=False))))
            for p in prompts]


def hh_spectrum(model, prompts, spans_list, n8833):
    caps, _ = p6x.forward_cap(model, prompts, spans_list, None, [L4],
                              need_full=True)
    HH = caps[(L4, 'HH')].astype(np.float64)
    v = HH[:, n8833]
    return dict(median=round(float(np.median(v)), 4),
                iqr=round(float(np.percentile(v, 75)
                                - np.percentile(v, 25)), 4),
                frac_pos=round(float(np.mean(v > 0)), 4),
                mean=round(float(v.mean()), 4),
                q90=round(float(np.percentile(v, 90)), 4))


def inject_forward(model, prompts, n8833, value, zero_others=None):
    """ISO-style forwards with HH[:, :, n8833] set to `value` (scalar
    broadcast). zero_others: optional list to zero. Returns L4 MD (n,d)."""
    t = model.t
    n = len(prompts)
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    widths = [len(x) for x in enc]
    width = ((max(widths) + 7) // 8) * 8
    MD = []
    with t.no_grad():
        for st in range(0, n, p6x.BATCH):
            chunk = list(range(st, min(st + p6x.BATCH, n)))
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
            xb = model.decoder.embed_tokens(ids)
            ang = model.rope(xb.cuda(), pos)
            xb = xb.cuda()
            for b in range(L4 + 1):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    if b == L4:
                        hh = hh.clone()
                        hh[..., n8833] = float(value)
                        if zero_others:
                            hh[..., list(zero_others)] = 0.0
                    xb = pp + layer.mlp.down_proj(hh)
            ans = vb.sum(-1) - 1
            MD.append(xb[t.arange(nn, device=xb.device), ans]
                      .detach().float().cpu().numpy())
    return np.concatenate(MD, 0)


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    n8833 = load_n8833()
    print(f'n8833 = {n8833}', flush=True)
    n_r1 = 6 if smoke else N_RAND1
    n_r3 = 4 if smoke else N_RAND1_V3
    rng = np.random.default_rng(SEED)
    model = Engine()
    res = dict(n8833=n8833, cells={})
    try:
        cells = VOCABS if not smoke else VOCABS[:1]
        for tag, mod in cells:
            mat = p6x.true_material(mod, model, smoke)
            # ---------- ISO0 capture (shared by V1-iso / V2 / V4) ----------
            esp0 = spans_all(model, mat['iso'])
            caps0, _ = p6x.forward_cap(model, mat['iso'], esp0,
                                       mat['ilabels'], [L4],
                                       need_full=True)
            HH0 = caps0[(L4, 'HH')].astype(np.float64)
            hh_mean = HH0.mean(0)
            with model.block(L4) as layer:
                W = layer.mlp.down_proj.weight.detach().float(
                    ).cpu().numpy().astype(np.float64)
            # ---------- V1 spectra ----------
            v_iso = HH0[:, n8833]
            spec_iso = dict(median=round(float(np.median(v_iso)), 4),
                            iqr=round(float(np.percentile(v_iso, 75)
                                            - np.percentile(v_iso, 25)),
                                      4),
                            frac_pos=round(float(np.mean(v_iso > 0)), 4),
                            mean=round(float(v_iso.mean()), 4),
                            q90=round(float(np.percentile(v_iso, 90)), 4))
            spec_full = hh_spectrum(model, mat['prompts'], mat['spans'],
                                    n8833)
            krows = [r for r in p6k.build_rows(False) if r['arm'] == 'STD']
            if smoke:
                krows = krows[:12]
            spec_xtask = hh_spectrum(model, [r['prompt'] for r in krows],
                                     spans_all(model, [r['prompt']
                                                       for r in krows]),
                                     n8833)
            r_fi = spec_full['median'] / max(spec_iso['median'], 1e-9)
            r_fx = spec_full['median'] / max(spec_xtask['median'], 1e-9)
            # 'high' = #8833 HH mean percentile among all neurons (prereg)
            pct = float(np.mean(hh_mean < hh_mean[n8833]))
            high = pct >= 0.95
            if r_fi >= 10 and r_fx < 10:
                v1 = 'FIELD-TASK-SPECIFIC'
            elif r_fi >= 10:
                v1 = 'FIELD-GENERAL'
            elif high:
                v1 = 'ALWAYS-ON'
            else:
                v1 = 'INERT-HERE'
            # ---------- V2 single-neuron KO gradient (ISO0) ----------
            D0 = caps0[(L4, 'MD')].astype(np.float64)
            m_nat = D0.mean(0)
            m_nat_n = m_nat / max(np.linalg.norm(m_nat), 1e-12)
            nat_norm = float(np.mean(np.linalg.norm(D0, axis=1)))
            proj_nat = float(np.mean(D0 @ m_nat_n))
            # energy order within top of P6af: recompute from HH
            C = hh_mean * np.abs(m_nat @ W)          # energy per neuron
            e_order = np.argsort(C)[::-1]
            assert e_order[0] == n8833, \
                f'energy top={e_order[0]} != {n8833}'
            top26 = [int(x) for x in e_order[1:6]]
            rand1 = rng.integers(0, W.shape[1], n_r1).tolist()
            arms = {'ko8833': [n8833],
                    **{f'ko_top{i + 2}': [t] for i, t in
                       enumerate(top26)},
                    **{f'ko_rnd{s}': [int(x)] for s, x in
                       enumerate(rand1)}}
            v2_out = {}
            ratios = {}
            for name, km in arms.items():
                caps_k, _ = p6x.forward_cap(
                    model, mat['iso'], esp0, mat['ilabels'], [L4],
                    ko_map={L4: km}, need_full=True)
                Dk = caps_k[(L4, 'MD')].astype(np.float64)
                mk = Dk.mean(0)
                ratio = float(np.mean(np.linalg.norm(Dk, axis=1))
                              / max(nat_norm, 1e-12))
                dcos = float(abs(mk @ m_nat_n)
                             / max(np.linalg.norm(mk), 1e-12))
                dkc = p6ad.decompose(Dk.astype(np.float32))
                v2_out[name] = dict(ratio=round(ratio, 4),
                                    dir_cos=round(dcos, 4),
                                    cm=round(dkc['cm'], 4))
                ratios[name] = ratio
                print(f'{tag} {name}: ratio={ratio:.3f} '
                      f'dcos={dcos:.3f}', flush=True)
            g = [ratios[f'ko_top{i + 2}'] for i in range(5)]
            grad_mono = all(g[i] <= g[i + 1] + 0.05
                            for i in range(len(g) - 1))
            r8833 = ratios['ko8833']
            rnd_ok = all(ratios[f'ko_rnd{s}'] > NG_RATIO
                         for s in range(n_r1))
            if r8833 < G_RATIO and grad_mono and rnd_ok:
                v2 = 'NECESSARY-GRADIENT'
            elif r8833 < G_RATIO and rnd_ok:
                v2 = 'NECESSARY-NONGRADIENT'
            elif r8833 > NG_RATIO and rnd_ok:
                v2 = 'NOT-NECESSARY'
            else:
                v2 = 'PARTIAL'
            # ---------- V3 class geometry under single KO (FULL) ----------
            labels = mat['labels']
            caps_f, _ = p6x.forward_cap(model, mat['prompts'],
                                        mat['spans'], labels, [L4],
                                        need_full=True)
            DF = caps_f[(L4, 'MD')].astype(np.float64)
            y = list(labels)
            e2_nat = eta2(DF, y)
            acc_nat = nc_acc(DF, y)
            arms3 = dict(ko8833=[n8833],
                         **{f'ko_rnd{s}': [int(x)] for s, x in
                            enumerate(rng.integers(0, W.shape[1],
                                                   n_r3).tolist())})
            v3_out = {}
            for name, km in arms3.items():
                caps_fk, _ = p6x.forward_cap(
                    model, mat['prompts'], mat['spans'], labels, [L4],
                    ko_map={L4: km}, need_full=True)
                Dk = caps_fk[(L4, 'MD')].astype(np.float64)
                v3_out[name] = dict(eta2=round(eta2(Dk, y), 4),
                                    acc=round(nc_acc(Dk, y), 4),
                                    norm=round(float(np.mean(
                                        np.linalg.norm(Dk, axis=1))), 2))
            d_e = abs(v3_out['ko8833']['eta2'] - e2_nat)
            d_a = abs(v3_out['ko8833']['acc'] - acc_nat)
            # nan acc (smoke class-degenerate folds) -> acc gate skipped
            acc_ok = bool(np.isnan(d_a)) or d_a < D_ACC
            if not np.isnan(acc_nat):
                n_per_cls = min(np.bincount(
                    [sorted(set(y)).index(v) for v in y]))
                assert n_per_cls >= 2, f'class rows={n_per_cls}'
            rnd_de = max(abs(v3_out[f'ko_rnd{s}']['eta2'] - e2_nat)
                         for s in range(n_r3))
            v3 = ('GEOMETRY-SPARED'
                  if (d_e < D_ETA and acc_ok
                      and d_e <= rnd_de + D_ETA) else 'GEOMETRY-DEPENDENT')
            # ---------- V4 injection sufficiency (ISO) ----------
            HHF = caps_f[(L4, 'HH')].astype(np.float64)
            # injection value = ISO-field typical activation of #8833
            val = float(hh_mean[n8833])
            # zero-injection baseline (same position/scale as injected)
            D_base = inject_forward(model, mat['iso'], n8833, 0.0)
            proj_base = float(np.mean(D_base @ m_nat_n))
            # scale sweep (site-calibrated injection; prereg v2 note)
            v4_scan = []
            for alpha in (0.01, 0.1, 1.0, 10.0):
                D_inj = inject_forward(model, mat['iso'], n8833,
                                       alpha * val)
                proj_inj = float(np.mean(D_inj @ m_nat_n))
                norm_inj = float(np.mean(np.linalg.norm(D_inj, axis=1)))
                rj = int(rng.integers(0, W.shape[1]))
                while rj == n8833:
                    rj = int(rng.integers(0, W.shape[1]))
                D_rj = inject_forward(model, mat['iso'], rj, alpha * val)
                proj_rj = float(np.mean(D_rj @ m_nat_n))
                norm_rj = float(np.mean(np.linalg.norm(D_rj, axis=1)))
                v4_scan.append(dict(
                    alpha=alpha, proj_inj=round(proj_inj, 2),
                    proj_rj=round(proj_rj, 2),
                    norm_ratio=round(norm_inj / max(nat_norm, 1e-12), 3),
                    gain=round(proj_inj - proj_base, 2),
                    gain_r=round(proj_rj - proj_base, 2)))
            m_norm = float(np.linalg.norm(m_nat))
            ok = [s for s in v4_scan
                  if s['gain'] >= 0.3 * m_norm
                  and s['norm_ratio'] <= 10
                  and s['gain_r'] < 0.5 * s['gain']]
            v4 = 'SUFFICIENT-CANDIDATE' if ok else 'NOT-SUFFICIENT'
            v4_out = dict(val=round(val, 4), proj_base=round(proj_base, 2),
                          m_norm=round(m_norm, 2),
                          norm_iso=round(nat_norm, 2), scan=v4_scan,
                          verdict=v4)
            cell = dict(
                V1=dict(full=spec_full, iso=spec_iso, xtask=spec_xtask,
                        r_full_iso=round(r_fi, 2),
                        r_full_xtask=round(r_fx, 2), verdict=v1),
                V2=dict(verdict=v2, gradient=[round(x, 3) for x in g],
                        ko8833=v2_out['ko8833'],
                        rnd_min=round(min(ratios[f'ko_rnd{s}']
                                          for s in range(n_r1)), 4),
                        arms=v2_out),
                V3=dict(verdict=v3, eta2_nat=round(e2_nat, 4),
                        acc_nat=round(acc_nat, 4),
                        d_eta=round(d_e, 4), d_acc=round(d_a, 4),
                        rnd_max_d_eta=round(rnd_de, 4), arms=v3_out),
                V4=v4_out)
            res['cells'][tag] = cell
            print(f'{tag} VERDICTS: V1={v1}(r_fi={r_fi:.1f},'
                  f'r_fx={r_fx:.1f}) V2={v2}(ko={r8833:.3f},'
                  f'grad={[round(x, 2) for x in g]}) '
                  f'V3={v3}(d_eta={d_e:.3f},d_acc={d_a:.3f}) '
                  f'V4={v4}(best_gain={max(s["gain"] for s in v4_scan):.2f})',
                  flush=True)
    finally:
        model.close()
    name = 'smoke_report.json' if smoke else 'report.json'
    OUT.joinpath(name).write_text(json.dumps(res, ensure_ascii=False,
                                             indent=1), encoding='utf-8')
    return res


def selftest():
    assert L4 == 4 and SEED == 39451
    n = load_n8833()
    assert isinstance(n, int) and 0 <= n < 200000
    # eta2 sanity
    rng = np.random.default_rng(1)
    y = [0] * 10 + [1] * 10
    X = np.vstack([rng.normal(0, .1, (10, 4)) + np.eye(4)[0] * 3,
                   rng.normal(0, .1, (10, 4)) + np.eye(4)[1] * 3])
    e = eta2(X, y)
    assert e > 0.9, e
    Xn = rng.normal(0, 1, (20, 4))
    assert eta2(Xn, y) < 0.15
    # nc_acc sanity
    assert nc_acc(X, y) == 1.0
    # stratified folds: every class present in both folds
    fs = folds_stratified(y, 5)
    ya = np.array(y)
    for m_tr, m_te in fs:
        assert len(set(ya[m_tr])) == 2 and len(set(ya[m_te])) == 2
    # injection helper shape check on synthetic path is covered by smoke
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
