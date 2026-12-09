# -*- coding: utf-8 -*-
"""P2f pythia geometry probe redesign (Phase 3825, CPU).

Embedding-row direction refuted (C5 E-12, P2a). P2d/P2e localized chain
oscillation to the emission-position '\n' vs colour logit competition
(rho=-0.986) at behaviour level. This round asks: is the taught colour
linearly readable from the residual stream at the emission position
(prompt last position), and does that geometry track behaviour across
valleys/peaks?

Design (frozen in prereg COLOUR_P2F_PYTHIA_GEOPROBE_PREREG_v1):
- 6 ckpts (valleys 96000/101000/103000, peaks 104000/106000, main anchor),
  32 chain1 cases, std_teach arm (primary) + cont_wo arm (specificity control).
- Primary endpoint: LOO nearest-centroid (11-class taught colour, euclidean,
  PCA-8 subspace; PCA refit per LOO fold on 31 points - no leakage).
- Secondary: raw-space cosine nearest centroid. Null: 200 label shuffles p95
  (PCA projections label-independent, refit once per fold).
- Gates: roundtrip 32/32; behaviour anchor = greedy ok per ckpt == archived
  P2c chain1_std ok counts; verdicts NULL-GEOMETRY / GEOMETRY-FLAT-BEHAVIOR-
  OSCILLATORY (E1) / GEOMETRY-TRACKS-BEHAVIOR (E2) / MIXED-PARTIAL (D16).
- Profiles (no gates): top-5 emission tokens (deep-valley identity),
  cross-ckpt centroid transfer, L6 vs L12, spearman(probe, P2e nl-gap).

Usage: python unaided_colour_p2f_pythia_geoprobe.py [selftest]
"""
import json
import importlib.util
from pathlib import Path
import numpy as np

REPO = next(p for p in Path(__file__).resolve().parents if (p / 'deploy/storage_policy.json').is_file())
OUT = REPO / 'tests/gpt5/result/unaided_colour_p2f_pythia_geoprobe'
OUT.mkdir(parents=True, exist_ok=True)

import torch
from transformers import GPTNeoXForCausalLM
torch.set_num_threads(4)

spec = importlib.util.spec_from_file_location(
    'p2e', REPO / 'tests/gpt5/unaided_colour_p2e_pythia_newline.py')
P2E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P2E)

TOK = P2E.TOK
BASE = P2E.P2B_BASE if hasattr(P2E, 'P2B_BASE') else REPO / 'models/hf/pythia-160m'
DEVICE = 'cpu'
CKPTS = ['main', 'step96000', 'step101000', 'step103000', 'step104000', 'step106000']
VALLEYS = ['step96000', 'step101000', 'step103000']
PEAKS = ['step104000', 'step106000']
TH = dict(flat_cap=.60, flat_gap=.10, behav_gap=.25, track_rho=.70, track_gap=.15,
          null_frac=5, ctrl_tol=.05)
N_PERM = 200
PCA_DIM = 8


def enc(txt):
    return P2E.enc(txt)


# ---------- probe machinery ----------

def pca_fit(X, k):
    """Return (mean, components) fitted on X (n,d); k dims."""
    mu = X.mean(axis=0)
    Xc = X - mu
    # SVD economy on (n,d), n<d: right singular vectors = principal dirs
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    return mu, vt[:k]


def pca_apply(mu, comp, X):
    return (X - mu) @ comp.T


def loo_pca_acc(X, y, k=PCA_DIM):
    """LOO nearest-centroid (euclidean) in PCA-k space, PCA refit per fold."""
    n = len(y)
    ok = 0
    for i in range(n):
        m = np.ones(n, dtype=bool); m[i] = False
        mu, comp = pca_fit(X[m], k)
        Zi = pca_apply(mu, comp, X[i:i + 1])[0]
        Zr = pca_apply(mu, comp, X[m])
        labs = y[m]
        cents = {l: Zr[labs == l].mean(axis=0) for l in set(labs.tolist())}
        pred = min(cents, key=lambda l: float(((cents[l] - Zi) ** 2).sum()))
        ok += int(pred == y[i])
    return ok / n


def loo_cos_acc(X, y):
    """LOO nearest-centroid (cosine) in raw space."""
    n = len(y)
    ok = 0
    for i in range(n):
        m = np.ones(n, dtype=bool); m[i] = False
        cents = {l: X[m][y[m] == l].mean(axis=0) for l in set(y[m].tolist())}
        pred = max(cents, key=lambda l: float(cents[l] @ X[i] /
                                              (np.linalg.norm(cents[l]) * np.linalg.norm(X[i]) + 1e-9)))
        ok += int(pred == y[i])
    return ok / n


def shuffle_null(X, y, n_perm=N_PERM, seed=20261208):
    """Null p95 of LOO PCA acc under label permutation.
    PCA projections are label-independent: fit once per fold, reuse across perms."""
    rng = np.random.default_rng(seed)
    n = len(y)
    # per-fold PCA projections (fitted on 31 points excluding i)
    projs = []
    for i in range(n):
        m = np.ones(n, dtype=bool); m[i] = False
        mu, comp = pca_fit(X[m], PCA_DIM)
        Zi = pca_apply(mu, comp, X[i:i + 1])[0]
        Zr = pca_apply(mu, comp, X[m])
        projs.append((Zi, Zr))
    accs = []
    for _ in range(n_perm):
        yp = rng.permutation(y)
        ok = 0
        for i in range(n):
            m = np.ones(n, dtype=bool); m[i] = False
            labs = yp[m]
            Zi, Zr = projs[i]
            cents = {l: Zr[labs == l].mean(axis=0) for l in set(labs.tolist())}
            pred = min(cents, key=lambda l: float(((cents[l] - Zi) ** 2).sum()))
            ok += int(pred == yp[i])
        accs.append(ok / n)
    return dict(p95=round(float(np.percentile(accs, 95)), 4),
                mean=round(float(np.mean(accs)), 4),
                chance=round(1.0 / len(set(y.tolist())), 4), n_perm=n_perm)


def centroid_transfer(X_src, y_src, X_tgts, names):
    """main-fitted centroid model (PCA on all src, cosine NN) tested on targets."""
    mu, comp = pca_fit(X_src, PCA_DIM)
    Zs = pca_apply(mu, comp, X_src)
    cents = {l: Zs[y_src == l].mean(axis=0) for l in set(y_src.tolist())}
    out = {}
    for nm, Xt in zip(names, X_tgts):
        Zt = pca_apply(mu, comp, Xt)
        ok = 0
        for i in range(len(Zt)):
            pred = max(cents, key=lambda l: float(cents[l] @ Zt[i] /
                        (np.linalg.norm(cents[l]) * np.linalg.norm(Zt[i]) + 1e-9)))
            ok += int(pred == y_src[i])  # target rows ordered as src cases
        out[nm] = round(ok / len(Zt), 4)
    return out


# ---------- selftest (synthetic; covers probe machinery only) ----------

def selftest():
    rng = np.random.default_rng(7)
    # 1) well-separated same-scale direction clusters -> LOO acc == 1.0
    centers = rng.normal(0, 1, (3, 64)) * 5
    X = np.concatenate([centers[c] + rng.normal(0, .1, (9, 64)) for c in range(3)])
    y = np.repeat(np.arange(3), 9)
    a = loo_pca_acc(X, y, k=4)
    assert a == 1.0, a
    a2 = loo_cos_acc(X, y)
    assert a2 == 1.0, a2
    # 2) shuffled labels -> null ~ chance (3-class, chance 1/3)
    ns = shuffle_null(X, rng.permutation(y), n_perm=50, seed=1)
    assert ns['p95'] <= 0.6, ns
    # 3) null on true labels of pure-noise data (no structure) ~ chance
    Xn = rng.normal(0, 1, (30, 64))
    yn = np.repeat(np.arange(3), 10)
    an = loo_pca_acc(Xn, yn, k=4)
    assert an <= 0.6, an
    nn = shuffle_null(Xn, yn, n_perm=50, seed=2)
    assert abs(nn['mean'] - an) < 0.25, (nn, an)
    # 4) PCA refit-per-fold equals full-fit on leave-one-out stability
    mu, comp = pca_fit(X, 4)
    Z = pca_apply(mu, comp, X)
    assert Z.shape == (27, 4)
    # 5) transfer matrix identity: source on itself = 1.0
    t = centroid_transfer(X, y, [X], ['self'])
    assert t['self'] == 1.0, t
    print('P2F-SELFTEST-OK')


# ---------- main ----------

def run_ckpt(ckpt_dir, cases, cid):
    model = GPTNeoXForCausalLM.from_pretrained(str(ckpt_dir), torch_dtype=torch.float32).to(DEVICE).eval()
    rows = []
    calib_ok = 0
    for case in cases:
        if case['group'] != 'chain1':
            continue
        lines = case['prompt'].split('\n')
        A = lines[0].split()[1]
        filler = lines[1]
        B = case['asked']
        col = case['taught']
        p_std = case['prompt']
        p_cwo = f'{filler}\nThe {B} is'
        pred = P2E.greedy_first_color(model, enc(p_std).ids, cid)
        calib_ok += int(pred == col)
        rec = dict(taught=col)
        for arm, p in (('std', p_std), ('cwo', p_cwo)):
            with torch.no_grad():
                outp = model(torch.tensor([enc(p).ids]), output_hidden_states=True)
            hs = outp.hidden_states
            lg = outp.logits[0, -1]
            top5 = torch.topk(lg, 5).indices.tolist()
            rec[arm] = dict(L6=hs[6][0, -1].numpy().astype(np.float16),
                            L12=hs[-1][0, -1].numpy().astype(np.float16),
                            top5=[{'id': int(t), 'tok': TOK.decode([t]),
                                   'logit': round(float(lg[t]), 3)} for t in top5])
        rows.append(rec)
    del model
    return ckpt_dir.name, dict(calib_ok=calib_ok, n=len(rows)), rows


def main():
    # material (same source as P2b/c/d/e: P2B.build_cases, chain1 only)
    import importlib.util as _il
    sp2 = _il.spec_from_file_location('p2b', REPO / 'tests/gpt5/unaided_colour_p2b_pythia_crystal.py')
    P2B = _il.module_from_spec(sp2)
    sp2.loader.exec_module(P2B)
    cases = [c for c in P2B.build_cases() if c['group'] == 'chain1']
    rts = [TOK.decode(enc(c['prompt']).ids) == c['prompt'] for c in cases]
    roundtrip_bad = sum(1 for r in rts if not r)
    cid = P2E.build_color_ids()
    labels = np.array([sorted(cid).index(c['taught']) for c in cases])
    n_cls = len(set(labels.tolist()))
    assert n_cls == len(cid), (n_cls, len(cid))

    # behaviour anchor: archived P2c chain1_std ok counts (prereg-frozen)
    p2c = {json.loads(s)['ckpt']: json.loads(s) for s in
           (REPO / 'tests/gpt5/result/unaided_colour_p2c_pythia_oscmech/scan_results.jsonl').read_text(encoding='utf-8').splitlines()}
    arch_ok = {c: p2c[c]['chain1_std']['ok'] for c in CKPTS}
    arch_acc = {c: p2c[c]['chain1_std']['acc'] for c in CKPTS}

    per_ckpt = {}
    all_rows = {}
    for name in CKPTS:
        nm, meta, rows = run_ckpt(BASE / name, cases, cid)
        all_rows[nm] = rows
        per_ckpt[nm] = meta
        print(json.dumps(dict(ckpt=nm, calib_ok=meta['calib_ok'], n=meta['n']), ensure_ascii=False), flush=True)

    calib_bad = [c for c in CKPTS if per_ckpt[c]['calib_ok'] != arch_ok[c]]

    # assemble state matrices: primary std/L12; secondary std/L6; control cwo/L12
    mats = {}
    for c in CKPTS:
        mats[c] = dict(
            std_L12=np.stack([r['std']['L12'].astype(np.float32) for r in all_rows[c]]),
            std_L6=np.stack([r['std']['L6'].astype(np.float32) for r in all_rows[c]]),
            cwo_L12=np.stack([r['cwo']['L12'].astype(np.float32) for r in all_rows[c]]),
            top5=[r['std']['top5'] for r in all_rows[c]])

    probe = {}
    for c in CKPTS:
        p12 = loo_pca_acc(mats[c]['std_L12'], labels)
        p12c = loo_cos_acc(mats[c]['std_L12'], labels)
        p6 = loo_pca_acc(mats[c]['std_L6'], labels)
        pcwo = loo_pca_acc(mats[c]['cwo_L12'], labels)
        probe[c] = dict(pca_L12=round(p12, 4), cos_L12=round(p12c, 4),
                        pca_L6=round(p6, 4), cwo_pca_L12=round(pcwo, 4))
        print(json.dumps(dict(ckpt=c, **probe[c]), ensure_ascii=False), flush=True)

    # null: primary endpoint (std_L12) + control (cwo_L12), per ckpt
    nulls = {}
    for c in CKPTS:
        nulls[c] = dict(
            std=shuffle_null(mats[c]['std_L12'], labels),
            cwo=shuffle_null(mats[c]['cwo_L12'], labels))
        print(json.dumps(dict(ckpt=c, null_std=nulls[c]['std'], null_cwo=nulls[c]['cwo']), ensure_ascii=False), flush=True)

    # cross-ckpt transfer (main centroids)
    transfer = centroid_transfer(mats['main']['std_L12'], labels,
                                 [mats[c]['std_L12'] for c in CKPTS], CKPTS)

    # verdicts (prereg order: TECH -> NULL -> FLAT -> TRACKS -> MIXED)
    pr = [probe[c]['pca_L12'] for c in CKPTS]
    pr_by = dict(zip(CKPTS, pr))
    null95 = {c: nulls[c]['std']['p95'] for c in CKPTS}
    below_null = [c for c in CKPTS if pr_by[c] <= null95[c]]
    mv = float(np.mean([pr_by[v] for v in VALLEYS]))
    mp = float(np.mean([pr_by[p] for p in PEAKS]))
    bv = float(np.mean([arch_acc[v] for v in VALLEYS]))
    bp = float(np.mean([arch_acc[p] for p in PEAKS]))
    from scipy.stats import spearmanr
    rho_probe_behav = round(float(spearmanr(pr, [arch_acc[c] for c in CKPTS]).statistic), 4)
    if roundtrip_bad or calib_bad:
        verdict = dict(verdict=f'TECH-FAIL（roundtrip_bad={roundtrip_bad} calib_bad={calib_bad}）',
                       next_step='禁解读；核查材料/计分')
    elif len(below_null) >= TH['null_frac']:
        verdict = dict(verdict=f"NULL-GEOMETRY（{len(below_null)}/6 ckpt 探针≤洗牌p95：{below_null}；发射位残差流无 taught 色线性结构，D7）",
                       next_step='几何缺席与嵌入行否定合并；查 NL 侧几何或头输出空间')
    elif mv >= TH['flat_cap'] and abs(mv - mp) < TH['flat_gap'] and (bp - bv) >= TH['behav_gap']:
        verdict = dict(verdict=f"GEOMETRY-FLAT-BEHAVIOR-OSCILLATORY（E1：谷探针均值={mv:.3f}≥0.60，|谷−峰|={abs(mv-mp):.3f}<0.10，行为谷峰差={bp-bv:.3f}≥0.25——几何平坦而行为振荡，门在下游发射竞争）",
                       next_step='发射竞争位（logit 层）几何不变性的机制定位；写入 MEMO')
    elif rho_probe_behav >= TH['track_rho'] and mv < mp - TH['track_gap']:
        verdict = dict(verdict=f"GEOMETRY-TRACKS-BEHAVIOR（E2：rho={rho_probe_behav}≥0.70，谷−峰={mv-mp:.3f}<−0.15——发射位几何随行为重组）",
                       next_step='谷点几何重组的性质（旋转/塌缩）细分')
    else:
        verdict = dict(verdict=f'MIXED-PARTIAL（D16：mv={mv:.3f} mp={mp:.3f} rho={rho_probe_behav} below_null={len(below_null)}/6）',
                       next_step='升样本量或改探针族（logistic CV）复测')

    # control specificity check (no gate): cwo probe should sit at null
    ctrl_fail = [c for c in CKPTS if probe[c]['cwo_pca_L12'] > null95[c] + TH['ctrl_tol']]

    # profile: deep-valley other-token identity (top1 non-colour token freq)
    cid_ids = {i for v in cid.values() for i in v}
    nl_ids = P2E.NL_IDS
    deep = {}
    for c in CKPTS:
        cnt = {}
        for t5 in mats[c]['top5']:
            t0 = t5[0]
            key = ('color', t0['tok']) if t0['id'] in cid_ids else (('nl', t0['tok']) if t0['id'] in nl_ids else ('other', t0['tok']))
            cnt[key] = cnt.get(key, 0) + 1
        deep[c] = {f'{k[0]}:{k[1]}': v for k, v in sorted(cnt.items(), key=lambda kv: -kv[1])}

    # spearman(probe, p2e nl-color gap) profile
    p2e_rep = json.loads((REPO / 'tests/gpt5/result/unaided_colour_p2e_pythia_newline/report.json').read_text(encoding='utf-8'))
    gap = p2e_rep['nl_gap_spearman_vs_chain1acc']['gap']
    rho_probe_gap = round(float(spearmanr(pr, gap).statistic), 4)

    report = dict(kind='p2f-geoprobe', phase=3825, ckpts=CKPTS, valleys=VALLEYS, peaks=PEAKS,
        prereg='COLOUR_P2F_PYTHIA_GEOPROBE_PREREG_v1.md',
        verdict=verdict, probe=probe, nulls=nulls, transfer=transfer,
        arch_ok=arch_ok, arch_acc=arch_acc, calib=dict(per_ckpt={c: per_ckpt[c]['calib_ok'] for c in CKPTS}, bad=calib_bad),
        roundtrip_bad=roundtrip_bad, rho_probe_behav=rho_probe_behav, rho_probe_nl_gap=rho_probe_gap,
        flat_stats=dict(valley=round(mv, 4), peak=round(mp, 4), behav_valley=round(bv, 4), behav_peak=round(bp, 4)),
        ctrl_fail=ctrl_fail, deep_valley_top1=deep, th=TH,
        note='探针=LOO 最近质心（PCA-8 逐折重拟合）；行为锚=贪心 ok 匹配 P2c 归档；探针 acc MDE≈0.17（D23）')
    (OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    (OUT / 'scan_results.jsonl').write_text('\n'.join(
        json.dumps(dict(ckpt=c, **probe[c], calib_ok=per_ckpt[c]['calib_ok'],
                        null_std=nulls[c]['std']['p95'], null_cwo=nulls[c]['cwo']['p95']), ensure_ascii=False)
        for c in CKPTS) + '\n', encoding='utf-8')
    np.savez_compressed(OUT / 'states.npz',
                        **{f'{c}_{k}': mats[c][k].astype(np.float16)
                           for c in CKPTS for k in ('std_L12', 'std_L6', 'cwo_L12')})
    print('P2F-VERDICT:', json.dumps(verdict, ensure_ascii=False), flush=True)
    print('p2f done ->', OUT / 'report.json', flush=True)


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        selftest()
    else:
        main()
