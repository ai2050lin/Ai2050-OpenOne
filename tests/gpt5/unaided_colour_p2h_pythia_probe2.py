# -*- coding: utf-8 -*-
"""P2h pythia probe round-2: logistic CV + n=64 (Phase 3827, CPU).

P2f (3825) MIXED-PARTIAL: centroid probe weak-nonzero (0/6 <= shuffle p95,
0.22-0.34), valley mean 0.323 < 0.60, rho(probe, behaviour) = -0.85 (reversed).
Hard limits: n=32 (MDE ~0.17), single probe family. This round: multinomial
logistic probe (StandardScaler + PCA-16 refit per fold, LOO CV), n=64 via
anchor set (original 32 chain1, bit-identical to P2b material) + extension
set (32 new chain1, disjoint pseudowords, balanced taught assignment).

Design frozen in prereg COLOUR_P2H_PYTHIA_PROBE2_PREREG_v1:
- 6 ckpts (valleys 96000/101000/103000, peaks 104000/106000, main anchor).
- States: emission-position (prompt last) residual stream std_L12 (primary),
  std_L6 (profile), cwo_L12 (specificity control).
- Null: 100 label permutations through the same LOO pipeline (PCA per fold
  refit once, label-independent, reused across perms), p95.
- Gates: roundtrip 64/64; behaviour anchor = anchor-set greedy ok == P2c
  archived; ext-set class coverage (every class >= 2); cwo <= null p95+0.05.
- Verdicts: TECH-FAIL / NULL-GEOMETRY-ROBUST / GEOMETRY-FLAT-BEHAVIOR-
  OSCILLATORY (E1) / GEOMETRY-TRACKS-BEHAVIOR (E2) / GEOMETRY-WEAK-STATIC
  (E1) / MIXED-PARTIAL (D16).

Usage: python unaided_colour_p2h_pythia_probe2.py [selftest]
"""
import json
import importlib.util
from pathlib import Path
import numpy as np

REPO = next(p for p in Path(__file__).resolve().parents if (p / 'deploy/storage_policy.json').is_file())
OUT = REPO / 'tests/gpt5/result/unaided_colour_p2h_pythia_probe2'
OUT.mkdir(parents=True, exist_ok=True)

import torch
from transformers import GPTNeoXForCausalLM
torch.set_num_threads(4)

spec = importlib.util.spec_from_file_location(
    'p2e', REPO / 'tests/gpt5/unaided_colour_p2e_pythia_newline.py')
P2E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P2E)

sp2 = importlib.util.spec_from_file_location(
    'p2b', REPO / 'tests/gpt5/unaided_colour_p2b_pythia_crystal.py')
P2B = importlib.util.module_from_spec(sp2)
sp2.loader.exec_module(P2B)

TOK = P2E.TOK
BASE = REPO / 'models/hf/pythia-160m'
DEVICE = 'cpu'
CKPTS = ['main', 'step96000', 'step101000', 'step103000', 'step104000', 'step106000']
VALLEYS = ['step96000', 'step101000', 'step103000']
PEAKS = ['step104000', 'step106000']
SEED2 = 2026120819
TH = dict(flat_cap=.60, flat_gap=.10, behav_gap=.25, track_rho=.70, track_gap=.15,
          null_frac=5, ctrl_tol=.05)
N_PERM = 100
PCA_DIM = 16

from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def enc(txt):
    return P2E.enc(txt)


# ---------- material: extension set ----------

def build_ext_chain1():
    """Mirror P2b chain1 with SEED2; balanced taught assignment (11 colours
    shuffled x3, take 32 -> every class 2-3 cases); disjoint pseudowords via
    rejection sampling over seeds (word space is small, seeds collide)."""
    orig_words = set(P2B.gen_pseudowords(P2B.N_PAIRS * 3))
    words, s = [], SEED2
    while len(words) < 64:
        cand = [w for w in P2B.gen_pseudowords(64, seed=s) if w not in orig_words]
        for w in cand:
            if w not in words:
                words.append(w)
        s += 1
        assert s < SEED2 + 50, 'disjoint pseudoword sampling exhausted'
    words = words[:64]
    rng = np.random.default_rng(SEED2)
    colors = list(P2B.COLORS)
    taught_pool = colors * 3
    rng.shuffle(taught_pool)
    cases = []
    for pi in range(32):
        A, B = words[2 * pi], words[2 * pi + 1]
        col = taught_pool[pi]
        s_teach = f'The {A} is {col}.'
        s_fill = P2B.FILL[pi % 2]
        s_rel = f'The {B} has the same color as the {A}.'
        prompt = ''.join(s + '\n' for s in (s_teach, s_fill, s_rel)) \
            + f'{P2B.ASK_PRE} {B}? Answer:'
        cases.append(dict(group='chain1', pair=pi, taught=col, asked=B, prompt=prompt))
    from collections import Counter
    cnt = Counter(c['taught'] for c in cases)
    assert len(cnt) == 11 and min(cnt.values()) >= 2, cnt
    return cases, words


# ---------- probe machinery ----------

def fold_pca(Xtr, k=PCA_DIM):
    """Standardize + PCA-k fitted on train rows only. Returns (scaler, pca)."""
    sc = StandardScaler().fit(Xtr)
    pca = PCA(n_components=k, svd_solver='full').fit(sc.transform(Xtr))
    return sc, pca


def loo_logistic_acc(X, y, k=PCA_DIM, seed=20261208):
    """LOO CV multinomial logistic on PCA-k (scaler+PCA refit per fold)."""
    n = len(y)
    ok = 0
    for i in range(n):
        m = np.ones(n, dtype=bool); m[i] = False
        sc, pca = fold_pca(X[m], k)
        Ztr = pca.transform(sc.transform(X[m]))
        Zte = pca.transform(sc.transform(X[i:i + 1]))
        clf = LogisticRegression(max_iter=1000, random_state=seed)
        clf.fit(Ztr, y[m])
        ok += int(clf.predict(Zte)[0] == y[i])
    return ok / n


def logistic_null(X, y, n_perm=N_PERM, k=PCA_DIM, seed=20261208):
    """Label-permutation null for loo_logistic_acc. PCA/scaler projections are
    label-independent: compute per-fold projections once, reuse over perms."""
    rng = np.random.default_rng(seed)
    n = len(y)
    projs = []
    for i in range(n):
        m = np.ones(n, dtype=bool); m[i] = False
        sc, pca = fold_pca(X[m], k)
        Ztr = pca.transform(sc.transform(X[m]))
        Zte = pca.transform(sc.transform(X[i:i + 1]))
        projs.append((Ztr, Zte))
    accs = []
    for _ in range(n_perm):
        yp = rng.permutation(y)
        ok = 0
        for i in range(n):
            Ztr, Zte = projs[i]
            clf = LogisticRegression(max_iter=1000, random_state=seed)
            clf.fit(Ztr, yp[np.arange(n) != i])
            ok += int(clf.predict(Zte)[0] == yp[i])
        accs.append(ok / n)
    return dict(p95=round(float(np.percentile(accs, 95)), 4),
                mean=round(float(np.mean(accs)), 4),
                chance=round(1.0 / len(set(y.tolist())), 4), n_perm=n_perm)


def train_test_probe(Xtr, ytr, Xte, yte, k=PCA_DIM, seed=20261208):
    """Logistic trained on (scaler+PCA fit of) train, tested on test."""
    sc, pca = fold_pca(Xtr, k)
    clf = LogisticRegression(max_iter=1000, random_state=seed)
    clf.fit(pca.transform(sc.transform(Xtr)), ytr)
    return float((clf.predict(pca.transform(sc.transform(Xte))) == yte).mean())


def loo_pca_acc(X, y, k=8):
    """P2f continuity probe: LOO nearest-centroid euclidean in PCA-k."""
    n = len(y)
    ok = 0
    for i in range(n):
        m = np.ones(n, dtype=bool); m[i] = False
        mu = X[m].mean(axis=0)
        Xc = X[m] - mu
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        Zi = (X[i] - mu) @ vt[:k].T
        Zr = Xc @ vt[:k].T
        labs = y[m]
        cents = {l: Zr[labs == l].mean(axis=0) for l in set(labs.tolist())}
        pred = min(cents, key=lambda l: float(((cents[l] - Zi) ** 2).sum()))
        ok += int(pred == y[i])
    return ok / n


# ---------- selftest ----------

def selftest():
    rng = np.random.default_rng(7)
    # 1) separable same-scale clusters -> logistic LOO == 1.0
    centers = rng.normal(0, 1, (3, 64)) * 5
    X = np.concatenate([centers[c] + rng.normal(0, .1, (12, 64)) for c in range(3)])
    y = np.repeat(np.arange(3), 12)
    a = loo_logistic_acc(X, y, k=4)
    assert a == 1.0, a
    # 2) null on true labels of pure noise ~ chance; p95 sane
    Xn = rng.normal(0, 1, (33, 64))
    yn = np.repeat(np.arange(3), 11)
    an = loo_logistic_acc(Xn, yn, k=4)
    nn = logistic_null(Xn, yn, n_perm=20, k=4, seed=1)
    assert an <= 0.6 and nn['p95'] <= 0.7, (an, nn)
    assert abs(nn['mean'] - an) < 0.3, (nn, an)
    # 3) train-test probe: stratified split (8 train / 4 test per class)
    tr_idx = np.concatenate([np.arange(c * 12, c * 12 + 8) for c in range(3)])
    te_idx = np.concatenate([np.arange(c * 12 + 8, c * 12 + 12) for c in range(3)])
    t = train_test_probe(X[tr_idx], y[tr_idx], X[te_idx], y[te_idx], k=4)
    assert t >= 0.9, t
    # 4) centroid continuity probe on separable clusters
    assert loo_pca_acc(X, y, k=4) == 1.0
    # 5) ext material: 32 cases, 64 disjoint pseudowords, coverage asserted in builder
    cases, words = build_ext_chain1()
    assert len(cases) == 32 and len(words) == 64
    assert not (set(words[:64]) & set(P2B.gen_pseudowords(P2B.N_PAIRS * 3)))
    print('P2H-SELFTEST-OK')


# ---------- state collection ----------

def run_ckpt(ckpt_dir, anchor_cases, ext_cases, cid):
    model = GPTNeoXForCausalLM.from_pretrained(str(ckpt_dir), torch_dtype=torch.float32).to(DEVICE).eval()
    rows = []
    calib_ok = 0
    for is_ext, cases in ((False, anchor_cases), (True, ext_cases)):
        for case in cases:
            filler = case['prompt'].split('\n')[1]
            B = case['asked']
            p_std = case['prompt']
            p_cwo = f'{filler}\nThe {B} is'
            if not is_ext:
                pred = P2E.greedy_first_color(model, enc(p_std).ids, cid)
                calib_ok += int(pred == case['taught'])
            with torch.no_grad():
                outp = model(torch.tensor([enc(p_std).ids]), output_hidden_states=True)
            hs = outp.hidden_states
            rec = dict(ext=is_ext, taught=case['taught'],
                       std_L12=hs[-1][0, -1].numpy().astype(np.float16),
                       std_L6=hs[6][0, -1].numpy().astype(np.float16))
            with torch.no_grad():
                outc = model(torch.tensor([enc(p_cwo).ids]), output_hidden_states=True)
            rec['cwo_L12'] = outc.hidden_states[-1][0, -1].numpy().astype(np.float16)
            rows.append(rec)
    del model
    return ckpt_dir.name, dict(calib_ok=calib_ok, n=len(rows)), rows


def main():
    anchor = [c for c in P2B.build_cases() if c['group'] == 'chain1']
    ext, ext_words = build_ext_chain1()
    rts = [TOK.decode(enc(c['prompt']).ids) == c['prompt']
           for c in anchor + ext]
    roundtrip_bad = sum(1 for r in rts if not r)
    cid = P2E.build_color_ids()
    # labels: anchor rows first (P2B order), ext rows after; same class indexing
    labels_anchor = np.array([sorted(cid).index(c['taught']) for c in anchor])
    labels_ext = np.array([sorted(cid).index(c['taught']) for c in ext])
    labels = np.concatenate([labels_anchor, labels_ext])
    assert len(set(labels.tolist())) == 11

    # behaviour anchor: archived P2c chain1_std ok counts (prereg-frozen)
    p2c = {json.loads(s)['ckpt']: json.loads(s) for s in
           (REPO / 'tests/gpt5/result/unaided_colour_p2c_pythia_oscmech/scan_results.jsonl').read_text(encoding='utf-8').splitlines()}
    arch_ok = {c: p2c[c]['chain1_std']['ok'] for c in CKPTS}
    arch_acc = {c: p2c[c]['chain1_std']['acc'] for c in CKPTS}

    per_ckpt, all_rows = {}, {}
    for name in CKPTS:
        nm, meta, rows = run_ckpt(BASE / name, anchor, ext, cid)
        all_rows[nm] = rows
        per_ckpt[nm] = meta
        print(json.dumps(dict(ckpt=nm, calib_ok=meta['calib_ok'], n=meta['n']), ensure_ascii=False), flush=True)

    calib_bad = [c for c in CKPTS if per_ckpt[c]['calib_ok'] != arch_ok[c]]

    mats = {}
    for c in CKPTS:
        rs = all_rows[c]
        mats[c] = dict(
            std_L12=np.stack([r['std_L12'].astype(np.float32) for r in rs]),
            std_L6=np.stack([r['std_L6'].astype(np.float32) for r in rs]),
            cwo_L12=np.stack([r['cwo_L12'].astype(np.float32) for r in rs]),
            ext_mask=np.array([r['ext'] for r in rs]))

    probe = {}
    for c in CKPTS:
        X = mats[c]['std_L12']
        p12 = loo_logistic_acc(X, labels)
        pa = loo_logistic_acc(X[:32], labels_anchor)   # anchor-only comparability
        pc = loo_pca_acc(X, labels)                     # P2f continuity
        p6 = loo_logistic_acc(mats[c]['std_L6'], labels)
        pcwo = loo_logistic_acc(mats[c]['cwo_L12'], labels)
        tr = train_test_probe(X[:32], labels_anchor, X[32:], labels_ext)
        probe[c] = dict(logistic_L12=round(p12, 4), logistic_anchor32=round(pa, 4),
                        centroid_L12=round(pc, 4), logistic_L6=round(p6, 4),
                        cwo_logistic_L12=round(pcwo, 4), anchor_to_ext_transfer=round(tr, 4))
        print(json.dumps(dict(ckpt=c, **probe[c]), ensure_ascii=False), flush=True)

    nulls = {}
    for c in CKPTS:
        nulls[c] = dict(std=logistic_null(mats[c]['std_L12'], labels),
                        cwo=logistic_null(mats[c]['cwo_L12'], labels))
        print(json.dumps(dict(ckpt=c, null_std=nulls[c]['std'], null_cwo=nulls[c]['cwo']), ensure_ascii=False), flush=True)

    # verdicts (prereg order)
    pr = [probe[c]['logistic_L12'] for c in CKPTS]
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
        verdict = dict(verdict=f'NULL-GEOMETRY-ROBUST（{len(below_null)}/6 ckpt logistic≤洗牌p95：{below_null}；P2f 弱信号降级为低功效伪影，探针族同口径禁再开）',
                       next_step='E 记 NULL；几何线收束，转向 logit 竞争层机制')
    elif mv >= TH['flat_cap'] and abs(mv - mp) < TH['flat_gap'] and (bp - bv) >= TH['behav_gap']:
        verdict = dict(verdict=f'GEOMETRY-FLAT-BEHAVIOR-OSCILLATORY（E1：谷 logistic 均值={mv:.3f}≥0.60，|谷−峰|={abs(mv-mp):.3f}<0.10，行为谷峰差={bp-bv:.3f}≥0.25）',
                       next_step='发射竞争位几何不变性的机制定位')
    elif rho_probe_behav >= TH['track_rho'] and mv < mp - TH['track_gap']:
        verdict = dict(verdict=f'GEOMETRY-TRACKS-BEHAVIOR（E2：rho={rho_probe_behav}≥0.70，谷−峰={mv-mp:.3f}<−0.15）',
                       next_step='谷点几何重组性质细分')
    elif len(below_null) <= 1 and mv < TH['flat_cap'] and abs(rho_probe_behav) < TH['track_rho']:
        verdict = dict(verdict=f'GEOMETRY-WEAK-STATIC（E1：{6-len(below_null)}/6 ckpt>p95 结构稳健，谷均值={mv:.3f}<0.60，|rho|={abs(rho_probe_behav):.3f}<0.70——弱几何稳健且与行为无关）',
                       next_step='P2f 反向 rho 裁决：本轮 rho 并列解读；几何线收束评估')
    else:
        verdict = dict(verdict=f'MIXED-PARTIAL（D16：mv={mv:.3f} mp={mp:.3f} rho={rho_probe_behav} below_null={len(below_null)}/6）',
                       next_step='探针族 D12 3/3 决策点')

    ctrl_fail = [c for c in CKPTS if probe[c]['cwo_logistic_L12'] > nulls[c]['cwo']['p95'] + TH['ctrl_tol']]

    # profile: probe vs P2e nl-gap
    p2e_rep = json.loads((REPO / 'tests/gpt5/result/unaided_colour_p2e_pythia_newline/report.json').read_text(encoding='utf-8'))
    gap = p2e_rep['nl_gap_spearman_vs_chain1acc']['gap']
    rho_probe_gap = round(float(spearmanr(pr, gap).statistic), 4)

    report = dict(kind='p2h-probe2', phase=3827, ckpts=CKPTS, valleys=VALLEYS, peaks=PEAKS,
        prereg='COLOUR_P2H_PYTHIA_PROBE2_PREREG_v1.md',
        verdict=verdict, probe=probe, nulls=nulls, arch_ok=arch_ok, arch_acc=arch_acc,
        calib=dict(per_ckpt={c: per_ckpt[c]['calib_ok'] for c in CKPTS}, bad=calib_bad),
        roundtrip_bad=roundtrip_bad, rho_probe_behav=rho_probe_behav, rho_probe_nl_gap=rho_probe_gap,
        flat_stats=dict(valley=round(mv, 4), peak=round(mp, 4), behav_valley=round(bv, 4), behav_peak=round(bp, 4)),
        ctrl_fail=ctrl_fail, th=TH, n_perm=N_PERM, pca_dim=PCA_DIM,
        ext_material=dict(seed=SEED2, words=ext_words,
                          taught_counts={w: int((labels_ext == i).sum()) for i, w in enumerate(sorted(cid))}),
        note='主探针=StandardScaler+PCA-16 逐折重拟合+multinomial logistic LOO（n=64）；行为锚=锚集 32 贪心 ok 匹配 P2c 归档；MDE≈0.12（D23）')
    (OUT / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    (OUT / 'scan_results.jsonl').write_text('\n'.join(
        json.dumps(dict(ckpt=c, **probe[c], calib_ok=per_ckpt[c]['calib_ok'],
                        null_std=nulls[c]['std']['p95'], null_cwo=nulls[c]['cwo']['p95']), ensure_ascii=False)
        for c in CKPTS) + '\n', encoding='utf-8')
    np.savez_compressed(OUT / 'states.npz',
                        **{f'{c}_{k}': mats[c][k].astype(np.float16)
                           for c in CKPTS for k in ('std_L12', 'std_L6', 'cwo_L12')})
    print('P2H-VERDICT:', json.dumps(verdict, ensure_ascii=False), flush=True)
    print('p2h done ->', OUT / 'report.json', flush=True)


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        selftest()
    else:
        main()
