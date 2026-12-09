# -*- coding: utf-8 -*-
"""P3b (Phase 3838): GLM-9B emission-site geometry probe (P2h cross-architecture).

Probe pipeline ported verbatim from unaided_colour_p2h_pythia_probe2.py
(fold_pca / LOO logistic / permutation null); engine + material reuse from
unaided_colour_p3a_glm9_rmsnorm.py (C21 archive 256 rows, base + conflict-ask-en).
Prereg: COLOUR_P3B_GLM9_GEOPROBE_PREREG_v1.md
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5'), str(REPO)]

from c022_bounded_bf16_reader import bounded_engine  # noqa: E402
from kv_bf_glm9 import Engine  # noqa: E402
from shared.dist_protocol.mechanism_trace import GpuLease  # noqa: E402

COLORS = 'black blue brown gray green orange pink purple red white yellow'.split()
ARCHIVE = REPO / 'tests/gpt5/result/unaided_colour_c21_glm9_zhconflict_v1'
OUT = REPO / 'tests/gpt5/result/unaided_colour_p3b_glm9_geoprobe'
ARMS = ('base', 'conflict-ask-en')
EPS = 1.5625e-07
WIDTH = 192
BATCH = 12
SMOKE_N = 12
MID_LAYER = 20
N_BLOCKS = 40
PCA_DIM = 16
N_PERM = 100
N_PERM_MID = 50
N_PERM_SMOKE = 5
AGREE_PERM = 100
SEED = 2026120823


def load_material():
    qs = [json.loads(l) for l in open(ARCHIVE / 'questions.jsonl', encoding='utf-8')]
    cr = {x['case_id']: x for x in (json.loads(l) for l in open(ARCHIVE / 'case_results.jsonl', encoding='utf-8'))}
    proto = json.load(open(ARCHIVE / 'protocol.json', encoding='utf-8'))
    choices = proto['analysis']['selection']['choices']
    assert len(choices) == 22, len(choices)
    rows = []
    for q in qs:
        if q['group'] not in ARMS:
            continue
        c = cr[q['case_id']]
        assert c['group'] == q['group']
        rows.append(dict(q, arm=q['group'], taught=c['taught'], anchor_winner=c['winner']))
    assert len(rows) == 256, len(rows)
    return rows, choices


def forward_two_layers(model, rows):
    """Right-padded causal forward; captures emission-site hidden at MID_LAYER and
    last block (pre-final-norm). Returns (H_mid, H_last, order) fp32 cpu."""
    t = model.t
    Hm, Hl, order = [], [], []
    for st in range(0, len(rows), BATCH):
        chunk = rows[st:st + BATCH]
        n = len(chunk)
        padded = chunk + [chunk[-1]] * (BATCH - n)
        ids = t.full((BATCH, WIDTH), model.tok.pad_token_id, dtype=t.long, device='cuda')
        vb = t.zeros((BATCH, WIDTH), dtype=t.bool, device='cuda')
        for i, q in enumerate(padded):
            m = len(q['input_ids'])
            ids[i, -m:] = t.tensor(q['input_ids'], device='cuda')
            vb[i, -m:] = True
        pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
        mask = vb[:, None, None, :] & t.ones(WIDTH, WIDTH, dtype=t.bool, device='cuda').tril()
        x0 = model.decoder.embed_tokens(ids)
        ang = model.rope(x0.cuda(), pos)
        xb = x0.cuda()
        for b in range(N_BLOCKS):
            with model.block(b) as layer:
                q, k, v = model.qkv(layer, xb, ang)
                z = model.attention(layer, q, k, v, mask).reshape_as(xb)
                p = xb + layer.self_attn.o_proj(z)
                h = layer.post_attention_layernorm(p)
                hh = model.mlp_hidden(layer, h)
                xb = p + layer.mlp.down_proj(hh)
            if b == MID_LAYER:
                Hm.append(xb[:n, -1].float().cpu().numpy())
        Hl.append(xb[:n, -1].float().cpu().numpy())
        order += [c['case_id'] for c in chunk]
        print(f'packet {st // BATCH + 1}/{(len(rows) + BATCH - 1) // BATCH} done', flush=True)
    return np.concatenate(Hm, 0), np.concatenate(Hl, 0), order


def rmsnorm_gpu(model, h, gamma_w):
    t = model.t
    xh = h * t.rsqrt(h.pow(2).mean(-1, keepdim=True) + EPS)
    return model.model.lm_head(xh * gamma_w).float()


def gamma_semantics_probe(model):
    t = model.t
    g = t.as_tensor(t.zeros(8, 4096, device='cuda').normal_().float() * 2 + 4, device='cuda').to(t.bfloat16)
    out_mod = model.decoder.norm(g).float()
    w = model.decoder.norm.weight
    out_w = (g * t.rsqrt(g.pow(2).mean(-1, keepdim=True) + EPS) * w).float()
    out_1pw = (g * t.rsqrt(g.pow(2).mean(-1, keepdim=True) + EPS) * (1 + w)).float()
    mis_w = float((out_mod - out_w).abs().max())
    mis_1pw = float((out_mod - out_1pw).abs().max())
    assert mis_w < 0.1 and mis_w < mis_1pw / 10, (mis_w, mis_1pw)
    return ('w', mis_w) if mis_w <= mis_1pw else ('1+w', mis_1pw)


def winner_cols(lg, choices):
    """22-column logsumexp scores -> winner col index (C21口径)."""
    S = np.stack([np.logaddexp.reduce(lg[:, ids], axis=-1) for ids in choices], axis=-1)
    return S.argmax(-1), S


# ---------- probe machinery (ported verbatim from P2h) ----------

def fold_pca(Xtr, k=PCA_DIM):
    sc = StandardScaler().fit(Xtr)
    pca = PCA(n_components=k, svd_solver='full').fit(sc.transform(Xtr))
    return sc, pca


def loo_projs(X, k=PCA_DIM):
    """Per-fold (train-projection, test-projection) computed once; label-independent."""
    n = len(X)
    projs = []
    for i in range(n):
        m = np.ones(n, dtype=bool); m[i] = False
        sc, pca = fold_pca(X[m], k)
        projs.append((pca.transform(sc.transform(X[m])), pca.transform(sc.transform(X[i:i + 1]))))
    return projs


def loo_lr_acc(projs, y, seed):
    ok = 0
    preds = []
    for i, (Ztr, Zte) in enumerate(projs):
        clf = LogisticRegression(max_iter=1000, random_state=seed)
        clf.fit(Ztr, y[np.arange(len(y)) != i])
        p = clf.predict(Zte)[0]
        preds.append(p)
        ok += int(p == y[i])
    return ok / len(y), np.array(preds)


def loo_acc_null(X, y, n_perm, k=PCA_DIM, seed=SEED):
    """LOO acc + label-permutation null sharing the same per-fold projections."""
    projs = loo_projs(X, k)
    acc, preds = loo_lr_acc(projs, y, seed)
    rng = np.random.default_rng(seed + 1)
    accs = []
    for _ in range(n_perm):
        a, _ = loo_lr_acc(projs, rng.permutation(y), seed)
        accs.append(a)
    null = dict(p95=round(float(np.percentile(accs, 95)), 4),
                mean=round(float(np.mean(accs)), 4),
                chance=round(1.0 / len(set(y.tolist())), 4), n_perm=n_perm)
    return acc, preds, null


def train_test_probe(Xtr, ytr, Xte, yte, k=PCA_DIM, seed=SEED):
    sc, pca = fold_pca(Xtr, k)
    clf = LogisticRegression(max_iter=1000, random_state=seed)
    clf.fit(pca.transform(sc.transform(Xtr)), ytr)
    return float((clf.predict(pca.transform(sc.transform(Xte))) == yte).mean())


def transfer_null(Xtr, ytr, Xte, yte, n_perm, k=PCA_DIM, seed=SEED):
    """Null for transfer: permute TRAIN labels only, test labels fixed."""
    sc, pca = fold_pca(Xtr, k)
    Ztr = pca.transform(sc.transform(Xtr))
    Zte = pca.transform(sc.transform(Xte))
    rng = np.random.default_rng(seed + 2)
    accs = []
    for _ in range(n_perm):
        clf = LogisticRegression(max_iter=1000, random_state=seed)
        clf.fit(Ztr, rng.permutation(ytr))
        accs.append(float((clf.predict(Zte) == yte).mean()))
    return dict(p95=round(float(np.percentile(accs, 95)), 4),
                mean=round(float(np.mean(accs)), 4), n_perm=n_perm)


def agreement_null(pc, bc, n_perm=AGREE_PERM, seed=SEED):
    """Decoupling test: agreement of probe-correct vs behavior-correct vs permutation null."""
    obs = float((pc == bc).mean())
    rng = np.random.default_rng(seed + 3)
    ag = [float((rng.permutation(pc) == bc).mean()) for _ in range(n_perm)]
    return dict(obs=round(obs, 4), p95=round(float(np.percentile(ag, 95)), 4),
                mean=round(float(np.mean(ag)), 4), n_perm=n_perm)


# ---------- verdict ----------

def verdict_from(core_ok, pooled_acc, decoupled, noun_ok, main_ok, arm_ok):
    if not main_ok and not arm_ok[0] and not arm_ok[1]:
        return 'NULL-GEOMETRY-XARCH'
    if pooled_acc >= 0.60 and not decoupled:
        return 'GEOMETRY-STRONG-LOCKED'
    if core_ok >= 4 and pooled_acc < 0.60 and decoupled and noun_ok:
        return 'GEOMETRY-WEAK-STATIC-XARCH'
    return 'MIXED'


def report(vname, det):
    if vname == 'NULL-GEOMETRY-XARCH':
        msg = ('NULL-GEOMETRY-XARCH：main 与两 per-arm 探针均不超各自置换 p95——GLM 发射位 taught 色几何缺席，'
               'P2h 弱几何降级为 pythia 特性（E 记 NULL，同口径禁再开）。')
    elif vname == 'GEOMETRY-STRONG-LOCKED':
        msg = ('GEOMETRY-STRONG-LOCKED（E1）：pooled 探针 acc≥0.60 且逐案例探针对错与行为对错一致率超置换 p95'
               '——几何与行为锁定，与 P2h 弱静态解耦相悖，跨架构分歧如实并列。')
    elif vname == 'GEOMETRY-WEAK-STATIC-XARCH':
        msg = ('GEOMETRY-WEAK-STATIC-XARCH（E1）：core 探针 ≥4/5 超置换 p95（弱几何跨架构稳健存在），'
               'pooled acc<0.60、逐案例一致率不超 p95（与行为解耦）、noun 特异性门过——P2h 结论跨架构复验，'
               '「几何=被动印记」获得第二架构支持。')
    else:
        msg = 'MIXED（D16）：未达任一预注册分支，剖面如实并列。'
    return msg


def selftest():
    rows, choices = load_material()
    assert len(rows) == 256
    arms = {a: sum(1 for r in rows if r['arm'] == a) for a in ARMS}
    assert arms['base'] == 128 and arms['conflict-ask-en'] == 128, arms
    print('SELFTEST-1 material 256 ok:', arms)
    cnt = {}
    for r in rows:
        cnt[r['taught']] = cnt.get(r['taught'], 0) + 1
    assert len(cnt) == 11 and min(cnt.values()) >= 5, cnt
    nouns = {r['noun'] for r in rows}
    assert 2 <= len(nouns) <= 64, len(nouns)
    print(f'SELFTEST-2 coverage ok (11 taught, min={min(cnt.values())}; nouns={len(nouns)})')
    assert max(len(r['input_ids']) for r in rows) <= WIDTH
    for r in rows:
        assert r['anchor_winner'].startswith(('en:', 'zh:')), r['anchor_winner']
    print('SELFTEST-3 width + anchor format ok')
    # synthetic: separable clusters -> loo acc 1.0, null below
    rng = np.random.default_rng(7)
    centers = rng.normal(0, 1, (3, 64)) * 5
    X = np.concatenate([centers[c] + rng.normal(0, .1, (12, 64)) for c in range(3)])
    y = np.repeat(np.arange(3), 12)
    acc, preds, nn = loo_acc_null(X, y, n_perm=5, k=4, seed=1)
    assert acc == 1.0, acc
    assert nn['p95'] < 1.0, nn
    print(f'SELFTEST-4 separable ok (acc={acc}, null_p95={nn["p95"]})')
    # noise labels -> acc near chance, null sane
    Xn = rng.normal(0, 1, (33, 64))
    yn = np.repeat(np.arange(3), 11)
    an, _, nn2 = loo_acc_null(Xn, yn, n_perm=20, k=4, seed=2)
    assert an <= 0.6 and nn2['p95'] <= 0.7 and abs(nn2['mean'] - an) < 0.3, (an, nn2)
    print(f'SELFTEST-5 noise ok (acc={an:.3f}, p95={nn2["p95"]})')
    # transfer: shared class structure across halves -> transfer beats its null
    Xa = np.concatenate([centers[c] + rng.normal(0, .1, (8, 64)) for c in range(3)])
    ya = np.repeat(np.arange(3), 8)
    Xb = np.concatenate([centers[c] * 0.9 + rng.normal(0, .1, (8, 64)) for c in range(3)])
    yb = np.repeat(np.arange(3), 8)
    tr = train_test_probe(Xa, ya, Xb, yb, k=4)
    tn = transfer_null(Xa, ya, Xb, yb, n_perm=10, k=4, seed=3)
    assert tr > tn['p95'], (tr, tn)
    print(f'SELFTEST-6 transfer ok (tr={tr:.3f} > p95={tn["p95"]})')
    # agreement: independent -> obs<=p95; identical -> obs>p95
    pc = (rng.random(200) < 0.5)
    bc = (rng.random(200) < 0.5)
    g1 = agreement_null(pc, bc, n_perm=100, seed=4)
    assert g1['obs'] <= g1['p95'], g1
    g2 = agreement_null(pc, pc, n_perm=100, seed=5)
    assert g2['obs'] > g2['p95'], g2
    print(f'SELFTEST-7 agreement ok (indep obs={g1["obs"]}/p95={g1["p95"]}; locked obs={g2["obs"]})')
    for args in [(0, 0.5, True, True, False, (False, False)),
                 (5, 0.7, False, True, True, (True, True)),
                 (4, 0.4, True, True, True, (True, True)),
                 (2, 0.4, True, True, True, (True, True))]:
        assert isinstance(report(verdict_from(*args), None), str)
    print('SELFTEST-8 verdict branches ok')
    print('P3B-SELFTEST-OK')


def run(model, rows, choices, smoke=False):
    t = model.t
    tech = {}
    tok_ids = [model.tok.encode(' ' + c, add_special_tokens=False)[-1] for c in COLORS]
    assert len(set(tok_ids)) == 11, tok_ids
    sem, mis_sem = gamma_semantics_probe(model)
    tech['gamma_semantics'] = sem
    tech['gamma_semantics_mis'] = mis_sem
    if sem == 'w':
        gamma0_eff = model.decoder.norm.weight
    else:
        gamma0_eff = 1 + model.decoder.norm.weight
    nperm = N_PERM_SMOKE if smoke else N_PERM
    pcad = 8 if smoke else PCA_DIM  # smoke-only: per-arm LOO fold has 11 train rows < 16; full run keeps PCA_DIM=16
    sub_by_arm = {}
    H_by_arm, Hm_by_arm = {}, {}
    for arm in ARMS:
        sub = [r for r in rows if r['arm'] == arm]
        if smoke:
            sub = sub[:SMOKE_N]
        sub_by_arm[arm] = sub
        Hm, H, order = forward_two_layers(model, sub)
        assert order == [r['case_id'] for r in sub], 'row alignment broken'
        H_by_arm[arm] = H
        Hm_by_arm[arm] = Hm
    # identity gate (bf16 ulp floor; semantics hard-gated separately)
    h0 = t.as_tensor(H_by_arm['base'][:4], device='cuda').to(t.bfloat16)
    tech['rmsnorm_identity_mis'] = float((model.logits(h0).float() - rmsnorm_gpu(model, h0, gamma0_eff)).abs().max())
    assert tech['rmsnorm_identity_mis'] < 0.15, tech['rmsnorm_identity_mis']
    # behavior anchor from emission logits
    lg_by_arm, wc_by_arm, bc_by_arm = {}, {}, {}
    anch_bad = 0
    for arm in ARMS:
        sub = sub_by_arm[arm]
        lg = rmsnorm_gpu(model, t.as_tensor(H_by_arm[arm], device='cuda').to(t.bfloat16),
                         gamma0_eff).cpu().numpy()
        wc, _ = winner_cols(lg, choices)
        lg_by_arm[arm] = lg
        wc_by_arm[arm] = wc
        bc_by_arm[arm] = np.array([1.0 if (w < 11 and COLORS[w] == r['taught']) or
                                          (w >= 11 and COLORS[w - 11] == r['taught']) else 0.0
                                   for r, w in zip(sub, wc)])
        for r, w in zip(sub, wc):
            if r['anchor_winner'] != ('en:' + COLORS[w] if w < 11 else 'zh:' + COLORS[w - 11]):
                anch_bad += 1
    tech['anchor_mismatch'] = anch_bad
    if not smoke:
        assert anch_bad == 0, anch_bad
    # pooled arrays (explicit arm tag; no ci attribution)
    H_all = np.concatenate([H_by_arm[a] for a in ARMS], 0)
    Hm_all = np.concatenate([Hm_by_arm[a] for a in ARMS], 0)
    y_ta = np.array([r['taught'] for a in ARMS for r in sub_by_arm[a]])
    y_noun = np.array([r['noun'] for a in ARMS for r in sub_by_arm[a]])
    bc_all = np.concatenate([bc_by_arm[a] for a in ARMS], 0)
    arm_tag = np.array([a for a in ARMS for _ in sub_by_arm[a]])
    probes = {}
    acc_p, preds_p, null_p = loo_acc_null(H_all, y_ta, nperm, k=pcad)
    probes['main_pooled'] = dict(acc=round(acc_p, 4), null=null_p)
    accs_arm, nulls_arm = [], []
    for arm in ARMS:
        m = arm_tag == arm
        acc_a, _, nl = loo_acc_null(H_all[m], y_ta[m], nperm, k=pcad)
        accs_arm.append(acc_a)
        nulls_arm.append(nl)
        probes[f'arm_{arm}'] = dict(acc=round(acc_a, 4), null=nl)
    # cross-arm transfer (both directions)
    tr_res = {}
    for tr_arm, te_arm in (('base', 'conflict-ask-en'), ('conflict-ask-en', 'base')):
        mtr, mte = arm_tag == tr_arm, arm_tag == te_arm
        tr = train_test_probe(H_all[mtr], y_ta[mtr], H_all[mte], y_ta[mte], k=pcad)
        tn = transfer_null(H_all[mtr], y_ta[mtr], H_all[mte], y_ta[mte], nperm, k=pcad)
        tr_res[f'{tr_arm}->{te_arm}'] = dict(acc=round(tr, 4), null=tn, beats=tr > tn['p95'])
    # decoupling: probe LOO correctness vs behavior correctness
    pc_all = (preds_p == y_ta).astype(float)
    agr = agreement_null(pc_all, bc_all)
    # group-level profile (2 arms x 2 frames)
    groups, g_probe, g_beh = [], [], []
    for arm in ARMS:
        for fr in (0, 1):
            sel = np.array([(r['arm'] == arm and r['frame'] == fr)
                            for a in ARMS for r in sub_by_arm[a]])
            if sel.sum() >= 8:
                groups.append(f'{arm}/f{fr}')
                g_probe.append(round(float(pc_all[sel].mean()), 4))
                g_beh.append(round(float(bc_all[sel].mean()), 4))
    rho_group = (float(spearmanr(g_probe, g_beh).statistic) if len(groups) >= 4 and
                 np.std(g_probe) > 0 and np.std(g_beh) > 0 else None)
    # noun specificity control (L39)
    acc_n, _, null_n = loo_acc_null(H_all, y_noun, nperm, k=pcad)
    noun_ok = acc_n <= null_n['p95'] + 0.05
    # mid-layer profile probe (L20)
    if not smoke:
        acc_m, _, null_m = loo_acc_null(Hm_all, y_ta, N_PERM_MID)
        probes['mid_L20'] = dict(acc=round(acc_m, 4), null=null_m)
    # core ok count: main + 2 per-arm + 2 transfers
    core = [('main_pooled', acc_p > null_p['p95']),
            (f'arm_{ARMS[0]}', accs_arm[0] > nulls_arm[0]['p95']),
            (f'arm_{ARMS[1]}', accs_arm[1] > nulls_arm[1]['p95'])] + \
           [(k, v['beats']) for k, v in tr_res.items()]
    core_ok = sum(1 for _, b in core if b)
    decoupled = agr['obs'] <= agr['p95']
    vname = verdict_from(core_ok, acc_p, decoupled, noun_ok,
                         acc_p > null_p['p95'], tuple(a > n['p95'] for a, n in zip(accs_arm, nulls_arm)))
    det = dict(probes=probes, transfers=tr_res, agreement=agr,
               noun=dict(acc=round(acc_n, 4), null=null_n, gate_ok=noun_ok),
               behavior=dict(base=float(bc_by_arm['base'].mean()),
                             conflict_ask_en=float(bc_by_arm['conflict-ask-en'].mean())),
               group_profile=dict(groups=groups, probe_correct=g_probe, behavior_correct=g_beh,
                                  spearman=rho_group),
               core=core, core_ok=core_ok, decoupled=decoupled, n_rows=len(H_all))
    return vname, det, tech, smoke


def main(smoke=False):
    import torch as t
    rows, choices = load_material()
    assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    with GpuLease(), t.inference_mode():
        model = bounded_engine(Engine)()
        try:
            vname, det, tech, smoke = run(model, rows, choices, smoke=smoke)
        finally:
            model.close()
    vmsg = report(vname, det)
    eclass = {'NULL-GEOMETRY-XARCH': 'NULL', 'GEOMETRY-STRONG-LOCKED': 'E1',
              'GEOMETRY-WEAK-STATIC-XARCH': 'E1', 'MIXED': 'D16'}[vname]
    ver = dict(verdict=vname, e_class=eclass, msg=vmsg, smoke=smoke, n_rows=det['n_rows'],
               tech=tech, detail=det,
               prereg='COLOUR_P3B_GLM9_GEOPROBE_PREREG_v1.md',
               cross_model=dict(p2h='pythia-160m GEOMETRY-WEAK-STATIC (E1, 3827): weak static geometry, decoupled',
                                p3a='GLM-9B GAIN-CARRIES-UNCONTROLLED (E3, 3837): ln-gain carrier cross-architecture'),
               next_step='E 记账 +1；跨模型复验家族 2/3；第 3 轮候选=Qwen3-14B 三角')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'report.json').write_text(json.dumps(ver, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    print('P3B-VERDICT:', vname, flush=True)
    print(vmsg, flush=True)
    print('p3b done ->', OUT / 'report.json', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'main'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    else:
        main()
