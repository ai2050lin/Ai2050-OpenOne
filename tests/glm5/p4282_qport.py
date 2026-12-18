# -*- coding: utf-8 -*-
"""P4282 跨模型方向签名移植 Stage A (qwen3-14B).

库提取(零 GPU, states_qwen14 P4023 冻结) + 离线读出机器(qwen
RMSNorm x/rms*w, untied lm_head 候选行) + GPU cloze 采集(h36e+hf) +
census + 盲预测冻结. PREREG sha 0a3bc996.
"""
import os, sys, json, time, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]
RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4282_qport')
ST_QWEN = os.path.join(ROOT, 'tests', 'glm5', 'result',
                       'p4023_xmodel_frame', 'states_qwen14.npy')
HF = os.path.join(ROOT, 'models', 'hf', 'Qwen3-14B')

FAMS = ['家电', '乐器', '服装']
LQ = 36                 # bank layer (post-block states, gemma L31 analog)
N_LAYERS = 40
SEED = 4282
BATCH = 48
LOGF = os.path.join(RES, 'run_log.txt')

def log(msg):
    line = '[%s] %s' % (time.strftime('%H:%M:%S'), msg)
    print(line, flush=True)
    with open(LOGF, 'a', encoding='utf-8') as f:
        f.write(line + '\n')

# ---------------- offline machine ----------------

def rms_norm_qwen(X, w, eps):
    """Qwen3RMSNorm exact: x/rms(x) * w (NO +1; contrast gemma)."""
    ms = (X * X).mean(axis=-1, keepdims=True)
    return X / np.sqrt(ms + eps) * w[None, :]

def margins_from_h(h, cand_rows, norm_w, eps, gold_idx):
    H = rms_norm_qwen(h, norm_w, eps)
    lg = H @ cand_rows.T                       # (n,7)
    return margins_from_logits7(lg, gold_idx)

def margins_from_logits7(lg7, gold_idx):
    gold = lg7[np.arange(len(lg7)), gold_idx]
    lgm = lg7.copy()
    lgm[np.arange(len(lg7)), gold_idx] = -np.inf
    mx = lgm.max(axis=1)
    lse = mx + np.log(np.exp(lgm - mx[:, None]).sum(axis=1))
    return gold - lse

def load_cand_rows_and_norm(cids):
    """Untied lm_head candidate rows + final norm weight (bf16 shards)."""
    import torch
    from safetensors import safe_open
    index = json.loads(open(
        os.path.join(HF, 'model.safetensors.index.json'),
        encoding='utf-8').read())['weight_map']
    cand = np.zeros((7, 5120))
    norm_w = None
    for f in sorted(set(index[k] for k in
                        ('lm_head.weight', 'model.norm.weight'))):
        with safe_open(os.path.join(HF, f), framework='pt') as sf:
            if 'lm_head.weight' in sf.keys():
                sl = sf.get_slice('lm_head.weight')
                for j, c in enumerate(cids):
                    cand[j] = sl[c, :].float().numpy()
            if 'model.norm.weight' in sf.keys():
                norm_w = sf.get_tensor('model.norm.weight').float().numpy()
    assert norm_w is not None
    return cand, norm_w

def load_everything_offline():
    import p4077_gemmascale as P77
    from transformers import AutoTokenizer
    _, e2g, es = P77.cloze_rows()
    tok = AutoTokenizer.from_pretrained(HF, local_files_only=True)
    cids = [tok.encode(g, add_special_tokens=False)[0]
            for g in P77.PARENTS]
    assert len(set(cids)) == 7
    cand, norm_w = load_cand_rows_and_norm(cids)
    cfg = json.load(open(os.path.join(HF, 'config.json'),
                         encoding='utf-8'))
    eps = cfg.get('rms_norm_eps', 1e-6)
    rows, gcol = gold_index_vector(es, e2g)
    return e2g, es, cids, cand, norm_w, eps, rows, gcol

def gold_index_vector(es, e2g):
    rows, gcol = [], []
    import p4077_gemmascale as P77
    for i, e in enumerate(es):
        gi = P77.PARENTS.index(e2g[e])
        rows.append(i * len(P77.PARENTS) + gi)
        gcol.append(gi)
    return np.array(rows), np.array(gcol)

def build_bases_qwen(L, keys_data):
    """P4266.build_bases verbatim on qwen states."""
    keys, cond, tpl, cls, isa, classes, n = keys_data
    st = np.load(ST_QWEN, mmap_mode='r')
    X = np.asarray(st[L], dtype=np.float64)
    D = []
    for t in (1, 2, 3):
        Dt = np.zeros((len(classes), X.shape[1]))
        for ci, c in enumerate(classes):
            ri = np.where((tpl == t) & (cls == c) & isa)[0]
            rb = np.where((tpl == t) & (cls == c) & ~isa)[0]
            Dt[ci] = X[ri].mean(axis=0) - X[rb].mean(axis=0)
        D.append(Dt)
    C = np.mean(D, axis=0)
    Rst = np.vstack([D[t] - C for t in range(3)])
    assert np.abs(Rst.reshape(3, len(classes), -1).mean(axis=0)
                  ).max() < 1e-8, 'template centering'
    _, _, Vsh = np.linalg.svd(C, full_matrices=False)
    _, _, Vpr = np.linalg.svd(Rst, full_matrices=False)
    return Vsh, Vpr

def load_rows_qwen():
    import p4266_reset as P66
    return P66.load_rows()

# ---------------- selftest ----------------

def run_selftest():
    log('selftest start')
    rng = np.random.default_rng(SEED)
    # trap-A: qwen rmsnorm form — NO (1+w); gemma form must FAIL here
    w = rng.standard_normal(64) + 2.0
    h = rng.standard_normal((5, 64))
    nq = rms_norm_qwen(h, w, 1e-6)
    ms = (h * h).mean(-1, keepdims=True)
    ng = h / np.sqrt(ms + 1e-6) * (1.0 + w)[None, :]
    assert np.abs(nq - ng).max() > 1e-3, 'trap-A gemma form leaked'
    h2a = rms_norm_qwen(h, w, 0.0)
    h2b = rms_norm_qwen(2.0 * h, w, 0.0)
    # RMSNorm is scale-INVARIANT (not homogeneous) at eps=0
    assert np.abs(h2b - h2a).max() < 1e-12 and \
        np.abs(h2a - h / np.sqrt(ms) * w[None, :]).max() < 1e-12, \
        'trap-A scale invariance'
    # trap-B: margins_from_logits7 identity on synthetic
    lg7 = rng.standard_normal((9, 7)) * 3
    gi = rng.integers(0, 7, 9)
    m1 = margins_from_logits7(lg7, gi)
    m2 = []
    for i in range(9):
        others = np.delete(lg7[i], gi[i])
        m2.append(lg7[i, gi[i]] - (np.log(np.exp(others -
                    others.max()).sum()) + others.max()))
    assert np.abs(m1 - np.array(m2)).max() < 1e-10, 'trap-B margins'

    # trap-C: census determinism — same inputs twice identical
    Z = np.random.default_rng(7).standard_normal((12, 8))
    c1 = np.linalg.svd(Z, compute_uv=True)[2][0]
    c2 = np.linalg.svd(Z, compute_uv=True)[2][0]
    assert (c1 == c2).all(), 'trap-C svd determinism'

    # trap-D: bank construction on synthetic mini P84 layout
    d, ncls = 6, 2
    X = np.random.default_rng(8).standard_normal((24, d))
    tpl = np.repeat([1, 2, 3], 8)
    cls = np.tile(np.repeat(np.arange(ncls), 4), 3)
    isa = np.tile([True, True, False, False] * ncls, 3) \
        if False else np.tile([True, False] * (4 * ncls // 2), 3)
    isa = np.tile(np.array([True, True, False, False] * ncls), 3)
    D = []
    for t in (1, 2, 3):
        Dt = np.zeros((ncls, d))
        for ci in range(ncls):
            ri = np.where((tpl == t) & (cls == ci) & isa)[0]
            rb = np.where((tpl == t) & (cls == ci) & ~isa)[0]
            Dt[ci] = X[ri].mean(0) - X[rb].mean(0)
        D.append(Dt)
    C = np.mean(D, axis=0)
    Rst = np.vstack([D[t] - C for t in range(3)])
    assert np.abs(Rst.reshape(3, ncls, -1).mean(axis=0)).max() < 1e-8, \
        'trap-D centering'
    # trap-E: real bank orthogonality
    kd = load_rows_qwen()
    Vsh, Vpr = build_bases_qwen(LQ, kd)
    for nm, V in (('Vsh', Vsh), ('Vpr', Vpr)):
        err = np.abs(V @ V.T - np.eye(V.shape[0])).max()
        assert err < 1e-8, f'trap-E {nm} ortho {err}'
    log(f'trap-E real bank: Vsh{Vsh.shape} Vpr{Vpr.shape} ortho PASS')
    np.save(os.path.join(RES, 'bank_Vsh.npy'), Vsh)
    np.save(os.path.join(RES, 'bank_Vpr.npy'), Vpr)
    log('selftest ALL PASS')

# ---------------- GPU forward ----------------

def forward_qwen_capture(model, prompts_meta, inter_list=None,
                         cap_layer=LQ):
    """Qwen analog of P4278.forward_dual: intervention at layer ENTRY of
    the readout column (h -= dose*(h@v)v); capture entry state at
    cap_layer + final state + logits. Returns (lg, hf, hcap)."""
    import torch
    from p3962_d2_qwen14_cross import build_batch
    t = model.t
    out_lg, out_hf, out_hc = [], [], []
    n = len(prompts_meta)
    il = inter_list or []
    with t.no_grad():
        for st_ in range(0, n, BATCH):
            chunk = prompts_meta[st_:st_ + BATCH]
            ids, vb, pos, mask, width = build_batch(
                [pm['ids'] for pm in chunk], model.tok.pad_token_id,
                'cuda')
            cols = np.array([width - len(pm['ids']) + pm['ro']
                             for pm in chunk])
            nn = ids.shape[0]
            idx_t = torch.arange(nn, device=ids.device)
            ro_t = torch.from_numpy(cols).to(ids.device)
            first_l = min((l for l, _, _ in il), default=N_LAYERS)
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            hcap = None
            for b in range(N_LAYERS):
                if b == cap_layer and hcap is None:
                    h = xb[idx_t, ro_t].float()
                    hcap = h.detach().cpu().numpy().astype(np.float32)
                if b == first_l:
                    h = xb[idx_t, ro_t].float()
                    for l, v, dose in il:
                        if l == first_l and dose != 0.0:
                            vt = t.from_numpy(np.ascontiguousarray(
                                v.astype(np.float32))).cuda()
                            h = h - dose * ((h @ vt)[:, None] *
                                            vt[None, :])
                            assert bool(t.isfinite(h).all())
                            xb = xb.clone()
                            xb[idx_t, ro_t] = h.to(xb.dtype)
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    hh = model.mlp_hidden(
                        layer, layer.post_attention_layernorm(pp))
                    xb = pp + layer.mlp.down_proj(hh)
            hf = xb[idx_t, ro_t].float()
            lg = model.logits(
                hf.to(model.model.lm_head.weight.dtype)).float()
            assert np.isfinite(lg.cpu().numpy()).all()
            out_lg.append(lg.cpu().numpy())
            out_hf.append(hf.detach().cpu().numpy().astype(np.float32))
            out_hc.append(hcap)
            log(f'packet rows={st_ + nn}/{n} inter={il}')
    return (np.concatenate(out_lg), np.concatenate(out_hf),
            np.concatenate(out_hc))

# ---------------- smoke ----------------

def run_smoke():
    import torch
    from kv_bf_qwen14 import Engine
    import p4266_reset as P66
    import p4269_gainscan as P69
    model = Engine()
    pm, ent_seq, e2g, cids = P66.build_cloze(model)
    sub = [p for p in pm if p['e'] == pm[0]['e']]
    lg, hf, hcap = forward_qwen_capture(model, sub)
    m_eng, ents = P69.margins_of(lg, sub, cids, e2g)
    # offline machine on same states; margins_of is entity-level —
    # compare against offline row margin at the TRUE-parent row
    _, es_, cids_off, cand, norm_w, eps, rows, gcol = \
        load_everything_offline()
    import p4077_gemmascale as P77
    gi0 = P77.PARENTS.index(e2g[sub[0]['e']])
    m_off = margins_from_h(hf[[gi0]].astype(np.float64), cand,
                           norm_w, eps, np.array([gi0]))[0]
    dev = abs(float(m_eng[0]) - float(m_off))
    a0 = float(np.mean(m_eng))
    log(f'smoke: engine_vs_offline |dev|={dev:.4f} a0={a0:.6f}')
    json.dump({'xcheck_max_dev': float(dev), 'a0_smoke': a0,
               'a0_qwen_cloze_A0': a0},
              open(os.path.join(RES, 'smoke_anchor.json'), 'w',
                   encoding='utf-8'), indent=1)
    model.close()
    assert dev < 0.15, f'G_XCHECK smoke dev {dev} >= 0.15'
    log('smoke PASS (a0 registered as P4282_QWEN_A0)')

# ---------------- main ----------------

def run_main():
    t0 = time.time()
    import torch
    from kv_bf_qwen14 import Engine
    import p4266_reset as P66
    import p4269_gainscan as P69
    model = Engine()
    pm, ent_seq, e2g, cids = P66.build_cloze(model)
    lg, hf, hcap = forward_qwen_capture(model, pm)
    m_eng, ents = P69.margins_of(lg, pm, cids, e2g)
    a0 = float(np.mean(m_eng))
    model.close()
    log(f'A0 qwen cloze: a0={a0:.10f} (first anchor; registered)')

    np.savez(os.path.join(RES, 'cloze_capture.npz'),
             hf=hf, h36e=hcap, m_engine=m_eng)
    json.dump({'a0_qwen_cloze_A0': a0, 'ents': ents},
              open(os.path.join(RES, 'anchor.json'), 'w',
                   encoding='utf-8'), indent=1)

    # offline machine cross-check (G_XCHECK) on full 252:
    # entity-level engine margin vs offline row margin at true-parent row
    _, es_, cids_off, cand, norm_w, eps, rows, gcol = \
        load_everything_offline()
    gold_all = np.tile(np.arange(7), len(hf) // 7)
    m_off = margins_from_h(hf.astype(np.float64), cand, norm_w, eps,
                           gold_all)
    m_off_ent = m_off[rows]
    assert len(m_off_ent) == len(m_eng)
    xdev = float(np.abs(m_eng - m_off_ent).max())
    log(f'G_XCHECK full-252 max dev={xdev:.4f}')
    # entity-level family index (m_eng/m_off_ent are per-entity, 36)
    fam_rows = {}
    for g in FAMS:
        fam_rows[g] = np.array([i for i, e in enumerate(es_)
                                if e2g[e] == g])
    xdev_fam = {g: float(np.abs(m_eng[fam_rows[g]] -
                                m_off_ent[fam_rows[g]]).max())
                for g in FAMS}
    g_xcheck = bool(xdev < 0.15)

    # census
    kd = load_rows_qwen()
    Vsh, Vpr = build_bases_qwen(LQ, kd)
    dirs = {}
    for i in range(6):
        dirs[f'Vsh{i}'] = Vsh[i]
        dirs[f'Vpr{i}'] = Vpr[i]
    rng = np.random.default_rng(SEED)
    for i in range(6):
        v = rng.standard_normal(hf.shape[1])
        dirs[f'rand{i}'] = v / np.linalg.norm(v)
    m0_row = m_off  # offline per-row margins (252,)
    census, det2 = {}, {}
    for name, u in dirs.items():
        c = hcap.astype(np.float64) @ u
        for sign, tag in ((+1.0, 'inj'), (-1.0, 'rem')):
            delta = sign * (c[:, None] * u[None, :])
            m1 = margins_from_h(hf.astype(np.float64) + delta, cand,
                                norm_w, eps, gold_all)
            dm = m1 - m0_row
            S = {g: float(dm[fam_rows[g]].mean()) for g in FAMS}
            census[f'{name}_{tag}'] = S
    for name in list(dirs)[:3]:          # determinism recompute subset
        u = dirs[name]
        c = hcap.astype(np.float64) @ u
        delta = c[:, None] * u[None, :]
        m1 = margins_from_h(hf.astype(np.float64) + delta, cand,
                            norm_w, eps, gold_all)
        dm = m1 - m0_row
        det2[name] = {g: float(dm[fam_rows[g]].mean()) for g in FAMS}
    g_det = bool(all(abs(census[f'{n}_inj'][g] - det2[n][g]) == 0.0
                     for n in det2 for g in FAMS))
    log(f'G_CENSUS_DET ok={g_det}')

    # blind predictions: extreme |S| inj direction
    inj_cells = {k: v for k, v in census.items() if k.endswith('_inj')}
    u_star = min(inj_cells, key=lambda k: min(inj_cells[k].values()))
    u_name = u_star[:-4]
    u = dirs[u_name]
    c = hcap.astype(np.float64) @ u
    pred_inj = census[u_star]
    delta_r = -(c[:, None] * u[None, :])
    m1r = margins_from_h(hf.astype(np.float64) + delta_r, cand,
                         norm_w, eps, gold_all)
    pred_rem = {g: float((m1r - m0_row)[fam_rows[g]].mean())
                for g in FAMS}
    blind = {'u_star': u_name, 'S_inj': pred_inj, 'pred_rem': pred_rem,
             'note': 'P4275 caliber: pred_rem = margin(hf - c*u) - margin(hf), NOT -S'}
    json.dump(blind, open(os.path.join(RES, 'blind_predictions.json'),
                          'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    log(f'u_star={u_name} S_inj={ {g: round(v, 3) for g, v in pred_inj.items()} } '
        f'pred_rem={ {g: round(v, 3) for g, v in pred_rem.items()} }')

    # gates
    g_center = True   # asserted inside build_bases_qwen
    g_bank = True     # asserted in selftest trap-E
    verdict = 'PORT_STAGEA_COMPLETE' if (g_xcheck and g_det) else \
        ('PORT_READOUT_MISMATCH' if not g_xcheck else
         'CENSUS_NONDET')
    log(f'verdict: {verdict} elapsed={time.time() - t0:.1f}s')
    json.dump({'meta': {'phase': 'p4282',
                        'prereg': 'PREREG_v1.md sha 0a3bc99629972097',
                        'layer': LQ, 'model': 'Qwen3-14B'},
               'gates': {'G_XCHECK': g_xcheck, 'G_CENTER': g_center,
                         'G_CENSUS_DET': g_det, 'G_BANK': g_bank},
               'xcheck_max_dev': xdev, 'xcheck_fam': xdev_fam,
               'a0_qwen_cloze_A0': a0, 'census': census,
               'blind': blind, 'verdict': verdict,
               'elapsed': time.time() - t0},
              open(os.path.join(RES, 'report_main.json'), 'w',
                   encoding='utf-8'), ensure_ascii=False, indent=1)
    log('report written')

if __name__ == '__main__':
    os.makedirs(RES, exist_ok=True)
    stage = sys.argv[sys.argv.index('--stage') + 1] \
        if '--stage' in sys.argv else 'selftest'
    if stage == 'selftest':
        run_selftest()
    elif stage == 'smoke':
        run_smoke()
    elif stage == 'main':
        run_main()
