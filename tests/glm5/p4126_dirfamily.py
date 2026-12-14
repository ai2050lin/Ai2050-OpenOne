# P4126 方向家族谱系: 语义极性 x 事件极性 x 实体类判别 x 输出词面 (qwen3-14b + glm4-9b)
# 动机: P4121 行为层结论与 T15/P4111 几何层结论一致但方向家族关系未测。
# 语义极性方向 (P4121 形容词对材料) 与极性 gap 方向 (P4115 ISA 材料) 是否
# 同族 (极性超材料轴)? 与实体类判别轴 (P4023/T15 材料) 是否近正交?
# 是否对齐输出词面 (norm-lens 极性词差)?
# 家族定义 (每层 L, 均为归一化 gap 方向):
#   F1 语义极性: P4121 states 行 L+1 (末位, 行0=emb), aff-neg 40/40
#   F2 事件极性: P4115 states 行 L+1, pos56-neg56
#   F3 类判别:  P4023 states 行 L (r1 位, T15 口径), 类均质心矩阵中心化
#               后 top SVD 轴 (符号不定, 一律取 |cos|)
#   F4 词面:    norm-lens 极性词 (P4122 词集) lm_head 行均差 (gamma 缩放)
# 口径差 (预注册限制): F1/F2 为末位读出, F3 为 r1 位读出 — 方向同为残差
# 流空间轴, 跨位对比成立但登记该差异。
# 门 (预注册):
#   G-A1 同族: 深带 L26-34 med cos(F1,F2) >= 0.5 且超双材料标签置换 null
#        (p<0.01, 200 perm)
#   G-A2 异族: 深带 med |cos(F1,F3)| 与 |cos(F2,F3)| < 0.3
#   G-A3 记录: cos(F1,F4)/cos(F2,F4) 谱 (无硬门)
# 判决: POLARITY_SUPER_FAMILY (A1&A2) / AXIS_SPLIT (A2 only) / MIXED
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4126_dirfamily')
SEED = 4126
N_PERM = 200
BAND = (26, 34)      # block 索引 (含端点)

import p4122_clozesteer as P122          # noqa: E402 (POS/NEG 词集)
import p4084_qwrite as P84               # noqa: E402 (P4020/P4023 类材料)

ST_POL = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4121_sempol',
                      'states_{m}.npy')
ST_EVT = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4115_d4_xlayer',
                      'states_{m}.npy')
ST_CLS = {'qwen3-14b': os.path.join(ROOT, 'tests', 'glm5', 'result',
                                    'p4023_xmodel_frame',
                                    'states_qwen14.npy'),
          'glm4-9b': os.path.join(ROOT, 'tests', 'glm5', 'result',
                                  'p4020_cone_src',
                                  'states_all_layers.npy')}
MODEL_DIRS = {'qwen3-14b': os.path.join(ROOT, 'models', 'hf', 'Qwen3-14B'),
              'glm4-9b': os.path.join(ROOT, 'models', 'hf',
                                      'glm4-9b-chat-hf')}


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def head_rows(model_dir, ids, single_file=None):
    """部分加载 lm_head 行 + model.norm.weight (norm-lens 口径)."""
    from safetensors import safe_open
    import glob
    files = ([os.path.join(model_dir, single_file)] if single_file else
             sorted(glob.glob(os.path.join(model_dir, '*.safetensors'))))
    rows = None
    nw = None
    for f in files:
        with safe_open(f, framework='pt') as sf:
            import torch
            for key in ('lm_head.weight', 'model.lm_head.weight'):
                if key in sf.keys():
                    sl = sf.get_slice(key)
                    rows = torch.stack(
                        [sl[i] for i in ids]).float().numpy()
                    break
            if 'model.norm.weight' in sf.keys():
                nw = sf.get_tensor('model.norm.weight').float().numpy()
        if rows is not None and nw is not None:
            break
    assert rows is not None and nw is not None, model_dir
    return rows, nw


def gap_dir(X, y):
    """归一化均值差方向. X (n,d) fp64, y ±1."""
    d = X[y == 1].mean(axis=0) - X[y == -1].mean(axis=0)
    nrm = np.linalg.norm(d)
    assert nrm > 1e-8
    return d / nrm


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def run_selftest():
    log('selftest begin')
    # trap-A: 缓存身份 (P4110 教训: 形状断言)
    for m, shp in (('qwen3-14b', (41, 80, 5120)),
                   ('glm4-9b', (41, 80, 4096))):
        a = np.load(ST_POL.format(m=m), mmap_mode='r')
        assert a.shape == shp, (m, a.shape)
    for m, shp in (('qwen3-14b', (41, 112, 5120)),
                   ('glm4-9b', (41, 112, 4096))):
        a = np.load(ST_EVT.format(m=m), mmap_mode='r')
        assert a.shape == shp, (m, a.shape)
    for m, shp in (('qwen3-14b', (40, 216, 5120)),
                   ('glm4-9b', (40, 216, 4096))):
        a = np.load(ST_CLS[m], mmap_mode='r')
        assert a.shape == shp, (m, a.shape)
    log('trap-A cache identity PASS')
    # trap-B: 类材料完整 (36 实体, >=2 类)
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()
    assert len(keys) == 216 and len(classes) >= 2
    # trap-C: gap_dir 手例
    X = np.array([[1., 0.], [1.1, 0.1], [-1., 0.], [-1.1, -0.1]])
    y = np.array([1, 1, -1, -1])
    d = gap_dir(X, y)
    assert d[0] > 0.99 and abs(d[1]) < 0.15
    log('trap-C gap_dir PASS')
    # trap-D: 词表 decode 回读 (双模型)
    from transformers import AutoTokenizer
    for mname, tdir in (('qwen3-14b', os.path.join(ROOT, 'models', 'hf',
                                                   'qwen3-14b')),
                        ('glm4-9b', MODEL_DIRS['glm4-9b'])):
        tok = AutoTokenizer.from_pretrained(tdir, trust_remote_code=True)
        for w in P122.POS_WORDS + P122.NEG_WORDS:
            i = tok.encode(w, add_special_tokens=False)
            assert len(i) == 1 and tok.decode(i) == w, (mname, w)
    log('trap-D vocab roundtrip x2 PASS')
    log('selftest ALL PASS')


def analyze_model(mname):
    """返回逐层谱系结果 dict."""
    pol = np.load(ST_POL.format(m=mname)).astype(np.float64)   # (41,80,d)
    evt = np.load(ST_EVT.format(m=mname)).astype(np.float64)   # (41,112,d)
    cls = np.load(ST_CLS[mname]).astype(np.float64)            # (40,216,d)
    nl = pol.shape[0] - 1                                      # 40 blocks
    y_pol = np.array([1] * 40 + [-1] * 40)
    y_evt = np.array([1] * 56 + [-1] * 56)
    m84, keys, idx, e2c, c2g, classes, ce, st84 = P84.load_material()
    cls_rows = {}
    for c in classes:
        rr = []
        for e in ce[c]:
            rr += [i for k, i in idx.items() if k.split('|')[1] == e]
        cls_rows[c] = np.array(sorted(rr))
    assert sum(len(v) for v in cls_rows.values()) == 216

    d1 = [gap_dir(pol[L + 1], y_pol) for L in range(nl)]
    d2 = [gap_dir(evt[L + 1], y_evt) for L in range(nl)]
    d3 = []
    for L in range(nl):
        X = cls[L]
        gmean = X.mean(axis=0)
        Cm = np.stack([X[cls_rows[c]].mean(axis=0) - gmean
                       for c in classes])
        u, s, vt = np.linalg.svd(Cm, full_matrices=False)
        d3.append(vt[0])
    # F4 词面 (norm-lens)
    from transformers import AutoTokenizer
    tdir = (os.path.join(ROOT, 'models', 'hf', 'qwen3-14b')
            if mname == 'qwen3-14b' else MODEL_DIRS[mname])
    tok = AutoTokenizer.from_pretrained(tdir, trust_remote_code=True)
    pids = [tok.encode(w, add_special_tokens=False)[0]
            for w in P122.POS_WORDS]
    nids = [tok.encode(w, add_special_tokens=False)[0]
            for w in P122.NEG_WORDS]
    sf = ('model-00004-of-00004.safetensors' if mname == 'glm4-9b'
          else None)
    rp, nw = head_rows(MODEL_DIRS[mname], pids + nids, single_file=sf)
    k = len(pids)
    w_pol = (rp[:k] * nw).mean(axis=0) - (rp[k:] * nw).mean(axis=0)
    w_pol /= np.linalg.norm(w_pol)

    res = {'layers': nl,
           'cos_F1F2': [cos(d1[L], d2[L]) for L in range(nl)],
           'abs_cos_F1F3': [abs(cos(d1[L], d3[L])) for L in range(nl)],
           'abs_cos_F2F3': [abs(cos(d2[L], d3[L])) for L in range(nl)],
           'cos_F1F4': [cos(d1[L], w_pol) for L in range(nl)],
           'cos_F2F4': [cos(d2[L], w_pol) for L in range(nl)]}
    band = range(BAND[0], BAND[1] + 1)

    # ---- null: 双材料标签置换 (F1F2) ----
    rng = np.random.default_rng(SEED)
    null12 = np.zeros((N_PERM, len(list(band))))
    for it in range(N_PERM):
        yp = rng.permutation(y_pol)
        ye = rng.permutation(y_evt)
        for k2, L in enumerate(band):
            null12[it, k2] = cos(gap_dir(pol[L + 1], yp),
                                 gap_dir(evt[L + 1], ye))
    b12 = np.array([res['cos_F1F2'][L] for L in band])
    q95 = np.quantile(null12, 0.95, axis=0)
    n_hi = int((b12 > q95).sum())
    p12 = float((null12.mean(axis=1) >= b12.mean()).mean())
    res['null_F1F2'] = {'band_cos': b12.tolist(), 'q95': q95.tolist(),
                        'layers_above_q95': n_hi, 'p_mean': p12}

    # ---- null: 类标签置换 (F3, 锚层 L=30 谱带逐层) ----
    class_sizes = {c: len(cls_rows[c]) for c in classes}
    null3 = np.zeros((N_PERM, len(list(band))))
    lab = np.array([c for c in classes for _ in range(class_sizes[c])])
    for it in range(N_PERM):
        lp = rng.permutation(lab)
        for k2, L in enumerate(band):
            X = cls[L]
            gmean = X.mean(axis=0)
            Cm = np.stack([X[lp == c].mean(axis=0) - gmean
                           for c in classes])
            u, s, vt = np.linalg.svd(Cm, full_matrices=False)
            null3[it, k2] = abs(cos(d1[L], vt[0]))
    b13 = np.array([res['abs_cos_F1F3'][L] for L in band])
    q95_3 = np.quantile(null3, 0.95, axis=0)
    res['null_F1F3'] = {'band_obs': b13.tolist(), 'q95': q95_3.tolist(),
                        'layers_above_q95': int((b13 > q95_3).sum())}

    med = lambda arr, band=band: float(np.median([arr[L] for L in band]))
    res['med_band'] = {'cos_F1F2': med(res['cos_F1F2']),
                       'abs_cos_F1F3': med(res['abs_cos_F1F3']),
                       'abs_cos_F2F3': med(res['abs_cos_F2F3']),
                       'cos_F1F4': med(res['cos_F1F4']),
                       'cos_F2F4': med(res['cos_F2F4'])}
    res['gates'] = {'G_A1_same_family': bool(
        res['med_band']['cos_F1F2'] >= 0.5 and p12 < 0.01),
        'G_A2_class_orthogonal': bool(
        res['med_band']['abs_cos_F1F3'] < 0.3 and
        res['med_band']['abs_cos_F2F3'] < 0.3)}
    return res


def run_main():
    out = {}
    for mname in ('qwen3-14b', 'glm4-9b'):
        log(f'== {mname} ==')
        t0 = time.time()
        out[mname] = analyze_model(mname)
        mb = out[mname]['med_band']
        log(f'{mname}: F1F2 med={mb["cos_F1F2"]:+.4f} '
            f'|F1F3| med={mb["abs_cos_F1F3"]:.4f} '
            f'|F2F3| med={mb["abs_cos_F2F3"]:.4f} '
            f'F1F4 med={mb["cos_F1F4"]:+.4f} '
            f'F2F4 med={mb["cos_F2F4"]:+.4f} '
            f'({time.time() - t0:.0f}s)')
        log(f'{mname} gates: {out[mname]["gates"]}')
    g1 = all(out[m]['gates']['G_A1_same_family']
             for m in ('qwen3-14b', 'glm4-9b'))
    g2 = all(out[m]['gates']['G_A2_class_orthogonal']
             for m in ('qwen3-14b', 'glm4-9b'))
    verdict = ('POLARITY_SUPER_FAMILY' if g1 and g2 else
               'AXIS_SPLIT' if g2 else 'MIXED')
    log(f'VERDICT: {verdict}')
    json.dump({'meta': {'phase': 4126, 'models': ['qwen3-14b', 'glm4-9b'],
                        'band': BAND, 'n_perm': N_PERM},
               'per_model': {m: {k: v for k, v in r.items()}
                             for m, r in out.items()},
               'gates': {'G_A1': g1, 'G_A2': g2},
               'verdict': verdict},
              open(os.path.join(RES, 'report_main.json'), 'w',
                   encoding='utf-8'), ensure_ascii=False, indent=1)
    log('report saved')


if __name__ == '__main__':
    os.makedirs(RES, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        run_selftest()
    elif a.stage == 'smoke':
        log('smoke: qwen 单模型全管线 (家族谱系为纯 CPU 分析, smoke=子集管线)')
        r = analyze_model('qwen3-14b')
        assert np.isfinite(r['cos_F1F2']).all()
        assert abs(r['cos_F1F2'][0]) <= 1.0 + 1e-9
        log(f'smoke: F1F2 L0={r["cos_F1F2"][0]:+.4f} '
            f'L30={r["cos_F1F2"][30]:+.4f} PASS')
    else:
        run_main()
