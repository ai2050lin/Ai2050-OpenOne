# -*- coding: utf-8 -*-
"""P4129 方向家族谱系扩族: 语法轴(时态/单复数)加入 P4126 框架.

新增轴:
  F5 时态: 40 对 (past_ctx, fut_ctx) cloze, gap=ΣP(过去式)−ΣP(情态/将来)
  F6  数:  40 对 (sg_ctx, pl_ctx) cloze, gap=ΣP(单数动物)−ΣP(复数动物)
谱系: cos(F5,·) cos(F6,·) × {F1 语义极性, F2 事件极性, F3 类判别, F4 词面, F5×F6}
门: G-B1/F2 异族正交 (深带 |cos|<0.3); G-B3 记录语法族内部 F5×F6.
stage: selftest(CPU) / collect(GPU) / main(CPU, 依赖 collect 产物)
"""
import json
import glob
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.dirname(__file__), ROOT + '/tests/gpt5']

import p4122_clozesteer as P122
import p4128_classladder as M128       # _fwd_capture/_fwd_swap 固定宽度管线
import perm_utils as PU

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'result',
                   'p4129_dirfamily2')
os.makedirs(RES, exist_ok=True)

SUF_T = ', and everyone knew that she'
SUF_N = ', and everyone could see that the'
PAST_W = [' was', ' had', ' did', ' went', ' saw', ' came', ' got',
          ' made', ' took', ' knew']
FUT_W = [' will', ' would', ' can', ' may', ' must', ' could',
         ' should', ' might', ' shall', ' ought']
SG_W = [' dog', ' cat', ' horse', ' lion', ' rabbit', ' wolf', ' bear',
        ' pig', ' goat', ' cow', ' duck', ' mouse', ' rat', ' frog']
PL_W = [' dogs', ' cats', ' horses', ' lions', ' rabbits', ' wolves',
        ' bears', ' pigs', ' goats', ' cows', ' ducks', ' mice',
        ' rats', ' frogs']
SUF_LEN_T = 6
SUF_LEN_N = 7
N_PERM = 200
BAND = (26, 34)
LAYERS = 40
SEED = 4129

PLACES = [
    'on the morning train', 'at the weekend market', 'in the old library',
    'by the quiet harbor', 'in the mountain cabin', 'at the city park',
    'in the university hall', 'by the country road', 'in the small cafe',
    'at the bus station', 'in the medieval town', 'by the forest lake',
    'in the art museum', 'at the coastal trail', 'in the winter resort',
    'by the river bank', 'in the summer camp', 'at the trade fair',
    'in the night market', 'by the stone tower', 'in the green valley',
    'at the royal palace', 'in the desert oasis', 'by the sandy beach',
    'in the northern woods', 'at the south pier', 'in the eastern hills',
    'by the west gate', 'in the central plaza', 'at the north shore',
    'in the upper village', 'by the lower farm', 'in the inner garden',
    'at the outer dock', 'in the main street', 'by the side alley',
    'in the back yard', 'at the front gate', 'in the near field',
    'by the far woods',
]

TENSE_PLACES = PLACES[:20] + [p + ' in autumn' for p in PLACES[:10]] + \
    [p + ' in spring' for p in PLACES[:10]]
NUM_PLACES = [p + ' near dawn' for p in PLACES[:15]] + \
    [p + ' at dusk' for p in PLACES[:15]] + \
    [p + ' by noon' for p in PLACES[:10]]


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def build_tense():
    """40 对: fam 0=past_ctx(供体方向=正gap), 1=fut_ctx."""
    texts, fam = [], []
    for p in TENSE_PLACES:
        texts.append(f'{p}, she visited the old bridge' + SUF_T)
        fam.append(0)
        texts.append(f'{p}, she will visit the old bridge' + SUF_T)
        fam.append(1)
    return texts, np.array(fam)


def build_number():
    """40 对: fam 0=sg_ctx, 1=pl_ctx."""
    texts, fam = [], []
    for p in NUM_PLACES:
        texts.append(f'{p}, the child saw a small animal' + SUF_N)
        fam.append(0)
        texts.append(f'{p}, the child saw several animals' + SUF_N)
        fam.append(1)
    return texts, np.array(fam)


def gap_dir(X, y):
    """X (n, W) 行样本, y (n,) ±1 -> 方向 (W,) 单位化 (类均值差)."""
    Xc = np.asarray(X, dtype=np.float64)
    m = y == 1
    if m.sum() == 0 or (~m).sum() == 0:
        raise ValueError('empty class')
    d = Xc[m].mean(0) - Xc[~m].mean(0)
    nrm = np.linalg.norm(d)
    if nrm < 1e-12:
        raise ValueError('zero dir')
    return d / nrm


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def run_selftest():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        os.path.join(ROOT, 'models', 'hf', 'qwen3-14b'),
        trust_remote_code=True)
    for w in PAST_W + FUT_W + SG_W + PL_W:
        ids = tok.encode(w, add_special_tokens=False)
        assert len(ids) == 1 and tok.decode(ids) == w, f'word {w!r} broken'
    st = set(SG_W) & set(PL_W)
    assert not st, f'sg/pl overlap {st}'
    ft = set(PAST_W) & set(FUT_W)
    assert not ft, f'past/fut overlap {ft}'
    for texts, fam, slen in ((build_tense()[0], None, SUF_LEN_T),
                             (build_number()[0], None, SUF_LEN_N)):
        suf = tok.encode(texts[0][-20:], add_special_tokens=False)
        for t in texts:
            ids = tok.encode(t, add_special_tokens=False)
            assert len(ids) <= M128.FIX_W - slen, f'too long: {len(ids)}'
    t1, f1 = build_tense()
    t2, f2 = build_number()
    assert len(t1) == 80 and len(t2) == 80
    assert set(f1.tolist()) == {0, 1} and set(f2.tolist()) == {0, 1}
    # gap_dir 合成断言
    X = np.random.RandomState(0).randn(20, 8)
    y = np.array([1] * 10 + [0] * 10)
    d = gap_dir(X, y)
    assert abs(np.linalg.norm(d) - 1) < 1e-9
    log('selftest PASS (vocab decode, sg/pl & past/fut disjoint, '
        'materials 40x2, gap_dir norm)')
    return True


def run_collect():
    """GPU: 采集两组材料全层末位 states (TASER 末位=后缀末列)."""
    from kv_bf_qwen14 import Engine
    model = Engine()
    out = {}
    for name, build in (('tense', build_tense), ('number', build_number)):
        texts, fam = build()
        n = len(texts)
        # states (n, 40, SUF_LEN, W) -> 只存末位 (n,40,W) fp16
        allst = np.zeros((n, LAYERS, 5120), dtype=np.float16)
        t0 = time.time()
        for s in range(0, n, 16):
            _, st = M128._fwd_capture(model, texts[s:s + 16])
            allst[s:s + 16] = st[:, :, -1, :]        # 末位列
            log(f'{name} capture {s // 16 + 1}/{(n + 15) // 16} '
                f'elapsed={time.time() - t0:.0f}s')
        np.save(os.path.join(RES, f'states_{name}.npy'), allst)
        np.save(os.path.join(RES, f'fam_{name}.npy'), fam)
        out[name] = n
    log(f'collect done: {out}')


def build_anchors():
    """复刻 P4126 analyze_model 锚构建 (qwen3-14b): d1/d2/d3/F4. 返回
    anchors dict axis -> list[nl] of (W,) dirs, 与 P4126 同层口径."""
    import p4084_qwrite as P84
    pol = np.load(ROOT + '/tests/glm5/result/p4121_sempol/'
                  'states_qwen3-14b.npy').astype(np.float64)   # (41,80,d)
    evt = np.load(ROOT + '/tests/glm5/result/p4115_d4_xlayer/'
                  'states_qwen3-14b.npy').astype(np.float64)   # (41,112,d)
    cls = np.load(ROOT + '/tests/glm5/result/p4023_xmodel_frame/'
                  'states_qwen14.npy').astype(np.float64)      # (40,216,d)
    nl = pol.shape[0] - 1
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
    # F4 词面 (norm-lens, 复刻 P4126)
    from transformers import AutoTokenizer
    tdir = os.path.join(ROOT, 'models', 'hf', 'qwen3-14b')
    tok = AutoTokenizer.from_pretrained(tdir, trust_remote_code=True)
    pids = [tok.encode(w, add_special_tokens=False)[0]
            for w in P122.POS_WORDS]
    nids = [tok.encode(w, add_special_tokens=False)[0]
            for w in P122.NEG_WORDS]
    rp, nw = head_rows_qwen(tdir, pids + nids)
    k = len(pids)
    w_pol = (rp[:k] * nw).mean(axis=0) - (rp[k:] * nw).mean(axis=0)
    w_pol /= np.linalg.norm(w_pol)
    return {'F1_sem': d1, 'F2_evt': d2, 'F3_cls': d3, 'F4_lex': [w_pol]
            * nl}, nl


def head_rows_qwen(model_dir, ids):
    """qwen3-14b lm_head 行 + final norm 权重 (P4126 head_rows 简版)."""
    from safetensors import safe_open
    files = sorted(glob.glob(os.path.join(model_dir, '*.safetensors')))
    rows, nw = None, None
    for f in files:
        with safe_open(f, framework='pt') as sf:
            key = ('lm_head.weight' if 'lm_head.weight' in sf.keys()
                   else 'model.lm_head.weight')
            if key in sf.keys():
                sl = sf.get_slice(key)
                rows = np.stack([np.asarray(sl[i].float())
                                 for i in ids]).astype(np.float64)
            if 'model.norm.weight' in sf.keys():
                nw = sf.get_tensor('model.norm.weight').float().numpy()
        if rows is not None and nw is not None:
            break
    assert rows is not None and nw is not None
    return rows, nw


def analyze(name, states, fam, anchors):
    """states (n, nl, W) 末位态; anchors: axis -> list[nl] (W,)."""
    nl = states.shape[1]
    y = np.where(fam == 0, 1, -1)          # fam0 = 正类
    dirs = [gap_dir(np.asarray(states[:, L]), y) for L in range(nl)]
    band = list(range(BAND[0], BAND[1] + 1))
    res = {'cos_' + a: [cos(dirs[L], anchors[a][L]) for L in range(nl)]
           for a in anchors}
    res['band_mean'] = {a: float(np.mean([res['cos_' + a][L]
                                          for L in band]))
                        for a in anchors}
    # 标签置换 null (深带; 置换 y 重算 F 轴, 锚方向固定)
    rng = np.random.RandomState(SEED)
    null = {a: np.zeros((N_PERM, len(band))) for a in anchors}
    for it in range(N_PERM):
        yp = rng.permutation(y)
        for k2, L in enumerate(band):
            d = gap_dir(np.asarray(states[:, L]), yp)
            for a in anchors:
                null[a][it, k2] = cos(d, anchors[a][L])
    res['null'] = {}
    for a in anchors:
        obs = np.array([res['cos_' + a][L] for L in band])
        q95 = np.quantile(np.abs(null[a]), 0.95, axis=0)
        pvals = [(np.abs(null[a])[:, k2] >= abs(obs[k2])).mean()
                 for k2 in range(len(band))]
        res['null'][a] = {
            'band_obs': obs.tolist(),
            'q95': q95.tolist(),
            'p_mean': float(np.mean(pvals)),
            'layers_below_q95': int(sum(1 for k2 in range(len(band))
                                        if abs(obs[k2]) < q95[k2])),
        }
    return res


def run_main():
    st_t = np.load(os.path.join(RES, 'states_tense.npy'),
                   mmap_mode='r')        # (n,40,W) fp16
    st_n = np.load(os.path.join(RES, 'states_number.npy'), mmap_mode='r')
    fam_t = np.load(os.path.join(RES, 'fam_tense.npy'))
    fam_n = np.load(os.path.join(RES, 'fam_number.npy'))
    log('recompute anchors (P4126 复刻) ')
    anchors, nl = build_anchors()
    assert nl == LAYERS
    log('anchors ready; analyze tense/number')
    res = {'tense': analyze('tense', st_t, fam_t, anchors),
           'number': analyze('number', st_n, fam_n, anchors)}
    # F5×F6 (语法族内部)
    yt = np.where(fam_t == 0, 1, -1)
    yn = np.where(fam_n == 0, 1, -1)
    band = list(range(BAND[0], BAND[1] + 1))
    f5 = [gap_dir(np.asarray(st_t[:, L]), yt) for L in range(nl)]
    f6 = [gap_dir(np.asarray(st_n[:, L]), yn) for L in range(nl)]
    res['cos_F5F6'] = [cos(f5[L], f6[L]) for L in range(nl)]
    res['band_F5F6'] = float(np.mean([res['cos_F5F6'][L] for L in band]))
    # null: F5F6 标签联合置换
    rng = np.random.RandomState(SEED + 1)
    n56 = np.zeros((N_PERM, len(band)))
    for it in range(N_PERM):
        yp_t = rng.permutation(yt)
        yp_n = rng.permutation(yn)
        for k2, L in enumerate(band):
            n56[it, k2] = cos(gap_dir(np.asarray(st_t[:, L]), yp_t),
                              gap_dir(np.asarray(st_n[:, L]), yp_n))
    res['null_F5F6'] = {'q95': np.quantile(np.abs(n56), 0.95,
                                           axis=0).tolist(),
                        'p_mean': float(np.mean([
                            (np.abs(n56)[:, k2] >=
                             abs(res['cos_F5F6'][BAND[0] + k2])).mean()
                            for k2 in range(len(band))]))}
    gates = {}
    for key, tag in (('tense', 'F5'), ('number', 'F6')):
        for a in ('F1_sem', 'F2_evt', 'F3_cls'):
            nd = res[key]['null'][a]
            gates[f'{tag}x{a}_orth'] = bool(
                np.abs(np.array(nd['band_obs'])).mean() < 0.3 and
                (nd['p_mean'] > 0.05 or nd['layers_below_q95'] >= 7))
    gates['F5F6_same_bandcos'] = res['band_F5F6']
    gates['F5F6_p'] = res['null_F5F6']['p_mean']
    res['gates'] = gates
    log(f'gates: {gates}')
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    log('report saved')


if __name__ == '__main__':
    stage = sys.argv[sys.argv.index('--stage') + 1] if '--stage' in \
        sys.argv else 'selftest'
    {'selftest': run_selftest, 'collect': run_collect,
     'main': run_main}[stage]()
