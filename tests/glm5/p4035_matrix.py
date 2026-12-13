# -*- coding: utf-8 -*-
"""P4035 INV1 闭合条件系统普查：21 类大类特征矩阵（零前向，全复用冻结产物）。

PREREG: tests/glm5/result/p4035_matrix/PREREG_v1.md (冻结于任何运行之前)
数据源: p4030/p4031/p4033 report 逐类 INV1 + p4024/p4031/p4033 materials 词表
特征: A 连续嵌入几何(glm4-9b embed_tokens, safetensors) + B 分类 battery
门: G-M1..G-M6 见 PREREG。
"""
import argparse, hashlib, itertools, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'tests/glm5/result/p4035_matrix'
RES.mkdir(parents=True, exist_ok=True)
TOK_PATH = ROOT / 'models/hf/glm4-9b-chat-hf'
EMB_FILE = TOK_PATH / 'model-00001-of-00004.safetensors'
EMB_KEY = 'model.embed_tokens.weight'

LOG = RES / ('smoke_log.txt' if '--smoke' in sys.argv else 'run_log.txt')
def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')

CLOSED = ['上衣', '裤子', '裙子', '帽子', '厨房电器', '清洁电器', '影音电器', '制冷电器']
DECOUPLED = ['弦乐器', '管乐器', '键盘乐器', '打击乐器', '热带水果', '浆果',
             '淡水鱼', '海水鱼', '零食', '主食', '腌制食品', '碳酸饮料', '植物饮料']
ALL21 = CLOSED + DECOUPLED
SMOKE_CLOSED = ['上衣', '裤子', '厨房电器', '制冷电器']
SMOKE_DECOUPLED = ['弦乐器', '打击乐器', '热带水果', '浆果', '零食', '淡水鱼']

B1 = {c: '服装' for c in CLOSED[:4]}
B1.update({c: '家电' for c in CLOSED[4:]})
B1.update({c: '乐器' for c in DECOUPLED[:4]})
B1.update({c: '食物饮品' for c in ['热带水果', '浆果', '零食', '主食', '腌制食品', '碳酸饮料', '植物饮料']})
B1.update({c: '生物' for c in ['淡水鱼', '海水鱼']})
B2_DURABLE = set(CLOSED) | set(DECOUPLED[:4])          # 耐用; 其余=消耗
B3_NATURAL = {'热带水果', '浆果', '淡水鱼', '海水鱼'}     # 自然; 其余=人造
B4_SITU = set(CLOSED) | {'零食', '主食'}                # 情境功能; 其余=结构构造
B5_ZERO = {'上衣', '裤子', '裙子', '帽子'}               # b5=0 的类（无共享汉字）


def build_word_table(classes):
    """从冻结 materials 提取 类 -> (entities, sub, parent)。"""
    r24 = ROOT / 'tests/glm5/result/p4024_eqsuf/materials.json'
    r31 = ROOT / 'tests/glm5/result/p4031_lex/materials.json'
    r33 = ROOT / 'tests/glm5/result/p4033_freq/materials.json'
    table = {}
    m24 = json.load(open(r24, encoding='utf-8'))
    for pr in m24['pairs']:
        if pr['arm'] != 'Q0':
            continue
        table.setdefault(pr['c'], {'entities': [], 'g': pr['g']})
        if pr['e'] not in table[pr['c']]['entities']:
            table[pr['c']]['entities'].append(pr['e'])
    for src in (r31, r33):
        m = json.load(open(src, encoding='utf-8'))
        for c, d in m['new'].items():
            table[c] = {'entities': list(d['entities']), 'g': d['g']}
    missing = [c for c in classes if c not in table]
    assert not missing, f'词表缺类: {missing}'
    for c in classes:
        assert len(table[c]['entities']) == 3, (c, table[c])
    return {c: table[c] for c in classes}


def build_inv1(classes):
    r30 = json.load(open(ROOT / 'tests/glm5/result/p4030_chain/report_main.json', encoding='utf-8'))
    r31 = json.load(open(ROOT / 'tests/glm5/result/p4031_lex/report_main.json', encoding='utf-8'))
    r33 = json.load(open(ROOT / 'tests/glm5/result/p4033_freq/report_main.json', encoding='utf-8'))
    src = {}
    for c, v in r30['cos_inv1_per_class'].items():
        src[c] = (v, 'p4030')
    for c in ['热带水果', '浆果', '淡水鱼', '海水鱼']:
        src[c] = (r31['inv1_per_class_16'][c], 'p4031')
    for c, v in r33['inv1_new'].items():
        src[c] = (v, 'p4033')
    missing = [c for c in classes if c not in src]
    assert not missing, f'INV1 缺类: {missing}'
    return {c: {'inv1': src[c][0], 'source': src[c][1]} for c in classes}


def build_materials(classes):
    inv = build_inv1(classes)
    tab = build_word_table(classes)
    mat = {'classes': classes, 'closed': [c for c in classes if c in CLOSED],
           'decoupled': [c for c in classes if c in DECOUPLED],
           'words': tab,
           'inv1': {c: inv[c] for c in classes},
           'battery': {c: {'b1': B1[c], 'b2': '耐用' if c in B2_DURABLE else '消耗',
                           'b3': '自然' if c in B3_NATURAL else '人造',
                           'b4': '情境功能' if c in B4_SITU else '结构构造',
                           'b5': 0 if c in B5_ZERO else 1} for c in classes},
           'prereg': 'PREREG_v1.md (含 2026-12-12 12:25 勘误: 浆果 b5 0->1)'}
    raw = json.dumps(mat, ensure_ascii=False, sort_keys=True).encode('utf-8')
    mat['sha256'] = hashlib.sha256(raw).hexdigest()
    return mat


# ---------------- 置换机制 ----------------
def combo_matrix(n, k):
    return np.array(list(itertools.combinations(range(n), k)), dtype=np.int64)


def perm_p(values, idx_group1, combos=None, n_perm=None, rng=None):
    """双侧精确/随机置换 p，统计量 |Δmean|。idx_group1: 组1的类索引列表。"""
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    n1 = len(idx_group1)
    mask = np.zeros(n, dtype=bool); mask[list(idx_group1)] = True
    dobs = abs(v[mask].mean() - v[~mask].mean())
    if combos is not None:
        s1 = v[combos].sum(axis=1)
        m1 = s1 / n1
        m2 = (v.sum() - s1) / (n - n1)
        d = np.abs(m1 - m2)
        return float((d >= dobs - 1e-12).mean()), float(dobs)
    cnt = 0; total = n_perm
    r = np.random.default_rng(rng)
    for _ in range(n_perm):
        p = r.permutation(n)[:n1]
        m = np.zeros(n, dtype=bool); m[p] = True
        if abs(v[m].mean() - v[~m].mean()) >= dobs - 1e-12:
            cnt += 1
    return float((cnt + 1) / (total + 1)), float(dobs)


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    den = np.sqrt((ra**2).sum() * (rb**2).sum())
    return float((ra * rb).sum() / den) if den > 0 else 0.0


# ---------------- 嵌入特征 ----------------
def embed_features(classes, tab):
    from transformers import AutoTokenizer
    from safetensors import safe_open
    import torch
    tok = AutoTokenizer.from_pretrained(str(TOK_PATH), trust_remote_code=True)
    words = []
    for c in classes:
        words += [c, tab[c]['g']] + tab[c]['entities']
    ids = []
    wid = {}
    for w in words:
        t = tok(w, add_special_tokens=False)['input_ids']
        wid[w] = t
        ids += t
    uniq = sorted(set(ids))
    log(f'embed: {len(words)} words, {len(ids)} tokens, {len(uniq)} unique ids')
    with safe_open(str(EMB_FILE), framework='pt') as f:
        full = f.get_tensor(EMB_KEY)
        rows = full[uniq].float().numpy()
        del full
    pos = {tid: i for i, tid in enumerate(uniq)}
    def E(w):
        return rows[[pos[t] for t in wid[w]]].mean(axis=0)
    def cos(a, b):
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        return float(np.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else 0.0
    feat = {}
    for c in classes:
        es, sub, g = tab[c]['entities'], c, tab[c]['g']
        e_mean = np.mean([E(e) for e in es], axis=0)
        Esub, Eg = E(sub), E(g)
        shared = len(set(wid[sub]) & set(wid[g])) / max(len(wid[sub]), 1)
        feat[c] = {'a1_cos_sub_parent': cos(Esub, Eg),
                   'a2_cos_ent_sub': cos(e_mean, Esub),
                   'a3_cos_ent_parent': cos(e_mean, Eg),
                   'a4_norm_sub': float(np.linalg.norm(Esub)),
                   'a5_norm_parent': float(np.linalg.norm(Eg)),
                   'a6_shared_token_ratio': float(shared),
                   'b5c_computed': int(len(set(wid[sub]) & set(wid[g])) > 0)}
        assert all(np.isfinite(x) for x in feat[c].values()), (c, feat[c])
        assert feat[c]['a4_norm_sub'] > 0 and feat[c]['a5_norm_parent'] > 0, c
    return feat


# ---------------- 门与主分析 ----------------
def run_analysis(classes, mat, feat, full_enum=True):
    closed_idx = [i for i, c in enumerate(classes) if c in mat['closed']]
    inv1 = [mat['inv1'][c]['inv1'] for c in classes]
    cont_keys = ['a1_cos_sub_parent', 'a2_cos_ent_sub', 'a3_cos_ent_parent',
                 'a4_norm_sub', 'a5_norm_parent', 'a6_shared_token_ratio']
    n, k = len(classes), len(closed_idx)
    combos = combo_matrix(n, k) if full_enum else None
    log(f'perm: n={n} k={k} combos={len(combos) if combos is not None else "random"}')
    cont_results = {}
    for key in cont_keys:
        vals = [feat[c][key] for c in classes]
        p, dobs = perm_p(vals, closed_idx, combos=combos)
        # LOO（仅 main 全枚举时）
        loo = {}
        if full_enum:
            keep = np.ones(n, dtype=bool)
            for r in range(n):
                keep[:] = True; keep[r] = False
                rem = [classes[i] for i in range(n) if keep[i]]
                idx_r = [i for i, c in enumerate(rem) if c in mat['closed']]
                sub_combos_all = combos[~np.isin(combos, r).any(axis=1)]
                posmap = np.full(n, -1, dtype=np.int64)
                posmap[np.nonzero(keep)[0]] = np.arange(n - 1)
                sc = posmap[sub_combos_all]
                vr = [vals[i] for i in range(n) if keep[i]]
                pr, _ = perm_p(vr, idx_r, combos=sc)
                loo[classes[r]] = pr
        cont_results[key] = {'p_exact': p, 'abs_dmean': dobs,
                             'direction': 'closed_lower' if np.mean([feat[c][key] for c in mat['closed']]) < np.mean([feat[c][key] for c in mat['decoupled']]) else 'closed_higher',
                             'loo_max_p': max(loo.values()) if loo else None,
                             'loo': loo if loo else None}
        log(f'cont {key}: p={p:.3g} dobs={dobs:.4f} dir={cont_results[key]["direction"]} loo_max={cont_results[key]["loo_max_p"]}')
    # 分类 battery（二值特征 b2/b3/b4/b5 + b5c；b1 为 5 水平共线，单独判）
    cat_results = {}
    for key, lab in [('b2', ['耐用', '消耗']), ('b3', ['自然', '人造']),
                     ('b4', ['情境功能', '结构构造']), ('b5', [1, 0])]:
        vals = [1 if mat['battery'][c][key] == lab[0] else 0 for c in classes]
        p, dobs = perm_p(vals, closed_idx, combos=combos)
        levels_span = {}
        for lv in lab:
            cs = [c for c in classes if mat['battery'][c][key] == lv]
            levels_span[lv] = {'closed': sum(1 for c in cs if c in mat['closed']),
                               'decoupled': sum(1 for c in cs if c in mat['decoupled'])}
        collinear = all((d['closed'] == 0) or (d['decoupled'] == 0) for d in levels_span.values())
        cat_results[key] = {'p_exact': p, 'abs_dmean': dobs, 'levels_span': levels_span,
                            'perfectly_collinear': collinear,
                            'attributable': bool(p < 0.01 and not collinear)}
        log(f'cat {key}: p={p:.3g} collinear={collinear} attributable={cat_results[key]["attributable"]}')
    b5c_vals = [feat[c]['b5c_computed'] for c in classes]
    p_b5c, _ = perm_p(b5c_vals, closed_idx, combos=combos)
    cat_results['b5c_computed'] = {'p_exact': p_b5c}
    # b1 共线性判定
    b1_levels = {}
    for lv in ['服装', '家电', '乐器', '食物饮品', '生物']:
        cs = [c for c in classes if B1[c] == lv]
        b1_levels[lv] = {'closed': sum(1 for c in cs if c in mat['closed']),
                         'decoupled': sum(1 for c in cs if c in mat['decoupled'])}
    b1_collinear = all((d['closed'] == 0) or (d['decoupled'] == 0) for d in b1_levels.values())
    # G-M6 合取
    conj = {c: (mat['battery'][c]['b2'] == '耐用' and mat['battery'][c]['b4'] == '情境功能') for c in classes}
    conj_closed = [c for c in classes if conj[c]]
    g_m6_perfect = sorted(conj_closed) == sorted(mat['closed'])
    b2_imperfect = not cat_results['b2']['perfectly_collinear']
    b4_imperfect = not cat_results['b4']['perfectly_collinear']
    # 判门
    passing = [k for k, v in cont_results.items()
               if v['p_exact'] < 0.01 and (v['loo_max_p'] or 1.0) < 0.05]
    g_m1 = len(passing) > 0
    best_cont = min(cont_results.items(), key=lambda kv: kv[1]['p_exact'])[0]
    g_m3 = bool(cat_results['b5']['p_exact'] >= 0.01)
    g_m4 = bool(cat_results['b3']['p_exact'] >= 0.01)
    g_m6 = bool(g_m6_perfect and b2_imperfect and b4_imperfect)
    fails = [nm for nm, ok in [('G-M1', g_m1), ('G-M3', g_m3), ('G-M4', g_m4), ('G-M6', g_m6)] if not ok]
    verdict = 'MATRIX_SURVEY_PASS' if not fails else 'MATRIX_SURVEY_' + '_'.join(fails) + '_REJECT'
    report = {'meta': {'phase': 4035, 'classes': classes, 'n_closed': len(mat['closed']),
                       'n_decoupled': len(mat['decoupled']), 'full_enum': full_enum,
                       'materials_sha256': mat['sha256'], 'prereg': 'PREREG_v1.md'},
              'inv1_closed_range': [min(mat['inv1'][c]['inv1'] for c in mat['closed']),
                                    max(mat['inv1'][c]['inv1'] for c in mat['closed'])],
              'inv1_decoupled_range': [min(mat['inv1'][c]['inv1'] for c in mat['decoupled']),
                                       max(mat['inv1'][c]['inv1'] for c in mat['decoupled'])],
              'continuous_features': feat,
              'continuous_results': cont_results,
              'categorical_results': cat_results,
              'b1_levels': b1_levels, 'b1_collinear': b1_collinear,
              'spearman_inv1_vs_cont': {key: spearman(inv1, [feat[c][key] for c in classes]) for key in cont_keys},
              'g_m6': {'conjunction': '耐用∧情境功能', 'perfect': g_m6_perfect,
                       'predicted_closed': conj_closed, 'b2_imperfect': b2_imperfect, 'b4_imperfect': b4_imperfect},
              'g_m1_passing_features': passing, 'g_m1_best_feature': best_cont,
              'gates': {'G-M1': g_m1, 'G-M3': g_m3, 'G-M4': g_m4, 'G-M6': g_m6},
              'gates_pass_all': not fails, 'verdict': verdict}
    return report


def selftest():
    log('selftest: begin')
    # 1) 完全分离 → p 最小
    rng = np.random.default_rng(7)
    vals = list(np.linspace(10, 11, 13)) + list(np.linspace(100, 101, 8))
    rng.shuffle(vals)
    idx_hi = [i for i, v in enumerate(vals) if v >= 50]
    assert len(idx_hi) == 8
    combos = combo_matrix(21, 8)
    p, _ = perm_p(vals, idx_hi, combos=combos)
    assert p <= 2 / len(combos) + 1e-12, f'selftest1 fail p={p}'
    log(f'selftest1 (perfect separation) p={p:.3g} <= {2/len(combos):.3g} PASS')
    # 2) 零假设 → 不显著（随机置换版）
    pool = list(rng.normal(0, 1, 21))
    p2, _ = perm_p(pool, list(range(13, 21)), n_perm=20000, rng=12345)
    assert p2 > 0.05, f'selftest2 fail p={p2}'
    log(f'selftest2 (null) p_rand={p2:.3f} > 0.05 PASS')
    # 3) 全枚举 vs 随机置换一致性（中等分离）
    mid = list(rng.normal(0, 1, 13)) + list(rng.normal(0.8, 1, 8))
    p3e, _ = perm_p(mid, list(range(13, 21)), combos=combos)
    p3r, _ = perm_p(mid, list(range(13, 21)), n_perm=20000, rng=777)
    assert abs(p3e - p3r) < 0.01, f'selftest3 fail enum={p3e} rand={p3r}'
    log(f'selftest3 (enum vs rand) {p3e:.4f} vs {p3r:.4f} PASS')
    # 4) 冻结报告一致性
    mat = build_materials(ALL21)
    lo = [round(mat['inv1'][c]['inv1'], 4) for c in mat['decoupled']]
    hi = [round(mat['inv1'][c]['inv1'], 4) for c in mat['closed']]
    assert min(lo) == 0.0288 and max(lo) == 0.3440, (min(lo), max(lo))
    assert min(hi) == 0.5400 and max(hi) == 0.7812, (min(hi), max(hi))
    assert len(mat['closed']) == 8 and len(mat['decoupled']) == 13, 'group sizes'
    assert len(mat['closed']) + len(mat['decoupled']) == 21
    log('selftest4 (frozen consistency) PASS')
    json.dump({'sha256': mat['sha256']}, open(RES / 'selftest_sha.json', 'w', encoding='utf-8'))
    log('selftest: ALL PASS')


def smoke():
    log('smoke: begin (10-class subset)')
    classes = SMOKE_CLOSED + SMOKE_DECOUPLED
    mat = build_materials(classes)
    feat = embed_features(classes, mat['words'])
    rep = run_analysis(classes, mat, feat, full_enum=True)
    assert rep['gates_pass_all'] is not None and rep['verdict']
    assert np.isfinite([v['p_exact'] for v in rep['continuous_results'].values()]).all()
    json.dump(rep, open(RES / 'report_smoke.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f"smoke verdict={rep['verdict']} PASS")


def main():
    log('main: begin (21 classes, full enumeration + LOO)')
    t0 = time.time()
    mat = build_materials(ALL21)
    json.dump(mat, open(RES / 'materials.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    h = hashlib.sha256(open(RES / 'materials.json', 'rb').read()).hexdigest()
    log(f'materials sha256={h}')
    feat = embed_features(ALL21, mat['words'])
    log(f'embed done {time.time()-t0:.1f}s')
    rep = run_analysis(ALL21, mat, feat, full_enum=True)
    json.dump(rep, open(RES / 'report_main.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'main done {time.time()-t0:.1f}s verdict={rep["verdict"]}')
    for g, ok in rep['gates'].items():
        log(f'gate {g}: {"PASS" if ok else "FAIL"}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['selftest', 'smoke', 'main'])
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    {'selftest': selftest, 'smoke': smoke, 'main': main}[a.stage]()
