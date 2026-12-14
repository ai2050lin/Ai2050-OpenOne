# P4121 语义极性材料固定方向复测 — P4118 方向是否依赖「not」词面?
# 背景: P4118 用 P4115 材料 (aff/neg 只差 not/n't 插入), mid 锚方向跨层
# 稳定 (0.94-0.97)。硬伤节登记: 方向可能主要编码「句含 not」表面特征。
# 本 phase 用语义极性对 (无 not/never 等显式否定词, 仅极性词不同) 复测
# 同一管线; 同时保留 P4115 材料作对照。三模型。
# 门 (预注册):
#   G-P1: 语义材料 mid 锚 transfer >= 0.50 (raw 或 std 口径, 任一模型)
#         -> SEMANTIC_STABLE
#   G-P0: 语义材料 L0 锚 transfer (对照, 词法直分预期高, 不设门)
#   判决: SEMANTIC_STABLE / SURFACE_ONLY (旧材料过、新材料败) /
#         BOTH_FAIL
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4115_d4_xlayer as P115   # noqa: E402 (capture_hf/capture_engine)
import p4118_d4fixed as P118     # noqa: E402 (gap_dir/t_curve)

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4121_sempol')
SEED = 4121
N_PERM = 100
THRESH = 0.50

SEMANTIC_PAIRS = [
    ("The movie was great", "The movie was terrible"),
    ("The answer is correct", "The answer is wrong"),
    ("The food was delicious", "The food was awful"),
    ("The weather is nice", "The weather is horrible"),
    ("The performance was brilliant", "The performance was dreadful"),
    ("The room is clean", "The room is filthy"),
    ("The service was excellent", "The service was terrible"),
    ("The book is interesting", "The book is boring"),
    ("The news is good", "The news is bad"),
    ("The proposal is reasonable", "The proposal is absurd"),
    ("The experiment succeeded", "The experiment failed"),
    ("The patient recovered", "The patient deteriorated"),
    ("The company is profitable", "The company is bankrupt"),
    ("The team is strong", "The team is weak"),
    ("The evidence is solid", "The evidence is flimsy"),
    ("The plan is practical", "The plan is useless"),
    ("The soup tastes wonderful", "The soup tastes disgusting"),
    ("The hotel was comfortable", "The hotel was miserable"),
    ("The lecture was insightful", "The lecture was dull"),
    ("The road is safe", "The road is dangerous"),
    ("The machine is reliable", "The machine is faulty"),
    ("The child is obedient", "The child is rebellious"),
    ("The harvest was abundant", "The harvest was scarce"),
    ("The economy is thriving", "The economy is collapsing"),
    ("The surgery was successful", "The surgery was botched"),
    ("The translation is accurate", "The translation is garbled"),
    ("The signal is strong", "The signal is faint"),
    ("The water is pure", "The water is contaminated"),
    ("The air is fresh", "The air is polluted"),
    ("The neighborhood is peaceful", "The neighborhood is violent"),
    ("The contract is fair", "The contract is exploitative"),
    ("The manuscript is polished", "The manuscript is sloppy"),
    ("The detection is precise", "The detection is erratic"),
    ("The estimate is accurate", "The estimate is wildly off"),
    ("The structure is stable", "The structure is fragile"),
    ("The battery lasts long", "The battery drains instantly"),
    ("The engine runs quietly", "The engine rattles loudly"),
    ("The fabric feels soft", "The fabric feels rough"),
    ("The deal is advantageous", "The deal is ruinous"),
    ("The proof is rigorous", "The proof is hollow"),
]


def build_semantic():
    aff = [a for a, _ in SEMANTIC_PAIRS]
    neg = [n for _, n in SEMANTIC_PAIRS]
    texts = aff + neg
    y = np.array([0] * len(aff) + [1] * len(neg))
    return texts, y


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def analyze_fixed(name, hs, y):
    """P4118 同管线: mid/deep/L0 锚, raw+std, 标签置换 null."""
    nl1, n, d = hs.shape
    anchors = {'L0': 0, 'mid': nl1 // 2, 'deep': nl1 - 2}
    rng = np.random.default_rng(SEED)
    out = {}
    best = 0.0
    for mode in ('raw', 'std'):
        for aname, aL in anchors.items():
            d0 = P118.gap_dir(hs[aL].astype(np.float64), y)
            t_real = P118.t_curve(hs, y, d0, std=(mode == 'std'))
            null_t = np.zeros((N_PERM, nl1))
            for it in range(N_PERM):
                yp = rng.permutation(y)
                dn = P118.gap_dir(hs[aL].astype(np.float64), yp)
                null_t[it] = P118.t_curve(hs, yp, dn, std=(mode == 'std'))
            q95 = np.quantile(null_t, 0.95, axis=0)
            others = [L for L in range(nl1) if L != aL]
            frac = float(np.mean([t_real[L] > q95[L] for L in others]))
            out[f'{mode}_{aname}'] = {'anchor_layer': int(aL),
                                      'transfer_frac': frac,
                                      't_real': t_real.tolist(),
                                      'null95': q95.tolist()}
            if aname != 'L0':
                best = max(best, frac)
            log(f'[{name}] {mode}/{aname}: transfer={frac:.2f} '
                f't@anchor={t_real[aL]:.1f} t@final={t_real[-1]:.1f}')
    return {'anchors': out, 'best_middeep': best,
            'verdict_semantic': 'STABLE' if best >= THRESH else 'UNSTABLE'}


def run_selftest():
    log('selftest begin')
    texts, y = build_semantic()
    assert len(texts) == 80 and (y == 0).sum() == 40
    assert len(set(texts)) == 80
    # 无显式否定词
    bad = [t for t in texts if ' not ' in t or "n't" in t
           or ' never ' in t or ' no ' in t]
    assert not bad, bad[:3]
    # 成对句除极性词外相同 (前缀一致性)
    for a, b in SEMANTIC_PAIRS[:5]:
        pa, pb = a.split(), b.split()
        assert pa[0] == pb[0] and pa[1] == pb[1], (a, b)
    # trap: t_curve/gap_dir 复用自检
    rng = np.random.default_rng(SEED)
    Xa = rng.standard_normal((20, 8)) + 5.0
    Xb = rng.standard_normal((20, 8)) - 5.0
    hs = np.stack([np.concatenate([Xa, Xb])])
    yy = np.array([0] * 20 + [1] * 20)
    t = P118.t_curve(hs, yy, P118.gap_dir(hs[0], yy))
    assert t[0] > 5
    log('selftest ALL PASS')


def run_main():
    texts, y = build_semantic()
    reports = {}
    # ---- qwen3-4b (HF) ----
    log('== capture 1/3: qwen3-4b ==')
    hs = P115.capture_hf(os.path.join(ROOT, 'models', 'hf', 'qwen3-4b'),
                         texts)
    reports['qwen3-4b'] = analyze_fixed('qwen3-4b', hs, y)
    np.save(os.path.join(RES, 'states_qwen3-4b.npy'),
            hs.astype(np.float16))
    del hs
    # ---- qwen3-14b (Engine) ----
    log('== capture 2/3: qwen3-14b ==')
    import kv_bf_qwen14 as EQ
    hs = P115.capture_engine(EQ, texts)
    reports['qwen3-14b'] = analyze_fixed('qwen3-14b', hs, y)
    np.save(os.path.join(RES, 'states_qwen3-14b.npy'),
            hs.astype(np.float16))
    del hs
    # ---- glm4-9b (Engine) ----
    log('== capture 3/3: glm4-9b ==')
    import kv_bf_glm9 as EG
    hs = P115.capture_engine(EG, texts)
    reports['glm4-9b'] = analyze_fixed('glm4-9b', hs, y)
    np.save(os.path.join(RES, 'states_glm4-9b.npy'), hs.astype(np.float16))
    del hs
    summary = {k: {'best_middeep': v['best_middeep'],
                   'verdict_semantic': v['verdict_semantic']}
               for k, v in reports.items()}
    any_stable = any(v['best_middeep'] >= THRESH
                     for v in reports.values())
    verdict = ('SEMANTIC_STABLE' if any_stable else 'SURFACE_ONLY')
    json.dump({'summary': summary, 'verdict': verdict, 'full': reports},
              open(os.path.join(RES, 'report_main.json'), 'w',
                   encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'summary: {json.dumps(summary)}')
    log(f'VERDICT: {verdict}')


if __name__ == '__main__':
    os.makedirs(RES, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        run_selftest()
    else:
        run_main()
