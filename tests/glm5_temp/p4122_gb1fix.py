# P4122 supplement: G-B1 置换门修正 (确定性 bug 修复)
# bug: perm_p 用 mean(|permutation(diff)|) —— 全部 diff 同号时
# null 恒等观测值 -> p=1.0 退化。正确符号翻转检验: null =
# mean(sign_perm * diff), p = P(null >= obs) (上尾)。
# 本脚本重跑 baseline 前向 (80 句 ~2.5min), 存 per-pair base_gap/lgap,
# 用正确置换重算 G-B1, 并给基线效应量参照。
import sys, os, json, time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]
import p4122_clozesteer as P122  # noqa: E402

RES = P122.RES
SEED = 4122
N_PERM = 1000


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def main():
    from kv_bf_qwen14 import Engine
    texts, fam = P122.build_texts()
    n = len(texts)
    model = Engine()
    V = model.model.lm_head.out_features
    pos_ids = np.array([model.tok.encode(w, add_special_tokens=False)[0]
                        for w in P122.POS_WORDS])
    neg_ids = np.array([model.tok.encode(w, add_special_tokens=False)[0]
                        for w in P122.NEG_WORDS])

    log('supplement baseline begin')
    base_logits = np.zeros((n, V), dtype=np.float32)
    t0 = time.time()
    for s in range(0, n, 16):
        _, lg = P122.forward_batch(model, texts[s:s + 16])
        base_logits[s:s + len(lg)] = lg
        log(f'baseline {s // 16 + 1}/{(n + 15) // 16} '
            f'elapsed={time.time() - t0:.0f}s')
    base_P = P122.softmax(base_logits)
    base_gap = P122.gap_of(base_P, pos_ids, neg_ids)
    base_lgap = P122.lgap_of(base_logits, pos_ids, neg_ids)

    diff = np.array([base_gap[2 * i] - base_gap[2 * i + 1]
                     for i in range(40)])
    rng = np.random.default_rng(SEED + 1)
    signs = rng.choice([-1.0, 1.0], size=(N_PERM, 40))
    null = signs @ diff / 40.0
    p_correct = float((null >= diff.mean()).mean())
    n_pos = int((diff > 0).sum())
    log(f'corrected G-B1: mean_diff={diff.mean():.4f} '
        f'n_pos_pairs={n_pos}/40 p={p_correct:.4f}')
    log(f'base_lgap pos_ctx={base_lgap[fam == 0].mean():.3f} '
        f'neg_ctx={base_lgap[fam == 1].mean():.3f} '
        f'(自然行为 gap 的 logit 口径参照)')

    supp = {
        'note': 'G-B1 置换 bug 修正: |perm| 折叠 -> 符号翻转上尾',
        'per_pair_diff': diff.tolist(),
        'mean_diff': float(diff.mean()), 'n_pos_pairs': n_pos,
        'p_corrected': p_correct,
        'base_gap_pos_ctx': float(base_gap[fam == 0].mean()),
        'base_gap_neg_ctx': float(base_gap[fam == 1].mean()),
        'base_lgap_pos_ctx': float(base_lgap[fam == 0].mean()),
        'base_lgap_neg_ctx': float(base_lgap[fam == 1].mean()),
        'G_B1_corrected': bool(diff.mean() > 0 and p_correct < 0.01)}
    json.dump(supp, open(os.path.join(RES, 'supplement_gb1fix.json'),
                         'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'G-B1 corrected = {supp["G_B1_corrected"]}')


if __name__ == '__main__':
    main()
