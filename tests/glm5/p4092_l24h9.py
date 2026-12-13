# P4092 L24h9「实体搬运头」留出复测 —— 换句式族 (p4020, 216句)
# 协议 = P4086 gpu_capture/analyze 逐字重放; 焦点门 G-H1/G-H2 + 全 cells 描述
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4083_lextrack as P83          # noqa: E402
import p4070_entitycirc as P70        # noqa: E402
import p4065_driftsem as P65          # noqa: E402  (p4020 材料)
import p4086_attnprobe as P86         # noqa: E402  (capture/analyze 机器)

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4092_l24h9')
N_RAND = 2000
TARGET = (24, 9)          # L24h9
Z_GATE = 2.0              # 同 P86 G-B1 效应量
RATIO_GATE = 2.0
SIGN_RATE = 0.8
H0_GATE = 2.0             # G-H0: 留出材料 z_res L34 med 可读性


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def load_holdout():
    D = P65.load_inputs()
    keys = D['keys']
    ents = [k.split('|')[1] for k in keys]
    sents = [D['m']['sentences'][k] for k in keys]
    return keys, sents, ents, D


def run_selftest():
    log('selftest begin (P86 full trap suite + holdout spans)')
    # P86 selftest 写它自己的 RES log, 逻辑独立, 直接调用
    P86.run_selftest()
    # trap-H: holdout entity span 位置定位
    from transformers import AutoTokenizer
    keys, sents, ents, D = load_holdout()
    tok = AutoTokenizer.from_pretrained(str(P70.TOK_PATH),
                                        trust_remote_code=True)
    wids = P70.entity_vocab(tok, sorted(set(ents)))
    bad = 0
    for k, s, e in zip(keys, sents, ents):
        ids = tok.encode(s, add_special_tokens=False)
        et = set(wids[e])
        n_hit = sum(1 for t in ids if t in et)
        if n_hit < 1:
            bad += 1
    assert bad == 0, f'trap-H entity-token hit fail {bad}'
    log(f'trap-H holdout entity-token presence PASS ({len(keys)} sents, '
        f'{len(set(ents))} ents)')
    log('selftest ALL PASS')


def run_main():
    log('main begin (p4020 holdout, 216 sentences, glm4-9b)')
    keys, sents, ents, D = load_holdout()
    assert len(sents) == 216
    es = sorted(set(ents))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(P70.TOK_PATH),
                                        trust_remote_code=True)
    wids = P70.entity_vocab(tok, es)
    W32 = P70.load_lmhead()
    log('null precompute (P83 machine, same 36-entity vocab, seed 4083)')
    t0 = time.time()
    R = P83.make_rand_dirs(N_RAND, 4083)
    pct_null = P83.pct_null_precompute(R, W32, [wids[e] for e in es])
    log(f'null done in {time.time() - t0:.0f}s')
    z_attn, z_mlp, z_res, mass, states = P86.gpu_capture(
        sents, ents, wids, W32, pct_null)
    np.save(os.path.join(RES, 'z_attn.npy'), z_attn)
    np.save(os.path.join(RES, 'z_mlp.npy'), z_mlp)
    np.save(os.path.join(RES, 'z_res.npy'), z_res)
    np.save(os.path.join(RES, 'mass.npy'), mass)
    np.save(os.path.join(RES, 'states_all_layers.npy'), states)

    # trap-A2: GPU z path vs P83 CPU recipe (L34 pooled)
    w_np, epsn = P83.load_norm_w()
    rows34 = np.stack([np.asarray(states[34, i], dtype=np.float64)
                       for i in range(216)])
    rows34 = P83.rmsnorm(rows34, w_np, epsn)
    rows34 /= np.linalg.norm(rows34, axis=1, keepdims=True)
    U34 = (rows34 @ W32.T).astype(np.float32)
    zcpu = []
    for i, k in enumerate(keys):
        e = k.split('|')[1]
        lg = U34[i]
        ids = wids[e]
        po = float(np.mean([int((lg < lg[t]).sum()) for t in ids])) / \
            U34.shape[1]
        mu, sd = pct_null[:, es.index(e)].mean(), \
            pct_null[:, es.index(e)].std() + 1e-12
        zcpu.append((po - mu) / sd)
    med_cpu = float(np.median(zcpu))
    med_gpu = float(np.median(z_res[:, 34]))
    log(f'trap-A2 z_res L34 GPU={med_gpu:.3f} CPU-P83={med_cpu:.3f} '
        f'diff={abs(med_gpu - med_cpu):.3f}')
    assert abs(med_gpu - med_cpu) < 0.05, 'trap-A2 path gap'

    # G-H0: holdout lexical readability at L34
    g_h0 = med_gpu >= H0_GATE
    log(f'G-H0 holdout z_res L34 med={med_gpu:.3f} gate={H0_GATE} '
        f'pass={g_h0}')

    # focus gates on L24h9
    med_attn = np.median(z_attn, axis=0)          # (40,32)
    L, h = TARGET
    z_l24h9 = float(med_attn[L, h])
    g_h1 = z_l24h9 >= Z_GATE
    # localization: entity positions per row
    ids_all = [tok.encode(s, add_special_tokens=False) for s in sents]
    n_ent = np.array([sum(1 for x in idsl if x in set(wids[ents[i]]))
                      for i, idsl in enumerate(ids_all)])
    clen = np.array([len(x) for x in ids_all])
    chance = n_ent / clen
    ratio = mass / np.maximum(chance[:, None, None], 1e-12)
    r_l24h9 = ratio[:, L, h]
    med_ratio_l24h9 = float(np.median(r_l24h9))
    sign_rate_l24h9 = float((r_l24h9 > 1).mean())
    g_h2 = med_ratio_l24h9 >= RATIO_GATE and sign_rate_l24h9 >= SIGN_RATE
    log(f'G-H1 L24h9 med_z={z_l24h9:.3f} pass={g_h1}')
    log(f'G-H2 L24h9 med_ratio={med_ratio_l24h9:.3f} '
        f'sign_rate={sign_rate_l24h9:.3f} pass={g_h2}')

    # full cell census on holdout (description + G-B1 re-count)
    cells = [(l, hh) for l in range(P86.N_LAYERS)
             for hh in range(P86.HEADS) if med_attn[l, hh] >= Z_GATE]
    cell_info = [{'L': int(l), 'h': int(hh),
                  'med_z': round(float(med_attn[l, hh]), 3),
                  'med_ratio': round(float(np.median(ratio[:, l, hh])), 2),
                  'sign_rate': round(float((ratio[:, l, hh] > 1).mean()), 3)}
                 for (l, hh) in cells]
    log(f'holdout cells (med z>=2): {len(cells)}')
    for c in cell_info:
        log(f'  cell L{c["L"]}h{c["h"]} '
            f'z={c["med_z"]} ratio={c["med_ratio"]} '
            f'sign={c["sign_rate"]}')

    # verdict
    if not g_h0:
        verdict = 'MATERIAL_FAIL'
    elif g_h1 and g_h2:
        verdict = 'CONFIRMED_MOVER'
    elif g_h1:
        verdict = 'LEX_NOT_LOCALIZED'
    elif g_h2:
        verdict = 'ATTN_NOT_LEX'
    else:
        verdict = 'NOT_REPLICATED'
    # G-B1 re-count (P4086 悬案: 4 cells 差一票)
    g_b1_recount = len(cells) >= P86.MIN_CELLS
    report = {'meta': {'phase': 4092, 'model': 'glm4-9b', 'n': 216,
                       'material': 'p4020 holdout (new template family)',
                       'target': 'L24h9'},
              'trapA2': {'gpu_med_L34': med_gpu, 'cpu_med_L34': med_cpu},
              'gates': {'G_H0_readability': g_h0, 'G_H1_lex': g_h1,
                        'G_H2_loc': g_h2,
                        'G_B1_recount_5cells': g_b1_recount},
              'l24h9': {'med_z': z_l24h9,
                        'med_ratio': med_ratio_l24h9,
                        'sign_rate': sign_rate_l24h9},
              'holdout_cells': cell_info,
              'z_res_med_profile': [round(float(x), 3)
                                    for x in np.median(z_res, axis=0)],
              'verdict': verdict}
    json.dump(report, open(os.path.join(RES, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'G-B1 recount: {len(cells)} cells (gate 5) -> {g_b1_recount}')
    log(f'VERDICT: {verdict}')


def run_smoke():
    log('smoke begin (24 sentences structural)')
    keys, sents, ents, D = load_holdout()
    es = sorted(set(ents))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(P70.TOK_PATH),
                                        trust_remote_code=True)
    wids = P70.entity_vocab(tok, es)
    W32 = P70.load_lmhead()
    R = P83.make_rand_dirs(N_RAND, 4083)
    pct_null = P83.pct_null_precompute(R, W32, [wids[e] for e in es])
    z_attn, z_mlp, z_res, mass, states = P86.gpu_capture(
        sents[:24], ents[:24], wids, W32, pct_null)
    assert z_attn.shape == (24, P86.N_LAYERS, P86.HEADS)
    assert np.isfinite(z_attn).all() and np.isfinite(z_res).all()
    log(f'smoke PASS z_res med L34='
        f'{float(np.median(z_res[:, 34])):.2f} '
        f'mass finite={bool(np.isfinite(mass).all())}')


if __name__ == '__main__':
    os.makedirs(RES, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        run_selftest()
    elif a.stage == 'smoke':
        run_smoke()
    else:
        run_main()
