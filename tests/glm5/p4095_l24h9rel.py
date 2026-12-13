# P4095 L24h9 第三次复测：相对门 + 换实体 (p4020 holdout, 216句 x2条件)
# 教训吸收: P4092 门移植失败 -> 本轮全部门为相对设计
#   G-R0 swap 词法翻转(相对零门)  G-R1 1280头相对排名>=95%
#   G-R2 swap 焦点保持  G-R3 逐句跟随相关(spearman>=0.5)
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4083_lextrack as P83          # noqa: E402
import p4070_entitycirc as P70        # noqa: E402
import p4065_driftsem as P65          # noqa: E402  (p4020 材料)
import p4086_attnprobe as P86         # noqa: E402  (capture 机器)

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4095_l24h9rel')
N_RAND = 2000
TARGET = (24, 9)
RANK_PCT = 0.95        # G-R1
SWAP_Z = 1.5           # G-R2 (相对 null)
RATIO_GATE = 2.0
SIGN_RATE = 0.8
FOLLOW_RHO = 0.5       # G-R3


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def load_materials():
    D = P65.load_inputs()
    keys = D['keys']
    ents = [k.split('|')[1] for k in keys]
    sents = [D['m']['sentences'][k] for k in keys]
    # 同类实体循环对 (P70 主材料 36 实体 = holdout 36 实体)
    m, idx, e2c, es, classes, ce = P70.load_data()
    assert sorted(es) == sorted(set(ents)), 'entity set mismatch'
    pair = {}
    for c in classes:
        members = sorted(e2c_inv(e2c, c))
        for i, e in enumerate(members):
            pair[e] = members[(i + 1) % len(members)]
    assert all(pair[e] != e for e in es)
    sents_sw = [s.replace(e, pair[e], 1)
                for s, e in zip(sents, ents)]
    ents_sw = [pair[e] for e in ents]
    return keys, sents, ents, sents_sw, ents_sw, es, pair


def e2c_inv(e2c, c):
    return [e for e, cc in e2c.items() if cc == c]


def run_selftest():
    log('selftest begin (P86 full trap suite + swap integrity)')
    P86.run_selftest()
    from transformers import AutoTokenizer
    keys, sents, ents, sents_sw, ents_sw, es, pair = load_materials()
    tok = AutoTokenizer.from_pretrained(str(P70.TOK_PATH),
                                        trust_remote_code=True)
    wids = P70.entity_vocab(tok, es)
    # trap-S1: swap 恰替换一次且新实体名出现于 swap 句
    for i, (s, e, ssw, esw) in enumerate(zip(sents, ents, sents_sw,
                                             ents_sw)):
        assert esw == pair[e]
        assert esw in ssw, f'swap entity missing row {i}'
        assert e not in ssw, f'old entity leaked row {i}'
    # trap-S2: swap 后新实体 token 仍在句中 (ent_mask 定位前提)
    bad = 0
    for ssw, esw in zip(sents_sw, ents_sw):
        ids = tok.encode(ssw, add_special_tokens=False)
        et = set(wids[esw])
        if sum(1 for t in ids if t in et) < 1:
            bad += 1
    assert bad == 0, f'trap-S2 swap entity-token hit fail {bad}'
    # trap-S3: pair 覆盖全实体且同类
    for e in es:
        assert pair[e] in es and pair[e] != e
        assert P70.load_data()[2][e] == P70.load_data()[2][pair[e]]
    log(f'selftest ALL PASS ({len(sents)} sents, swap OK)')


def run_smoke():
    log('smoke begin (24 sentences x 2 conditions)')
    keys, sents, ents, sents_sw, ents_sw, es, pair = load_materials()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(P70.TOK_PATH),
                                        trust_remote_code=True)
    wids = P70.entity_vocab(tok, es)
    W32 = P70.load_lmhead()
    R = P83.make_rand_dirs(N_RAND, 4083)
    pct_null = P83.pct_null_precompute(R, W32, [wids[e] for e in es])
    z1 = P86.gpu_capture(sents[:24], ents[:24], wids, W32, pct_null)
    z2 = P86.gpu_capture(sents_sw[:24], ents_sw[:24], wids, W32, pct_null)
    for z in (z1, z2):
        assert np.isfinite(z[0]).all() and np.isfinite(z[2]).all()
        assert np.isfinite(z[3]).all()
    log(f'smoke PASS orig z_res L34 med='
        f'{float(np.median(z1[2][:, 34])):.2f} '
        f'swap z_res L34 med='
        f'{float(np.median(z2[2][:, 34])):.2f}')


def run_main():
    log('main begin (p4020 holdout x2 conditions, 216 sentences)')
    keys, sents, ents, sents_sw, ents_sw, es, pair = load_materials()
    assert len(sents) == 216
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(P70.TOK_PATH),
                                        trust_remote_code=True)
    wids = P70.entity_vocab(tok, es)
    W32 = P70.load_lmhead()
    log('null precompute (seed 4083)')
    R = P83.make_rand_dirs(N_RAND, 4083)
    pct_null = P83.pct_null_precompute(R, W32, [wids[e] for e in es])

    log('capture condition=orig')
    z_attn, z_mlp, z_res, mass, states = P86.gpu_capture(
        sents, ents, wids, W32, pct_null)
    log('capture condition=swap')
    za_sw, zm_sw, zr_sw, ms_sw, st_sw = P86.gpu_capture(
        sents_sw, ents_sw, wids, W32, pct_null)
    np.save(os.path.join(RES, 'z_attn_orig.npy'), z_attn)
    np.save(os.path.join(RES, 'z_res_orig.npy'), z_res)
    np.save(os.path.join(RES, 'z_attn_swap.npy'), za_sw)
    np.save(os.path.join(RES, 'z_res_swap.npy'), zr_sw)
    np.save(os.path.join(RES, 'mass_orig.npy'), mass)
    np.save(os.path.join(RES, 'mass_swap.npy'), ms_sw)

    # chance-normalized ratio (两条件各自定位)
    ids_all = [tok.encode(s, add_special_tokens=False) for s in sents]
    n_ent = np.array([sum(1 for x in idsl if x in set(wids[ents[i]]))
                      for i, idsl in enumerate(ids_all)])
    clen = np.array([len(x) for x in ids_all])
    chance = n_ent / np.maximum(clen, 1)
    ratio = mass / np.maximum(chance[:, None, None], 1e-12)
    ids_sw = [tok.encode(s, add_special_tokens=False) for s in sents_sw]
    n_ent_sw = np.array([sum(1 for x in idsl if x in set(wids[ents_sw[i]]))
                         for i, idsl in enumerate(ids_sw)])
    clen_sw = np.array([len(x) for x in ids_sw])
    chance_sw = n_ent_sw / np.maximum(clen_sw, 1)
    ratio_sw = ms_sw / np.maximum(chance_sw[:, None, None], 1e-12)

    L, h = TARGET
    med_attn_o = np.median(z_attn, axis=0)
    med_attn_s = np.median(za_sw, axis=0)

    # G-R0: 两条件读出词法均有效 (相对零门)
    med_res_o = float(np.median(z_res[:, 34]))
    med_res_s = float(np.median(zr_sw[:, 34]))
    g_r0 = med_res_o > 0 and med_res_s > 0
    log(f'G-R0 z_res L34 med orig={med_res_o:.3f} swap={med_res_s:.3f} '
        f'pass={g_r0}')

    # G-R1: orig L24h9 med_z 相对 1280 头排名
    z_l24h9_o = float(med_attn_o[L, h])
    rank_pct = float((med_attn_o.flatten() <= z_l24h9_o).mean())
    g_r1 = rank_pct >= RANK_PCT
    log(f'G-R1 L24h9 orig med_z={z_l24h9_o:.3f} '
        f'rank_pct={rank_pct:.4f} pass={g_r1}')

    # G-R2: swap 焦点保持
    z_l24h9_s = float(med_attn_s[L, h])
    r_s = ratio_sw[:, L, h]
    med_ratio_s = float(np.median(r_s))
    sign_s = float((r_s > 1).mean())
    g_r2 = z_l24h9_s >= SWAP_Z and med_ratio_s >= RATIO_GATE \
        and sign_s >= SIGN_RATE
    log(f'G-R2 L24h9 swap med_z={z_l24h9_s:.3f} '
        f'med_ratio={med_ratio_s:.3f} sign={sign_s:.3f} pass={g_r2}')

    # G-R3: 逐句跟随相关
    from scipy.stats import spearmanr
    r_o = ratio[:, L, h]
    rho_ratio = float(spearmanr(r_o, r_s).statistic)
    rho_z = float(spearmanr(z_attn[:, L, h], za_sw[:, L, h]).statistic)
    g_r3 = rho_ratio >= FOLLOW_RHO
    log(f'G-R3 follow corr ratio rho={rho_ratio:.3f} '
        f'(z rho={rho_z:.3f}) pass={g_r3}')

    # 描述: orig cells census + swap cells census
    def census(med):
        return [(int(l), int(hh), round(float(med[l, hh]), 3))
                for l in range(P86.N_LAYERS) for hh in range(P86.HEADS)
                if med[l, hh] >= 2.0]
    cells_o = census(med_attn_o)
    cells_s = census(med_attn_s)
    log(f'cells orig={len(cells_o)} swap={len(cells_s)}')
    log(f'cells orig detail: {cells_o}')
    log(f'cells swap detail: {cells_s}')

    verdict = ('CONFIRMED_RELATIVE' if (g_r0 and g_r1 and g_r2 and g_r3)
               else 'MATERIAL_FAIL' if not g_r0
               else 'RANK_NOT_FOLLOW' if (g_r1 and not (g_r2 or g_r3))
               else 'NOT_REPLICATED')
    report = {'meta': {'phase': 4095, 'model': 'glm4-9b', 'n': 216,
                       'material': 'p4020 holdout x2 (orig/swap-entity)',
                       'target': 'L24h9'},
              'gates': {'G_R0_lex': g_r0, 'G_R1_rank': g_r1,
                        'G_R2_swap_focus': g_r2, 'G_R3_follow': g_r3},
              'l24h9': {'orig_med_z': z_l24h9_o, 'rank_pct': rank_pct,
                        'swap_med_z': z_l24h9_s,
                        'swap_med_ratio': med_ratio_s,
                        'swap_sign_rate': sign_s,
                        'follow_rho_ratio': rho_ratio,
                        'follow_rho_z': rho_z},
              'z_res_L34_med': {'orig': med_res_o, 'swap': med_res_s},
              'cells_orig': cells_o, 'cells_swap': cells_s,
              'verdict': verdict}
    json.dump(report, open(os.path.join(RES, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f'VERDICT: {verdict}')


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
