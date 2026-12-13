# P4099 qwen T14 重尾普查 + T7 双通道 qwen 复测 (qwen3-14b, p84 材料 216 句)
# Q1 T14: 深带逐层类差方向的逐句投影 pos_rate / med-vs-mean 裂口
#         (GLM/gemma 模式 = 组均值差>0 而逐句 med<0, pos_rate<0.5)
# Q2 T7:  差分通道(dhb) norm-lens 实体词法应 CLEAN(z<2);
#         态携带通道(句状态本身)应 READABLE(z>=2)
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4084_qwrite as P84           # noqa: E402  (材料/load_axis/arm_of)
import p4075_lexstate as P75         # noqa: E402  (state_z 机器)
import p4070_entitycirc as P70       # noqa: E402  (entity_vocab)

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4099_qtailt7')
N_LAYERS = 40
BATCH = 24
BAND = list(range(28, 40))          # 深带 L28-39
LEX_LAYERS = [34, 36, 38]
POS_GATE = 0.5                      # G-Q1 反号门
CLEAN_Z = 2.0                       # G-Q2a 差分 CLEAN
READ_Z = 2.0                        # G-Q2b 态 READABLE


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(4099)
    # trap-A: pos_rate/med-vs-mean 机器 (合成重尾: 91% 句 -0.1, 9% 句 +10)
    proj = np.concatenate([np.full(91, -0.1), np.full(9, 10.0)])
    assert proj.mean() > 0 and np.median(proj) < 0
    assert float((proj > 0).mean()) < POS_GATE, 'trap-A tail signature'
    # trap-C: 材料类行完整 (轻量; trap-B lm_head 探针在 main 内执行)
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()
    arms = sorted({P84.arm_of(k) for k in keys})
    cond = np.array([1 if 'ISA' in k else 0 for k in keys])
    assert set(np.unique(cond)) == {0, 1}
    assert len(keys) == 216
    pos_of = {k: i for i, k in enumerate(keys)}
    cnt = 0
    for c in classes:
        for e in ce[c]:
            for a in arms:
                assert f'{a}ISA|{e}|{c2g[e]}' in pos_of
                assert f'{a}BASE|{e}|{e2c[e]}' in pos_of
                cnt += 2
    assert cnt == 216, f'trap-C key coverage {cnt}'
    log('selftest ALL PASS')


def ce_all(ce, m):
    out = []
    for c, mem in ce.items():
        out += mem
    return out


def load_qwen_lmhead():
    """qwen lm_head fp32 (V, H) + final RMSNorm 权重."""
    import torch
    from kv_bf_qwen14 import Engine
    model = Engine()
    W = model.model.lm_head.weight.detach().float().cpu().numpy()
    norm_w = model.decoder.norm.weight.detach().float().cpu().numpy()
    model.close()
    return W, norm_w


def capture_states(sents):
    """qwen sandwich 前向, 读出位 states@BAND (fp32)."""
    import torch
    from kv_bf_qwen14 import Engine
    from p3962_d2_qwen14_cross import build_batch
    model = Engine()
    t = torch
    n = len(sents)
    d = model.decoder.embed_tokens.weight.shape[1]
    states = {L: np.zeros((n, d), dtype=np.float32) for L in BAND}
    pad = model.tok.pad_token_id
    done, t0 = 0, time.time()
    with t.no_grad():
        for st_ in range(0, n, BATCH):
            chunk = sents[st_:st_ + BATCH]
            nn = len(chunk)
            ids_list = [model.tok.encode(s, add_special_tokens=False)
                        for s in chunk]
            ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
            r1 = width - 2
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(N_LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    ao = layer.self_attn.o_proj(z)
                    pp = xb + ao
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    mo = layer.mlp.down_proj(hh)
                    out = pp + mo
                if b in states:
                    states[b][st_:st_ + nn] = out[range(nn), r1].float(
                    ).cpu().numpy()
                xb = out
            done += nn
            log(f'  packet {st_ // BATCH + 1}/{(n + BATCH - 1) // BATCH} '
                f'done={done}/{n} elapsed={time.time() - t0:.0f}s')
    model.close()
    return states


def run_smoke():
    log('smoke begin (8 sentences structural)')
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()
    sents = [m['sentences'][k] for k in keys[:8]]
    stt = capture_states(sents)
    for L in BAND:
        assert np.isfinite(stt[L]).all()
    log('smoke PASS (states finite)')


def run_main():
    log('main begin (qwen3-14b, 216 sentences)')
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()

    def keyfmt(a, cond_, e, c):
        if cond_ == 'ISA':
            return f'{a}ISA|{e}|{c2g[e]}'
        return f'{a}BASE|{e}|{e2c[e]}'

    arms = sorted({P84.arm_of(k) for k in keys})
    pos_of = {k: i for i, k in enumerate(keys)}
    sents = [m['sentences'][k] for k in keys]
    n = len(sents)
    cond = np.array([1 if 'ISA' in k else 0 for k in keys])
    # 类归属 (与 P4096 cls_rows 同机器)
    cls_rows = {}
    for c in classes:
        isa, base = [], []
        for e in ce[c]:
            for a in arms:
                isa.append(pos_of[keyfmt(a, 'ISA', e, c)])
                base.append(pos_of[keyfmt(a, 'BASE', e, c)])
        cls_rows[c] = (np.array(isa, dtype=int),
                       np.array(base, dtype=int))
    cls_of = np.full(n, -1, dtype=int)
    for ci, c in enumerate(classes):
        isa, base = cls_rows[c]
        cls_of[isa] = ci
        cls_of[base] = ci
    assert (cls_of >= 0).all()

    # ---- Q1: T14 重尾普查 ----
    log('capture states (band)')
    states = capture_states(sents)
    q1 = {}
    n_rev = 0
    for L in BAND:
        V = states[L].astype(np.float64)
        per_layer = []
        for ci, c in enumerate(classes):
            isa, base = cls_rows[c]
            delta = V[isa].mean(axis=0) - V[base].mean(axis=0)
            nd = np.linalg.norm(delta)
            if nd < 1e-9:
                continue
            delta = delta / nd
            proj = V[isa] @ delta
            pr = float((proj > 0).mean())
            per_layer.append({'class': c, 'pos_rate': pr,
                              'med': float(np.median(proj)),
                              'mean': float(proj.mean()),
                              'rev': pr < POS_GATE and
                              float(np.median(proj)) < 0})
        n_rev_layer = sum(1 for x in per_layer if x['rev'])
        n_rev += n_rev_layer
        q1[L] = {'n_class_rev': n_rev_layer,
                 'per_class': per_layer}
        log(f'Q1 L{L}: classes reversed={n_rev_layer}/'
            f'{len(per_layer)}')
    g_q1 = n_rev >= 2 * 8          # ≥8 层级反例 (至少 2 层×多类)
    rev_layers = [L for L in BAND if q1[L]['n_class_rev'] > 0]
    g_q1 = len(rev_layers) >= 2
    log(f'G-Q1 T14 qwen: reversed layers={rev_layers} '
        f'(gate >=2) pass={g_q1}')

    # ---- Q2: T7 双通道 norm-lens ----
    log('load qwen lm_head + final norm')
    W32, norm_w = load_qwen_lmhead()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(P70.TOK_PATH),
                                        trust_remote_code=True)
    ents = sorted({k.split('|')[1] for k in keys})
    wids = P70.entity_vocab(tok, ents)
    Wsets = [wids[e] for e in ents]
    eps = 1e-6
    # trap-B: state_z 正控/负控探针 (方向=实体词行均值应高 z; 随机≈0)
    d_probe = W32[wids[ents[0]]].mean(axis=0).astype(np.float64)
    d_probe /= np.linalg.norm(d_probe)
    rng_b = np.random.default_rng(4099)
    z_probe = P75.state_z(d_probe[None, :].astype(np.float32), W32,
                          [wids[ents[0]]], rng_b)[0]
    d_rand = rng_b.standard_normal(W32.shape[1])
    d_rand /= np.linalg.norm(d_rand)
    z_rand = P75.state_z(d_rand[None, :].astype(np.float32), W32,
                         [wids[ents[0]]], rng_b)[0]
    assert z_probe > 1.5 and z_probe - z_rand > 1.5, \
        f'trap-B probe z={z_probe:.2f} rand z={z_rand:.2f} (sep fail)'
    assert abs(z_rand) < 3.0, f'trap-B rand z={z_rand}'
    log(f'trap-B probe z={z_probe:.2f} rand z={z_rand:.2f} PASS')
    q2 = {}
    for L in LEX_LAYERS:
        V = states[L].astype(np.float64)
        # 句级 ISA-BASE 配对差分方向 (同实体同 arm 配对; P4081 口径)
        pair_isa, pair_base = [], []
        for c in classes:
            for e in ce[c]:
                for a in arms:
                    pair_isa.append(pos_of[keyfmt(a, 'ISA', e, c)])
                    pair_base.append(pos_of[keyfmt(a, 'BASE', e, c)])
        pair_isa = np.array(pair_isa, dtype=int)
        pair_base = np.array(pair_base, dtype=int)
        diff_dirs = V[pair_isa] - V[pair_base]           # (108, H)
        ents_pair = [keys[i].split('|')[1] for i in pair_isa]
        # 类级 dhb (Q1 复述 + 报告用)
        dhb = np.zeros((len(classes), V.shape[1]))
        for ci, c in enumerate(classes):
            isa, base = cls_rows[c]
            dhb[ci] = V[isa].mean(axis=0) - V[base].mean(axis=0)
        # 口径 raw-L2 (句级差分)
        ops_raw = diff_dirs / np.maximum(
            np.linalg.norm(diff_dirs, axis=1, keepdims=True), 1e-12)
        # 口径 rmsnorm+L2 (P4081 recipe)
        rms = np.sqrt((diff_dirs ** 2).mean(axis=1, keepdims=True) + eps)
        ops_n = diff_dirs / rms * norm_w[None, :]
        ops_n = ops_n / np.maximum(
            np.linalg.norm(ops_n, axis=1, keepdims=True), 1e-12)
        rng_z = np.random.default_rng(4099 + L)
        z_raw = P75.state_z(ops_raw.astype(np.float32), W32,
                            [wids[e] for e in ents_pair], rng_z)
        z_nrm = P75.state_z(ops_n.astype(np.float32), W32,
                            [wids[e] for e in ents_pair], rng_z)
        # 态携带通道: ISA 句状态本身 (每句一方向, 216 dirs)
        rms_s = np.sqrt((V ** 2).mean(axis=1, keepdims=True) + eps)
        st_n = V / rms_s * norm_w[None, :]
        st_n = st_n / np.maximum(
            np.linalg.norm(st_n, axis=1, keepdims=True), 1e-12)
        rng_s = np.random.default_rng(5000 + L)
        ents_all = [k.split('|')[1] for k in keys]
        z_state = P75.state_z(st_n.astype(np.float32), W32,
                              [wids[e] for e in ents_all], rng_s)
        # z_state 按句映射实体
        z_by_ent = {}
        for i, k in enumerate(keys):
            e = k.split('|')[1]
            z_by_ent.setdefault(e, []).append(z_state[i])
        med_state = float(np.median([np.median(v)
                                     for v in z_by_ent.values()]))
        q2[L] = {'diff_z_raw_med': float(np.median(z_raw)),
                 'diff_z_norm_med': float(np.median(z_nrm)),
                 'diff_z_raw_per_class': [round(float(x), 2)
                                          for x in z_raw],
                 'diff_z_norm_per_class': [round(float(x), 2)
                                           for x in z_nrm],
                 'state_med_by_ent': med_state}
        log(f'Q2 L{L}: diff z raw={q2[L]["diff_z_raw_med"]:.2f} '
            f'norm={q2[L]["diff_z_norm_med"]:.2f} | '
            f'state med by ent={med_state:.2f}')
    diff_ok = all(q2[L]['diff_z_raw_med'] < CLEAN_Z and
                  q2[L]['diff_z_norm_med'] < CLEAN_Z
                  for L in LEX_LAYERS)
    state_ok = any(q2[L]['state_med_by_ent'] >= READ_Z
                   for L in LEX_LAYERS)
    g_q2a, g_q2b = diff_ok, state_ok
    log(f'G-Q2a diff CLEAN={g_q2a} G-Q2b state READABLE={g_q2b}')

    verdict = ('TAIL_REV_DUAL' if (g_q1 and g_q2a and g_q2b)
               else 'TAIL_REV_DIFF_CLEAN_ONLY' if g_q1
               else 'NO_REV' if not g_q1
               else 'MIXED')
    report = {'meta': {'phase': 4099, 'model': 'qwen3-14b', 'n': n,
                       'band': [BAND[0], BAND[-1]]},
              'q1': {str(k): {'n_class_rev': v['n_class_rev'],
                              'rev_classes': [x['class'] for x in
                                              v['per_class'] if
                                              x['rev']]}
                     for k, v in q1.items()},
              'q2': {str(k): v for k, v in q2.items()},
              'gates': {'G_Q1_t14': g_q1, 'G_Q2a_diff_clean': g_q2a,
                        'G_Q2b_state_readable': g_q2b},
              'verdict': verdict}
    json.dump(report, open(os.path.join(RES, 'report_main.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    np.save(os.path.join(RES, 'states_L34.npy'), states[34])
    np.save(os.path.join(RES, 'states_L38.npy'), states[38])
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
