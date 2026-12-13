# P4105 qwen 实体词法层间追踪 (T8 跨模型同构: GLM 三段式是否复现)
# GLM 先例 (P4083): 浅携带 L1-9 -> 中带清洗 L17 谷 -> 深带重建 L26 起
# (z 2.1-2.5 单调升, READABLE_FOUND)。qwen 版: 全层读出位 norm-lens
# (final RMSNorm -> lm_head) 实体词 pct z 曲线 + 三段形态检验。
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4084_qwrite as P84           # noqa: E402  (材料)
import p4070_entitycirc as P70       # noqa: E402  (entity_vocab)

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4105_qlextrack')
N_LAYERS = 40
BATCH = 24
N_RAND = 2000
DEEP_Z = 1.5                         # G-E1 深带可读门
DEEP_L = list(range(34, 40))
SHALLOW_L = list(range(1, 10))


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def load_qwen_head():
    import torch
    from kv_bf_qwen14 import Engine
    model = Engine()
    W = model.model.lm_head.weight.detach().float().cpu().numpy()
    norm_w = model.decoder.norm.weight.detach().float().cpu().numpy()
    cfg_eps = 1e-6
    model.close()
    return W, norm_w, cfg_eps


def rmsnorm(h, w, eps):
    h = np.asarray(h, dtype=np.float64)
    rms = np.sqrt((h * h).mean(axis=-1, keepdims=True) + eps)
    return h / rms * w


def run_selftest():
    log('selftest begin')
    rng = np.random.default_rng(4105)
    # trap-A: pct/z 机器 (合成: 词表 512, 实体 3 token, 方向=词行均值
    # 应 z>0; 随机方向 z≈0)
    V, H = 512, 64
    W32 = rng.standard_normal((V, H)).astype(np.float32)
    ids = sorted(rng.choice(V, 3, replace=False).tolist())
    d_probe = W32[ids].mean(axis=0)
    d_probe /= np.linalg.norm(d_probe)
    nulls = rng.standard_normal((200, H))
    nulls /= np.linalg.norm(nulls, axis=1, keepdims=True)
    U_null = nulls @ W32.T
    po_null = np.array([np.mean([(U_null[r] < U_null[r][t]).sum()
                                 for t in ids]) / V
                        for r in range(200)])
    U = (d_probe @ W32.T).astype(np.float32)
    po = np.mean([(U < U[t]).sum() for t in ids]) / V
    z = (po - po_null.mean()) / (po_null.std() + 1e-12)
    assert z > 2.0, f'trap-A probe z={z:.2f}'
    d_rand = rng.standard_normal(H)
    d_rand /= np.linalg.norm(d_rand)
    Ur = (d_rand @ W32.T).astype(np.float32)
    po_r = np.mean([(Ur < Ur[t]).sum() for t in ids]) / V
    z_r = (po_r - po_null.mean()) / (po_null.std() + 1e-12)
    assert abs(z_r) < 2.0, f'trap-A rand z={z_r:.2f}'
    log(f'trap-A probe z={z:.2f} rand z={z_r:.2f} PASS')
    # trap-B: 材料键完整
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()
    assert len(keys) == 216
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin (8 sentences structural)')
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()
    sents = [m['sentences'][k] for k in keys[:8]]
    import torch
    from kv_bf_qwen14 import Engine
    from p3962_d2_qwen14_cross import build_batch
    model = Engine()
    t = torch
    pad = model.tok.pad_token_id
    ids_list = [model.tok.encode(s, add_special_tokens=False)
                for s in sents]
    ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
    r1 = width - 2
    xb = model.decoder.embed_tokens(ids).cuda()
    ang = model.rope(xb, pos)
    with t.no_grad():
        for b in range(4):
            with model.block(b) as layer:
                q, k, v = model.qkv(layer, xb, ang)
                z = model.attention(layer, q, k, v, mask)
                z = z.reshape(8, width, -1)
                ao = layer.self_attn.o_proj(z)
                pp = xb + ao
                h = layer.post_attention_layernorm(pp)
                hh = model.mlp_hidden(layer, h)
                mo = layer.mlp.down_proj(hh)
                out = pp + mo
            assert bool(out[range(8), r1].isfinite().all())
            xb = out
    model.close()
    log('smoke PASS')


def run_main():
    log('main begin (qwen3-14b, 216 sentences, all-layer capture)')
    m, keys, idx, e2c, c2g, classes, ce, st = P84.load_material()
    sents = [m['sentences'][k] for k in keys]
    ents = sorted({k.split('|')[1] for k in keys})
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(P70.TOK_PATH),
                                        trust_remote_code=True)
    wids = P70.entity_vocab(tok, ents)
    Wsets = [wids[e] for e in ents]

    import torch
    from kv_bf_qwen14 import Engine
    from p3962_d2_qwen14_cross import build_batch
    model = Engine()
    t = torch
    n = len(sents)
    d = model.decoder.embed_tokens.weight.shape[1]
    states = np.zeros((N_LAYERS, n, d), dtype=np.float32)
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
                rows = out[range(nn), r1].float()
                states[b, st_:st_ + nn] = rows.cpu().numpy()
                xb = out
            done += nn
            log(f'  packet {st_ // BATCH + 1}/'
                f'{(n + BATCH - 1) // BATCH} done={done}/{n} '
                f'elapsed={time.time() - t0:.0f}s')
    model.close()

    log('load lm_head + final norm; null precompute')
    W32, norm_w, eps = load_qwen_head()
    rng = np.random.default_rng(4105)
    R = rng.standard_normal((N_RAND, W32.shape[1]))
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    U_null = (R @ W32.T).astype(np.float32)
    ordm = np.argsort(U_null, axis=1)
    rankm = np.empty(U_null.shape, dtype=np.int32)
    np.put_along_axis(rankm, ordm,
                      np.arange(W32.shape[0], dtype=np.int32)[None, :],
                      axis=1)
    del ordm
    pct_null = np.stack([rankm[:, ids].mean(axis=1).astype(np.float64)
                         / W32.shape[0] for ids in Wsets], axis=1)
    mu_null = pct_null.mean(axis=0)
    sd_null = pct_null.std(axis=0) + 1e-12
    del U_null, rankm
    log('null done')

    curve = {}
    for L in range(N_LAYERS):
        h = states[L].astype(np.float64)
        hn = rmsnorm(h, norm_w, eps)
        hn = hn / np.maximum(np.linalg.norm(hn, axis=1, keepdims=True),
                             1e-12)
        U = (hn.astype(np.float32) @ W32.T).astype(np.float32)
        zs = np.zeros(len(ents))
        ent_of = {}
        for i, k in enumerate(keys):
            ent_of.setdefault(k.split('|')[1], []).append(i)
        for ei, e in enumerate(ents):
            ids_e = Wsets[ei]
            zz = []
            for i in ent_of[e]:
                lg = U[i]
                po = float(np.mean([(lg < lg[t_]).sum() for t_ in ids_e])) \
                    / W32.shape[0]
                zz.append((po - mu_null[ei]) / sd_null[ei])
            zs[ei] = np.median(zz)
        curve[L] = float(np.median(zs))
        log(f'L{L}: z med={curve[L]:.3f}')
    np.save(os.path.join(RES, 'z_curve.npy'),
            np.array([curve[L] for L in range(N_LAYERS)]))

    deep_med = float(np.median([curve[L] for L in DEEP_L]))
    shallow_med = float(np.median([curve[L] for L in SHALLOW_L]))
    valley_L = int(np.argmin([curve[L] for L in range(10, 34)])) + 10
    g_e1 = deep_med >= DEEP_Z
    peak_deep = max(curve[L] for L in DEEP_L)
    log(f'G-E1 deep z med={deep_med:.3f} (gate {DEEP_Z}) pass={g_e1}')
    log(f'shallow med={shallow_med:.3f} valley@L{valley_L} '
        f'z={curve[valley_L]:.3f} deep peak={peak_deep:.3f}')
    # 三段形态 (GLM: 浅>0 -> 中谷 -> 深峰)
    shape = ('THREE_PHASE' if (shallow_med > 0 and
                               curve[valley_L] < shallow_med and
                               peak_deep > shallow_med and g_e1)
             else 'DEEP_ONLY' if g_e1
             else 'ABSENT')
    verdict = f'QWEN_{shape}'
    report = {'meta': {'phase': 4105, 'model': 'qwen3-14b', 'n': 216,
                       'norm_lens': 'final RMSNorm -> lm_head'},
              'z_curve': {str(L): curve[L] for L in range(N_LAYERS)},
              'summary': {'deep_med': deep_med, 'shallow_med':
                          shallow_med, 'valley_L': valley_L,
                          'valley_z': curve[valley_L],
                          'deep_peak': peak_deep},
              'gates': {'G_E1_deep_readable': g_e1},
              'glm_ref': 'P4083/P4079: shallow L1-9>0, valley L17, '
                         'deep L26+ peak z 2.1-2.5',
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
