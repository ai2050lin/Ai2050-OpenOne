# P4091 post-hoc 诊断（不进门）:
# D1: 实体位置 vs 读出位 各层 h·s_in 投影幅度（解释 epos patch 为何零效应）
# D2: swap-tok 镜像性正式检验（swap z_in ≈ A0 z_out? swap z_out ≈ A0 z_in?）
import sys, os, json, time
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4083_lextrack as P83          # noqa: E402
import p4070_entitycirc as P70        # noqa: E402
import p4091_entpos as P91            # noqa: E402

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4091_entpos')
LAYERS_DIAG = [5, 9, 17, 26, 34, 38]


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'posthoc_log.txt'), 'a',
              encoding='utf-8') as f:
        f.write(line + '\n')


def main():
    os.makedirs(RES, exist_ok=True)
    keys, sents, ents, es, pair = P91.load_materials()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(P70.TOK_PATH),
                                        trust_remote_code=True)
    wids = P70.entity_vocab(tok, es)
    W32 = P70.load_lmhead()
    Wsets = [np.asarray(wids[e], dtype=int) for e in es]
    all_ids = np.unique(np.concatenate(Wsets))
    u_all = W32[all_ids].astype(np.float64).mean(axis=0)
    w, eps = P83.load_norm_w()
    sdir = P91.build_sdir(P70, P83, es, wids, W32, u_all, w, eps)

    import torch
    from kv_bf_glm9 import Engine
    from p3962_d2_qwen14_cross import build_batch
    model = Engine()
    n = len(sents)
    pad = model.tok.pad_token_id
    BATCH = 24
    N_LAYERS = 40
    # capture h at entity pos + readout pos for diag layers
    h_ent = {L: np.zeros((n, 4096), dtype=np.float16) for L in LAYERS_DIAG}
    h_rd = {L: np.zeros((n, 4096), dtype=np.float16) for L in LAYERS_DIAG}
    t0 = time.time()
    with torch.no_grad():
        for st in range(0, n, BATCH):
            chunk = sents[st:st + BATCH]
            nn = len(chunk)
            enc = [model.tok.encode(s, add_special_tokens=False)
                   for s in chunk]
            ids, vb, pos, mask, width = build_batch(enc, pad, 'cuda')
            r1 = width - 2
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            for b in range(N_LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    pp = xb + layer.self_attn.o_proj(
                        z.reshape(nn, width, -1))
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    out = pp + layer.mlp.down_proj(hh)
                if b in LAYERS_DIAG:
                    for i in range(nn):
                        gi = st + i
                        span = len(wids[ents[gi]])
                        # entity pos: mean over span tokens
                        h_ent[b][gi] = out[i, :span].float().mean(
                            0).cpu().numpy().astype(np.float16)
                        h_rd[b][gi] = out[i, r1].float().cpu(
                            ).numpy().astype(np.float16)
                xb = out
            if (st // BATCH) % 5 == 0:
                log(f'  fwd {st + nn}/{n} ({time.time() - t0:.0f}s)')
    model.close()

    # D1: projection magnitudes (no rmsnorm here: raw residual dot)
    # also rmsnorm'd version (readout-space recipe)
    report = {'D1': {}, 'D2': {}}
    wt_w = torch.from_numpy(np.ascontiguousarray(w)).cuda().double()
    for L in LAYERS_DIAG:
        he = torch.from_numpy(h_ent[L].astype(np.float32)).cuda().double()
        hr = torch.from_numpy(h_rd[L].astype(np.float32)).cuda().double()
        se = torch.stack([torch.from_numpy(sdir[e]).cuda().double()
                          for e in ents])
        pe = (he * se).sum(-1).cpu().numpy()
        pr = (hr * se).sum(-1).cpu().numpy()
        # rmsnorm'd
        rms_e = torch.sqrt((he * he).mean(-1, keepdim=True) + eps)
        he_n = (he / rms_e * wt_w)
        rms_r = torch.sqrt((hr * hr).mean(-1, keepdim=True) + eps)
        hr_n = (hr / rms_r * wt_w)
        se32 = se.float()
        pe_n = ((he_n.float() * se32).sum(-1)).cpu().numpy()
        pr_n = ((hr_n.float() * se32).sum(-1)).cpu().numpy()
        report['D1'][L] = {
            'ent_raw_med': float(np.median(pe)),
            'rd_raw_med': float(np.median(pr)),
            'ent_norm_med': float(np.median(pe_n)),
            'rd_norm_med': float(np.median(pr_n)),
            'ent_abs_med': float(np.median(np.abs(pe))),
            'rd_abs_med': float(np.median(np.abs(pr)))}
        log(f'D1 L{L}: ent|raw|med={report["D1"][L]["ent_abs_med"]:.4f} '
            f'rd|raw|med={report["D1"][L]["rd_abs_med"]:.4f} '
            f'ent|norm|med={report["D1"][L]["ent_norm_med"]:.4f} '
            f'rd|norm|med={report["D1"][L]["rd_norm_med"]:.4f}')

    # D2: mirror test using cached arm states
    def z_rows(states, wordsets, ks):
        import torch as T
        rows = T.from_numpy(np.ascontiguousarray(
            states.astype(np.float32))).cuda()
        Wt = T.from_numpy(np.ascontiguousarray(W32)).cuda()
        V = W32.shape[0]
        mu = np.load(os.path.join(RES, 'null_mu.npy')) if os.path.exists(
            os.path.join(RES, 'null_mu.npy')) else None
        zs = []
        U = []
        for s in range(0, rows.shape[0], 2048):
            hh = rows[s:s + 2048].double()
            rms = T.sqrt((hh * hh).mean(-1, keepdim=True) + eps)
            hh = (hh / rms * wt_w).float()
            U.append((hh @ Wt.t()).cpu().numpy().astype(np.float32))
        U = np.concatenate(U)
        for i in range(U.shape[0]):
            lg = U[i]
            po = np.mean([int((lg < lg[t]).sum()) for t in wordsets[i]]) / V
            zs.append(po)
        return np.array(zs)  # raw percentile (not z)

    a0 = np.load(os.path.join(RES, 'st38_A0.npy'))
    sw = np.load(os.path.join(RES, 'st38_swap-tok.npy'))
    in_ids = [wids[e] for e in ents]
    pair_ids = [wids[pair[e]] for e in ents]
    # raw percentile in own-entity vocab for A0, in pair vocab for swap
    p_a0_in = z_rows(a0, in_ids, None)
    p_a0_out = z_rows(a0, pair_ids, None)
    p_sw_in = z_rows(sw, in_ids, None)
    p_sw_out = z_rows(sw, pair_ids, None)
    # mirror: swap z_out(pair) vs A0 z_in ; swap z_in vs A0 z_out
    d1 = float(np.median(p_sw_out - p_a0_in))
    d2 = float(np.median(p_sw_in - p_a0_out))
    # paired mirror cos: correlation between per-row swap z_out and A0 z_in
    c1 = float(np.corrcoef(p_sw_out, p_a0_in)[0, 1])
    c2 = float(np.corrcoef(p_sw_in, p_a0_out)[0, 1])
    report['D2'] = {'med_swap_out_minus_a0_in': d1,
                    'med_swap_in_minus_a0_out': d2,
                    'corr_swap_out_vs_a0_in': c1,
                    'corr_swap_in_vs_a0_out': c2}
    log(f'D2 mirror: swap_out−A0_in med={d1:+.4f} corr={c1:.3f}; '
        f'swap_in−A0_out med={d2:+.4f} corr={c2:.3f}')
    json.dump(report, open(os.path.join(RES, 'report_posthoc.json'), 'w',
                           encoding='utf-8'), ensure_ascii=False, indent=1)
    log('posthoc DONE')


if __name__ == '__main__':
    main()
