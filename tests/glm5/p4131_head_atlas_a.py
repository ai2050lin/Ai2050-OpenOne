# P4131 头图谱 Stage A —— 1280 cells × 5 族选择性普查 (glm4-9b)
# PREREG: tests/glm5/result/p4131_head_atlas_a/PREREG_v1.md (门复制自 ATLAS_DESIGN_v1)
# F_cls 列 = P4086 冻结档案 z_attn.npy (零新采集); 新采集 F_sem/F_evt/F_syn_t/F_syn_n 320 句.
import sys, os, json, time, argparse
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'tests', 'glm5'),
                os.path.join(ROOT, 'tests', 'gpt5')]

import p4083_lextrack as P83          # noqa: E402 (rmsnorm/make_rand_dirs/load_norm_w)
import p4070_entitycirc as P70        # noqa: E402 (TOK_PATH)
import p4122_clozesteer as M22        # noqa: E402 (cloze 材料 + POS/NEG 词集)
import p4121_sempol as M21            # noqa: E402 (语义极性 80 句)
import p4129_dirfamily2 as M29        # noqa: E402 (时态/单复数材料 + 词集)

RES = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4131_head_atlas_a')
SEED = 4131
BATCH = 24
N_LAYERS = 40
HEADS = 32
HEAD_DIM = 128
N_RAND = 2000
Z_GATE = 2.0
BAND = (26, 34)          # G-A2 深带
N_NULL_HEADS = 200       # G-A3 随机方向伪头
TOP_FRAC = 0.05          # 集中度定义

FAMILIES = ['F_cls', 'F_sem', 'F_evt', 'F_syn_t', 'F_syn_n']


def log(msg):
    line = f'[{time.strftime("%H:%M:%S")}] {msg}'
    print(line, flush=True)
    with open(os.path.join(RES, 'run_log.txt'), 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def cos(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


# ---------------- 材料 ----------------

def build_all():
    """返回 dict fam -> dict(texts, y (+1/-1), probe_A, probe_B, src_finder)."""
    t_sem, y_sem = [], []
    for a, b in M21.SEMANTIC_PAIRS:
        t_sem.append(a)
        y_sem.append(1)
        t_sem.append(b)
        y_sem.append(-1)
    t_evt, fam_evt = M22.build_texts()
    t_t, fam_t = M29.build_tense()
    t_n, fam_n = M29.build_number()
    fams = {
        'F_sem': {'texts': t_sem, 'y': np.array(y_sem),
                  'A': M22.POS_WORDS, 'B': M22.NEG_WORDS},
        'F_evt': {'texts': t_evt, 'y': np.where(fam_evt == 0, 1, -1),
                  'A': M22.POS_WORDS, 'B': M22.NEG_WORDS},
        'F_syn_t': {'texts': t_t, 'y': np.where(fam_t == 0, 1, -1),
                    'A': M29.PAST_W, 'B': M29.FUT_W},
        'F_syn_n': {'texts': t_n, 'y': np.where(fam_n == 0, 1, -1),
                    'A': M29.SG_W, 'B': M29.PL_W},
    }
    return fams


# ---------------- G-A1 ----------------

def run_ga1(tok):
    sets = {
        'POS': M22.POS_WORDS, 'NEG': M22.NEG_WORDS,
        'PAST': M29.PAST_W, 'FUT': M29.FUT_W,
        'SG': M29.SG_W, 'PL': M29.PL_W,
    }
    for nm, ws in sets.items():
        for w in ws:
            ids = tok.encode(w, add_special_tokens=False)
            assert len(ids) == 1 and tok.decode(ids) == w, \
                f'G-A1 fail {nm}:{w} -> {ids} {tok.decode(ids)!r}'
    for suf in (M29.SUF_T, M29.SUF_N, M22.SUFFIX):
        assert len(tok.encode(suf, add_special_tokens=False)) >= 5
    # 后缀对齐断言 (逐族各自后缀; F_sem 无后缀跳过)
    fams0 = build_all()
    suf_of = {'F_syn_t': M29.SUF_T, 'F_syn_n': M29.SUF_N,
              'F_evt': M22.SUFFIX}
    for f, suf in suf_of.items():
        sid = tok.encode(suf, add_special_tokens=False)
        for t in fams0[f]['texts']:
            full = tok.encode(t, add_special_tokens=False)
            assert full[-len(sid):] == sid, f'suffix mismatch: {t[:40]}'
    log('G-A1 vocab decode-readback PASS (all 6 sets + suffixes)')


# ---------------- GPU 采集 ----------------

def gpu_capture(fams, tok):
    import torch
    from kv_bf_glm9 import Engine
    from p3962_d2_qwen14_cross import build_batch
    t = torch
    model = Engine()
    pad = model.tok.pad_token_id

    # 词集 id 并集 (readback-asserted order)
    union = []
    for f in fams:
        for w in fams[f]['A'] + fams[f]['B']:
            if w not in union:
                union.append(w)
    uid = t.tensor([tok.encode(w, add_special_tokens=False)[0]
                    for w in union], dtype=t.long, device='cuda')
    ua = {f: t.tensor([union.index(w) for w in fams[f]['A']],
                      dtype=t.long, device='cuda') for f in fams}
    ub = {f: t.tensor([union.index(w) for w in fams[f]['B']],
                      dtype=t.long, device='cuda') for f in fams}

    # 每族一行表 (拼接)
    rows, ys, fam_of = [], [], []
    for f in fams:
        for txt, y in zip(fams[f]['texts'], fams[f]['y']):
            rows.append(txt)
            ys.append(y)
            fam_of.append(f)
    ys = np.array(ys)
    n = len(rows)

    # 源位 token id (mass 谱; F_evt 无局部源定义 -> mass 归 Stage B)
    src_ids = {}
    for f in fams:
        ws = {'F_sem': None, 'F_evt': None,
              'F_syn_t': [' visited', ' will'],
              'F_syn_n': [' animal', ' animals']}[f]
        if ws is not None:
            src_ids[f] = set(tok.encode(w, add_special_tokens=False)[0]
                             for w in ws)

    # rand dirs (共享, 每 layer 重投影)
    R = P83.make_rand_dirs(N_RAND, SEED)
    w_np, eps = P83.load_norm_w()

    W32 = P70.load_lmhead()                                  # (V,4096) fp32
    Wt = t.from_numpy(np.ascontiguousarray(W32)).cuda().double()

    def small_logits(hh):
        """hh (R,4096) cuda float -> (R, |union|) logits, P83 recipe."""
        rms = t.sqrt((hh * hh).mean(-1, keepdim=True) + eps)
        hh = hh / rms * wt_w
        hh = hh / hh.norm(dim=1, keepdim=True).clamp(min=1e-12)
        return hh @ Wsm.T

    wt_w = t.from_numpy(np.ascontiguousarray(w_np)).cuda().double()
    Wsm = Wt.index_select(0, uid).double()          # (|union|, 4096)
    Rd = t.from_numpy(np.ascontiguousarray(R)).cuda().double()

    K = len(union)
    z_head = {f: np.zeros((N_LAYERS, HEADS), dtype=np.float32)
              for f in fams}
    mass_head = {f: np.zeros((N_LAYERS, HEADS), dtype=np.float32)
                 for f in fams}
    z_state = {f: np.zeros((N_LAYERS,), dtype=np.float32)
               for f in fams}
    states = np.zeros((N_LAYERS, n, 4096), dtype=np.float16)
    done = 0
    t0 = time.time()
    with t.no_grad():
        for st in range(0, n, BATCH):
            chunk = rows[st:st + BATCH]
            nn = len(chunk)
            ids_list = [tok.encode(s, add_special_tokens=False)
                        for s in chunk]
            ids, vb, pos, mask, width = build_batch(ids_list, pad, 'cuda')
            lp = width - 1
            assert bool(vb[:, lp].all()), 'tail col not content'
            yb = t.tensor(ys[st:st + nn], dtype=t.float64, device='cuda')
            # 源位 mask (F_sem: 末位; F_syn_*: 词集命中; F_evt: 跳过)
            src_mask = t.zeros((nn, width), dtype=t.bool, device='cuda')
            for i, idsl in enumerate(ids_list):
                f = fam_of[st + i]
                if f == 'F_sem':
                    src_mask[i, lp] = True
                elif f in src_ids:
                    for p, tid in enumerate(idsl):
                        if tid in src_ids[f]:
                            src_mask[i, width - len(idsl) + p] = True
                if src_mask[i].any() or f == 'F_evt':
                    pass
                else:
                    assert False, f'no src {chunk[i][:30]}'
            chance = src_mask.sum(1).float() / vb.sum(1).float()
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            # rand dirs 的 row-norm 只做一次 (方向唯一决定 z)
            Rn = Rd / Rd.norm(dim=1, keepdim=True)
            for b in range(N_LAYERS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    zh = z[:, lp, :, :].float()
                    Wo = layer.self_attn.o_proj.weight.float()
                    blocks = Wo.view(4096, HEADS, HEAD_DIM)
                    c = t.einsum('ohi,nhi->nho', blocks, zh)
                    pp = xb + layer.self_attn.o_proj(
                        z.reshape(nn, width, -1))
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    mo = layer.mlp.down_proj(hh)
                    xb = pp + mo
                    # manual probs at lp (mass 谱)
                    qh = q[:, :, lp, :].float()
                    kx = k.repeat_interleave(HEADS // k.shape[1], dim=1
                                             ).float()
                    sc = t.einsum('nhi,nhpi->nhp', qh, kx) / HEAD_DIM ** 0.5
                    keep = mask[:, 0, lp, :][:, None, :]
                    sc = sc.masked_fill(~keep, float('-inf'))
                    probs = t.softmax(sc, dim=-1)
                    m_h = (probs * src_mask[:, None, :].float()).sum(-1)
                    m_ratio = m_h / chance[:, None].clamp(min=1e-12)
                    # gap 机器 (rand null 同层同 recipe)
                    Rl = small_logits(Rn).float()               # (2000,K)
                    rows_c = c.reshape(nn * HEADS, 4096).double()
                    U = small_logits(rows_c).float()            # (nn*32,K)
                    st_row = small_logits(
                        xb[:, lp].double()).float()             # (nn,K)
                    for f in fams:
                        g = (U[:, ua[f]].mean(1) - U[:, ub[f]].mean(1))
                        g = g.reshape(nn, HEADS)          # (nn,32) 逐行
                        gs = (st_row[:, ua[f]].mean(1)
                              - st_row[:, ub[f]].mean(1))  # (nn,) 逐行
                        # v2 修正 (P4110 式批内错配): 每族只用本族行子集
                        sel = [i for i in range(nn)
                               if fam_of[st + i] == f]
                        if not sel:
                            continue
                        g_f = g[sel] * yb[sel][:, None]
                        gs_f = gs[sel] * yb[sel]
                        gR = (Rl[:, ua[f]].mean(1)
                              - Rl[:, ub[f]].mean(1))           # (2000,)
                        mu, sd = float(gR.mean()), float(gR.std()) + 1e-12
                        zr = ((g_f - mu) / sd).cpu().numpy()
                        z_head[f][b] = np.median(zr, axis=0)
                        z_state[f][b] = float(
                            np.median(((gs_f - mu) / sd).cpu().numpy()))
                        mr = m_ratio.cpu().numpy()              # (nn,32)
                        mass_head[f][b] = np.median(mr[sel], axis=0)
                    states[b, st:st + nn] = xb[:, lp].float().cpu(
                        ).numpy().astype(np.float16)
            done += nn
            log(f'packet {st // BATCH + 1}/{(n + BATCH - 1) // BATCH} '
                f'done={done}/{n} elapsed={time.time() - t0:.0f}s')
    model.close()
    return z_head, mass_head, z_state, states, ys, fam_of


def run_selftest():
    log('selftest begin (CPU)')
    rng = np.random.default_rng(SEED)
    # trap-C: o_proj 列块分解恒等 (P4086 同款)
    Wo = rng.standard_normal((4096, 4096))
    blocks = Wo.reshape(4096, HEADS, HEAD_DIM)
    zh = rng.standard_normal((7, HEADS, HEAD_DIM))
    full = (Wo @ zh.reshape(7, -1).T).T
    part = np.einsum('ohi,nhi->nho', blocks, zh)
    assert np.allclose(full, part.sum(axis=1), atol=1e-9)
    log('trap-C o_proj block identity PASS')
    # trap-G: label-aligned gap 机器符号语义
    # 构造 2 族词 x 伪 logits: 正类行 A 高, 负类行 B 高 -> y*g 恒正
    U = np.array([[5.0, 1.0], [1.0, 5.0], [5.0, 1.0], [1.0, 5.0]])
    y = np.array([1, -1, 1, -1])
    g = (U[:, [0]].mean(1) - U[:, [1]].mean(1)) * y
    assert (g > 0).all(), g
    log('trap-G label-aligned gap sign PASS')
    # trap-H: 集中度定义
    zmat = rng.standard_normal((100, 5))
    hit = zmat >= Z_GATE
    C = hit[:5].sum() / max(hit.sum(), 1)
    assert 0 <= C <= 1
    log('trap-H concentration PASS')
    # trap-I: 混族批次按族筛行回归 (v2 bug: 同探针异材料曾产生全同 z)
    # 族 A 行 A>B 相关 (y 对齐), 族 B 行反相关; 正确筛行后 zA>0、zB<0,
    # 不筛行则两族混算同值 (bug 形态).
    U = np.array([[5.0, 1.0], [1.0, 5.0], [1.0, 5.0], [5.0, 1.0]])
    y = np.array([1, -1, 1, -1])
    ua, ub = np.array([0]), np.array([1])
    g = (U[:, ua].mean(1) - U[:, ub].mean(1))
    selA, selB = [0, 1], [2, 3]
    zA = float((g[selA] * y[selA]).mean())
    zB = float((g[selB] * y[selB]).mean())
    pooled = float((g * y).mean())
    assert zA > 0 and zB < 0 and pooled == 0.0, \
        f'trap-I selection {zA}/{zB}/{pooled}'
    log('trap-I mixed-family row selection PASS')
    log('selftest ALL PASS')


def run_smoke():
    log('smoke begin (2 族 x 8 句结构 + F_cls 档案锚)')
    fams = build_all()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(P70.TOK_PATH),
                                        trust_remote_code=True)
    run_ga1(tok)
    sub = {f: dict(texts=list(fams[f]['texts'])[:8],
                   y=fams[f]['y'][:8], A=fams[f]['A'], B=fams[f]['B'])
           for f in ('F_sem', 'F_evt')}
    z_head, mass_head, z_state, states, ys, fam_of = _capture_sub(sub, tok)
    for f in ('F_sem', 'F_evt'):
        mx = float(np.abs(z_head[f]).max())
        log(f'smoke {f}: |z_head| max={mx:.2f} z_state band med='
            f'{float(np.median(z_state[f][BAND[0]:BAND[1] + 1])):.2f}')
        assert np.isfinite(z_head[f]).all()
    # F_cls 档案锚: z_attn 形状 + top cell 存在
    za = np.load(os.path.join(ROOT, 'tests', 'glm5', 'result',
                              'p4086_attnprobe', 'z_attn.npy'),
                 mmap_mode='r')
    assert za.shape == (360, N_LAYERS, HEADS)
    med_cls = np.median(np.asarray(za), axis=0)
    log(f'smoke F_cls archive: max med z='
        f'{float(med_cls.max()):.2f} (P4086 report 锚)')
    r86 = json.load(open(os.path.join(ROOT, 'tests', 'glm5', 'result',
                                      'p4086_attnprobe', 'report_main.json'),
                         encoding='utf-8'))
    top86 = r86['z_attn_med_top10'][0]['med_z']
    assert abs(float(med_cls.max()) - top86) < 0.05, 'F_cls archive anchor'
    log('smoke PASS')


def _capture_sub(fams_sub, tok):
    """smoke 通道: 只跑子集材料 (结构同 main)."""
    return gpu_capture(fams_sub, tok)


def run_main():
    log('main begin (320 sentences GPU, 5 族普查)')
    fams = build_all()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(P70.TOK_PATH),
                                        trust_remote_code=True)
    run_ga1(tok)
    z_head, mass_head, z_state, states, ys, fam_of = gpu_capture(
        fams, tok)
    for f in FAMILIES[1:]:
        np.save(os.path.join(RES, f'z_head_{f}.npy'), z_head[f])
        np.save(os.path.join(RES, f'mass_{f}.npy'), mass_head[f])
    np.save(os.path.join(RES, 'states_r1.npy'), states)
    # G-A2: 族锚存在
    ga2 = {}
    for f in FAMILIES[1:]:
        band_med = float(np.median(z_state[f][BAND[0]:BAND[1] + 1]))
        ga2[f] = bool(band_med >= Z_GATE)
        log(f'G-A2 {f}: band med z={band_med:.2f} pass={ga2[f]}')
    # F_cls 列 (档案)
    za = np.load(os.path.join(ROOT, 'tests', 'glm5', 'result',
                              'p4086_attnprobe', 'z_attn.npy'),
                 mmap_mode='r')
    med_cls = np.median(np.asarray(za), axis=0)          # (40,32)
    # 复用矩阵
    Z = np.zeros((N_LAYERS, HEADS, len(FAMILIES)), dtype=np.float32)
    Z[..., 0] = med_cls
    for i, f in enumerate(FAMILIES[1:]):
        Z[..., i + 1] = z_head[f]
    hit = Z >= Z_GATE
    R = hit.sum(axis=-1)                                  # (40,32)
    n_cand = int((R >= 1).sum())
    log(f'candidates (any z>=2.0): {n_cand}/1280; '
        f'R histogram: {[int((R == k).sum()) for k in range(6)]}')
    assert n_cand > 0, 'HEAD_ATLAS_EMPTY -> z>=1.5 rescan protocol'
    # G-A3: 集中度 vs 随机方向伪头 null
    def conc(H):
        """H (1280, 5) bool -> top-5% 头承载对份额."""
        hh = H.sum(axis=1)
        order = np.argsort(-hh)
        k = max(int(N_LAYERS * HEADS * TOP_FRAC), 1)
        return float(H[order[:k]].sum() / max(H.sum(), 1))
    C_real = conc(hit.reshape(-1, len(FAMILIES)))
    rng = np.random.default_rng(SEED + 1)
    C_null = []
    for _ in range(N_NULL_HEADS):
        Hn = rng.random((N_LAYERS * HEADS, len(FAMILIES))) < 0.08
        C_null.append(conc(Hn))
    q99 = float(np.quantile(C_null, 0.99))
    p_emp = float(np.mean(np.array(C_null) >= C_real))
    log(f'G-A3: C_real={C_real:.4f} null q99={q99:.4f} '
        f'p_emp={p_emp:.4f}')
    ga3_heavy = bool(C_real > q99)
    verdict = ('HEAVY_TAIL_CONFIRMED' if ga3_heavy else
               'ROUTING_FLAT' if C_real <= float(np.median(C_null))
               else 'INDETERMINATE')
    # top 候选清单
    flat = Z.reshape(-1, len(FAMILIES))
    order = np.argsort(-flat.max(axis=1))[:20]
    top_list = [{'L': int(i // HEADS), 'h': int(i % HEADS),
                 'z': [round(float(x), 2) for x in flat[i]],
                 'R': int(R.ravel()[i])} for i in order]
    report = {
        'meta': {'phase': 4131, 'model': 'glm4-9b', 'n_new': 320,
                 'families': FAMILIES, 'z_gate': Z_GATE,
                 'readout': 'r1=width-1, label-aligned gap, rand-null'},
        'G_A1': True,
        'G_A2': ga2,
        'G_A3': {'C_real': C_real, 'null_q99': q99, 'p_emp': p_emp,
                 'heavy_tail': ga3_heavy},
        'n_candidates': n_cand,
        'R_hist': [int((R == k).sum()) for k in range(6)],
        'top20': top_list,
        'verdict': verdict,
    }
    with open(os.path.join(RES, 'report_main.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    log(f'VERDICT: {verdict}')
    log(f'G-A2: {ga2}')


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
