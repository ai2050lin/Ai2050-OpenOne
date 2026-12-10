# -*- coding: utf-8 -*-
"""P3f (Phase 3847): Qwen3-14B cross-architecture triangle (family 3/3).

E3 port to Qwen3-14B (RMSNorm, no beta, hidden 5120, 40 layers):
  E1  RMS gain counterfactual decomposition (P3a analyse_arm verbatim, EPS=qwen 1e-6)
  E2  gamma intervention (directed lambda / shuffle x5 / zoom)
  GEO cross-model geometry profile: P3c uncentered centroid NN LOO + P3e centered
      axis analysis (DC-artefact correction applied).
Materials: C21 archive 256 rows (GLM tokenised) decoded to text, re-encoded with
the Qwen tokenizer (decode->encode roundtrip asserted).
Prereg: COLOUR_P3F_QWEN14_TRIANGLE_PREREG_v1.md
"""
import json
import gc
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5'), str(REPO)]

from c022_bounded_bf16_reader import bounded_engine  # noqa: E402
from shared.dist_protocol.mechanism_trace import GpuLease  # noqa: E402
from unaided_colour_p3c_glm9_procrustes import (  # noqa: E402
    COLORS, centroids, procrustes_R, ortho_err, loo_aligned_acc, nn_centroid_acc)
from unaided_colour_p3e_glm9_inaxis import axis_analysis, nulls as axis_nulls, subspace  # noqa: E402

GLM_TOK_DIR = REPO / 'models/hf/glm4-9b-chat-hf'
COLORS = 'black blue brown gray green orange pink purple red white yellow'.split()
ARCHIVE = REPO / 'tests/gpt5/result/unaided_colour_c21_glm9_zhconflict_v1'
OUT = REPO / 'tests/gpt5/result/unaided_colour_p3f_qwen14_triangle'
ARMS = ('base', 'conflict-ask-en')
EPS = 1e-6                     # Qwen3 rms_norm_eps
WIDTH_PAD = 8
BATCH = 12
SMOKE_N = 12
MID_LAYER = 20
N_LAYERS = 40
LAMBDA = (0.5, 1.0, 2.0)
SHUF_SEEDS = (101, 202, 303, 404, 505)
SEED = 2026120905


# ---------- Qwen3-14B streaming engine (mirrors kv_bf_glm9 interface) ----------

FOLDER = REPO / 'models/hf/Qwen3-14B'
RESIDENT = int(5.5 * 2**30)
HEAD_DIM = 128


def f32(x):
    return x.detach().cpu().float().numpy().copy()


def json_index(folder):
    import json
    return json.loads((folder / 'model.safetensors.index.json').read_text(encoding='utf-8'))['weight_map']


class Qwen14Engine:
    """Layer-streaming Qwen3-14B bf16 engine. Interface subset used here:
    t, tok, decoder.embed_tokens, block(i), rope(x,position), qkv(l,x,ang),
    attention(l,q,k,v,mask), mlp_hidden(l,h), logits(h), close().
    Qwen3: pre-norm, separate q/k/v projections, per-head q_norm/k_norm RMSNorm,
    untied lm_head, hidden 5120."""

    def __init__(self):
        import torch
        from safetensors import safe_open
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding, apply_rotary_pos_emb

        self.t = torch
        self.rotate = apply_rotary_pos_emb
        self.sdpa = sdpa_attention_forward
        self.folder = FOLDER
        cfg = AutoConfig.from_pretrained(self.folder, local_files_only=True)
        assert type(cfg).__name__ == 'Qwen3Config'
        assert cfg.hidden_size == 5120 and cfg.num_hidden_layers == N_LAYERS
        assert cfg.num_attention_heads == 40 and cfg.num_key_value_heads == 8
        assert cfg.rms_norm_eps == EPS and not cfg.tie_word_embeddings
        with torch.device('meta'):
            self.model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16, attn_implementation='sdpa').eval()
        assert type(self.model).__name__ == 'Qwen3ForCausalLM'
        self.tok = AutoTokenizer.from_pretrained(self.folder, local_files_only=True)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model.generation_config = GenerationConfig.from_pretrained(self.folder, local_files_only=True)
        self.index = json_index(self.folder)
        self.open_tensor_file = safe_open
        self.decoder = self.model.model
        self.rope = Qwen3RotaryEmbedding(config=cfg, device='cpu').cuda()
        self.decoder.rotary_emb = self.rope
        self.layers = list(self.decoder.layers)
        self.heads = cfg.num_attention_heads
        self.groups = cfg.num_attention_heads // cfg.num_key_value_heads
        self.width = cfg.hidden_size
        self.bytes = 0
        for name in ('model.embed_tokens', 'model.norm', 'lm_head'):
            mod = self.model.get_submodule(name)
            src = self.weight(name + '.weight')
            mod.load_state_dict({'weight': src}, assign=True, strict=True)
            self.bytes += src.numel() * 2
        self.keep = set()
        for i in range(len(self.layers)):
            cost = sum(p.numel() * 2 for p in self.layers[i].parameters())
            if self.bytes + cost > RESIDENT:
                break
            self.load(i)
            self.keep.add(i)
            self.bytes += cost

    def weight(self, n):
        with self.open_tensor_file(self.folder / self.index[n], framework='pt', device='cpu') as tensors:
            x = tensors.get_tensor(n)
            assert x.dtype == self.t.bfloat16
            return x.to('cuda')

    def load(self, i):
        block = self.layers[i]
        by_file = {}
        for name in block.state_dict():
            fullname = f'model.layers.{i}.' + name
            by_file.setdefault(self.index[fullname], []).append((name, fullname))
        state = {}
        for filename, names in by_file.items():
            with self.open_tensor_file(self.folder / filename, framework='pt', device='cpu') as data:
                for name, full in names:
                    x = data.get_tensor(full)
                    assert x.dtype == self.t.bfloat16
                    state[name] = x.to('cuda')
        block.load_state_dict(state, assign=True, strict=True)

    @contextmanager
    def block(self, i):
        if i not in self.keep:
            self.load(i)
        try:
            yield self.layers[i]
        finally:
            if i not in self.keep:
                self.layers[i].to_empty(device='meta')

    def close(self):
        del self.layers, self.decoder, self.model, self.rope
        gc.collect()
        self.t.cuda.empty_cache()

    def qkv(self, l, x, angles):
        t = self.t
        v = l.input_layernorm(x)
        s = (*v.shape[:-1], -1, HEAD_DIM)
        m = l.self_attn
        q = m.q_norm(m.q_proj(v).view(s)).transpose(1, 2)
        k = m.k_norm(m.k_proj(v).view(s)).transpose(1, 2)
        val = m.v_proj(v).view(s).transpose(1, 2)
        q, k = self.rotate(q, k, *angles)
        return q, k, val

    def logits(self, h):
        return self.model.lm_head(self.decoder.norm(h))

    def attention(self, l, q, k, v, mask):
        return self.sdpa(l.self_attn, q, k, v, mask, scaling=HEAD_DIM**-.5, dropout=0.)[0]

    def mlp_hidden(self, l, h):
        return self.t.nn.functional.silu(l.mlp.gate_proj(h)) * l.mlp.up_proj(h)


# ---------- material: GLM-tokenised ids -> text -> Qwen ids ----------

def load_material():
    qs = [json.loads(l) for l in open(ARCHIVE / 'questions.jsonl', encoding='utf-8')]
    cr = {x['case_id']: x for x in (json.loads(l) for l in open(ARCHIVE / 'case_results.jsonl', encoding='utf-8'))}
    proto = json.load(open(ARCHIVE / 'protocol.json', encoding='utf-8'))
    choices = proto['analysis']['selection']['choices']
    assert len(choices) == 22, len(choices)
    rows = []
    for q in qs:
        if q['group'] not in ARMS:
            continue
        c = cr[q['case_id']]
        assert c['group'] == q['group']
        rows.append(dict(q, arm=q['group'], taught=c['taught'], anchor_winner=c['winner']))
    assert len(rows) == 256, len(rows)
    return rows, choices


def reencode_material(rows, qwen_tok):
    """GLM ids -> text (GLM tokenizer, CPU only) -> Qwen ids. Roundtrip asserted."""
    from transformers import AutoTokenizer
    glm_tok = AutoTokenizer.from_pretrained(GLM_TOK_DIR, local_files_only=True, trust_remote_code=True)
    out = []
    for r in rows:
        text = glm_tok.decode(r['input_ids'], skip_special_tokens=True)
        ids = qwen_tok.encode(text, add_special_tokens=False)
        # roundtrip gate: Qwen ids -> Qwen text must reproduce the material text
        back = qwen_tok.decode(ids, skip_special_tokens=True)
        if back != text:
            raise AssertionError(f'roundtrip mismatch: {r["case_id"]}')
        out.append(dict(r, qwen_ids=ids))
    assert all(len(r['qwen_ids']) > 4 for r in out)
    return out


# ---------- forward (two layers) ----------

def forward_two_layers(model, rows):
    """Right-padded causal forward; emission-site (last block, pre-final-norm)
    and MID_LAYER hidden, fp32 cpu + order."""
    t = model.t
    Hm, Hl, order = [], [], []
    width = max(len(r['qwen_ids']) for r in rows) + WIDTH_PAD
    for st in range(0, len(rows), BATCH):
        chunk = rows[st:st + BATCH]
        n = len(chunk)
        padded = chunk + [chunk[-1]] * (BATCH - n)
        ids = t.full((BATCH, width), model.tok.pad_token_id, dtype=t.long, device='cuda')
        vb = t.zeros((BATCH, width), dtype=t.bool, device='cuda')
        for i, q in enumerate(padded):
            m = len(q['qwen_ids'])
            ids[i, -m:] = t.tensor(q['qwen_ids'], device='cuda')
            vb[i, -m:] = True
        pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
        mask = vb[:, None, None, :] & t.ones(width, width, dtype=t.bool, device='cuda').tril()
        x0 = model.decoder.embed_tokens(ids)
        ang = model.rope(x0.cuda(), pos)
        xb = x0.cuda()
        for b in range(N_LAYERS):
            with model.block(b) as layer:
                q, k, v = model.qkv(layer, xb, ang)
                z = model.attention(layer, q, k, v, mask).reshape_as(xb)
                p = xb + layer.self_attn.o_proj(z)
                h = layer.post_attention_layernorm(p)
                hh = model.mlp_hidden(layer, h)
                xb = p + layer.mlp.down_proj(hh)
            if b == MID_LAYER:
                Hm.append(xb[:n, -1].float().cpu().numpy())
        Hl.append(xb[:n, -1].float().cpu().numpy())
        order += [c['case_id'] for c in chunk]
        print(f'packet {st // BATCH + 1}/{(len(rows) + BATCH - 1) // BATCH} done', flush=True)
    return np.concatenate(Hm, 0), np.concatenate(Hl, 0), order


# ---------- E1 decomposition (P3a verbatim, EPS=qwen) ----------

def rmsnorm_gpu(model, h, gamma_w):
    t = model.t
    xh = h * t.rsqrt(h.pow(2).mean(-1, keepdim=True) + EPS)
    return model.model.lm_head(xh * gamma_w).float()


def gamma_semantics_probe(model):
    t = model.t
    g = t.as_tensor(t.zeros(8, model.width, device='cuda').normal_().float() * 2 + 4, device='cuda').to(t.bfloat16)
    out_mod = model.decoder.norm(g).float()
    w = model.decoder.norm.weight
    out_w = (g * t.rsqrt(g.pow(2).mean(-1, keepdim=True) + EPS) * w).float()
    out_1pw = (g * t.rsqrt(g.pow(2).mean(-1, keepdim=True) + EPS) * (1 + w)).float()
    mis_w = float((out_mod - out_w).abs().max())
    mis_1pw = float((out_mod - out_1pw).abs().max())
    assert mis_w < 0.1 and mis_w < mis_1pw / 10, (mis_w, mis_1pw)
    return ('w', mis_w) if mis_w <= mis_1pw else ('1+w', mis_1pw)


def analyse_arm(model, H, rows, choices, gamma_eff_np, WU_np, tok_ids):
    t = model.t
    taught_col = {c: i for i, c in enumerate(COLORS)}
    ta_id = np.array([tok_ids[taught_col[r['taught']]] for r in rows])
    conf_id = np.array([tok_ids[taught_col[COLORS[(COLORS.index(r['taught']) + 5) % 11]]] for r in rows])
    lg = rmsnorm_gpu(model, t.as_tensor(t.as_tensor(H, device='cuda').to(t.bfloat16), device='cuda'),
                     t.as_tensor(gamma_eff_np, device='cuda').to(t.bfloat16)).cpu().numpy()
    gap = lg[np.arange(len(rows)), ta_id] - lg[np.arange(len(rows)), conf_id]
    dW = WU_np[ta_id] - WU_np[conf_id]
    rms = np.sqrt((H ** 2).mean(-1, keepdims=True) + EPS)
    gamma_d = gamma_eff_np[None, :]
    M = ((H * gamma_d) * dW).sum(-1, keepdims=True)
    ident_rel = float(np.abs(gap[:, None] - M / rms).max() / max(1e-9, np.abs(gap).max()))
    rho_rmsfix = float(spearmanr(gap, (M / rms.mean()).ravel()).statistic)
    rho_Mfix = float(spearmanr(gap, (M.mean() / rms).ravel()).statistic)
    c = (H * gamma_d) * dW / rms
    rho_d = np.array([spearmanr(c[:, d], gap).statistic if np.std(c[:, d]) > 0 else 0.0
                      for d in range(H.shape[1])])
    rho_d = np.nan_to_num(rho_d)
    absr = np.abs(rho_d)
    cap20 = float(absr[np.argsort(absr)[-20:]].sum() / absr.sum())
    cap50 = float(absr[np.argsort(absr)[-50:]].sum() / absr.sum())
    half = len(rows) // 2
    top_h1 = set(np.argsort(absr[:half])[-20:].tolist())
    top_h2 = set(np.argsort(absr[half:])[-20:].tolist())
    jac = len(top_h1 & top_h2) / max(1, len(top_h1 | top_h2))
    return dict(gap=gap, lg=lg, ta_id=ta_id, conf_id=conf_id,
                rho_rmsfix=rho_rmsfix, rho_Mfix=rho_Mfix, ident_rel=ident_rel,
                cap20=cap20, cap50=cap50, split_jaccard=jac,
                top20_dims=[int(i) for i in np.argsort(absr)[-20:][::-1]],
                gamma_top=np.argsort(gamma_eff_np)[-10:][::-1].tolist())


def winner_cols(lg, choices):
    S = np.stack([np.logaddexp.reduce(lg[:, ids], axis=-1) for ids in choices], axis=-1)
    return S.argmax(-1), S


def verdict_from(rho_rmsfix_a, rho_rmsfix_b, rho_Mfix_a, rho_Mfix_b, dacc_dir, shuf_p95):
    carry = (rho_rmsfix_a >= 0.85 and rho_rmsfix_b >= 0.85 and rho_Mfix_a < 0.50 and rho_Mfix_b < 0.50)
    amp = (rho_rmsfix_a < 0.60 and rho_rmsfix_b < 0.60)
    controlled = dacc_dir > shuf_p95
    if carry and controlled:
        return 'GAIN-CARRIES-CONTROLLED'
    if carry:
        return 'GAIN-CARRIES-UNCONTROLLED'
    if amp:
        return 'RMS-CARRIES'
    return 'MIXED'


def report(vname):
    if vname == 'GAIN-CARRIES-CONTROLLED':
        return ('GAIN-CARRIES-CONTROLLED（E3）：gain 载体主载且定向 Δacc 超 shuffle p95——三架构三角闭合，'
                '定向在 Qwen3-14B 上可控（与 GLM/pythia 不同，须复验）。')
    if vname == 'GAIN-CARRIES-UNCONTROLLED':
        return ('GAIN-CARRIES-UNCONTROLLED（E3）：gain 载体主载但定向 Δacc 不超 shuffle p95——'
                '「margin 可动行为不可控」第四实例，E3 三角闭合（家族 3/3）。')
    if vname == 'RMS-CARRIES':
        return ('RMS-CARRIES（E1）：rms 幅值项主载——Qwen3 架构特异，与 GLM/pythia 的 gain 主载不同。')
    return 'MIXED（D16）：成分归属未达任一预注册分支，剖面如实并列。'


def selftest():
    rows, choices = load_material()
    assert len(rows) == 256
    print('SELFTEST-1 material 256 ok; arms:', {a: sum(1 for r in rows if r['arm'] == a) for a in ARMS})
    # decode roundtrip on a subsample
    from transformers import AutoTokenizer
    glm_tok = AutoTokenizer.from_pretrained(GLM_TOK_DIR, local_files_only=True, trust_remote_code=True)
    for r in rows[:8]:
        text = glm_tok.decode(r['input_ids'], skip_special_tokens=True)
        assert isinstance(text, str) and len(text) > 5, (r['case_id'], text)
    print('SELFTEST-2 glm decode ok (subsample 8)')
    # synthetic attribution branches (P3a verbatim)
    rng = np.random.default_rng(7)
    n = 200
    sig = rng.normal(size=n)
    M = sig * 2 + rng.normal(0, .1, n)
    rms = 3 + 0.05 * rng.normal(size=n)
    gap = (M / rms).ravel()
    r_rf = spearmanr(gap, (M / rms.mean()).ravel()).statistic
    r_Mf = spearmanr(gap, (M.mean() / rms).ravel()).statistic
    assert r_rf > 0.95 and r_Mf < 0.5, (r_rf, r_Mf)
    M2 = 2.0 + 0.05 * rng.normal(size=n)
    rms2 = 3 + 1.5 * sig
    gap2 = (M2 / rms2).ravel()
    r2_rf = spearmanr(gap2, (M2 / rms2.mean()).ravel()).statistic
    r2_Mf = spearmanr(gap2, (M2.mean() / rms2).ravel()).statistic
    assert r2_rf < 0.6 and r2_Mf > 0.9, (r2_rf, r2_Mf)
    print(f'SELFTEST-3 attribution ok (carrier rf={r_rf:.3f}/Mf={r_Mf:.3f}; amp rf={r2_rf:.3f})')
    # directed monotone
    d = 64
    hv = rng.normal(size=(n, d)); dwv = rng.normal(size=d)
    gmv = rng.normal(size=d)
    def margin_of(gv):
        return ((hv * gv[None, :]) @ dwv / np.sqrt((hv ** 2).mean(-1))).mean()
    grad = (hv * dwv[None, :] / np.sqrt((hv ** 2).mean(-1))[:, None]).mean(0)
    m0 = margin_of(gmv)
    slopes = [margin_of(gmv + lam * grad) - m0 for lam in (0.5, 1.0, 2.0)]
    assert slopes[0] < slopes[1] < slopes[2] and all(s > 0 for s in slopes), slopes
    print(f'SELFTEST-4 directed monotone ok: {[round(s, 4) for s in slopes]}')
    # geometry machinery on synthetic (P3c + P3e reuse)
    k, dd = 11, 64
    cents = rng.normal(0, 1, (k, dd)) * 4
    Xa = np.concatenate([cents[c] + rng.normal(0, .05, (10, dd)) for c in range(k)])
    ya = np.repeat(np.arange(k), 10)
    Qe = np.linalg.qr(rng.normal(size=(dd, dd)))[0]
    Xb = np.concatenate([(cents[c] + rng.normal(0, .05, (10, dd))) @ Qe.T for c in range(k)])
    yb = ya.copy()
    # joint subspace projection (samples, not centroids, for LOO)
    Cc = centroids(Xa, ya, list(range(k)))
    Cd = centroids(Xb, yb, list(range(k)))
    _, sc_, Vt_ = np.linalg.svd(np.concatenate([Cc, Cd], axis=0), full_matrices=False)
    P_ = Vt_[:int((sc_ > sc_.max() * 1e-10).sum())]
    Xa_p, Xb_p = Xa @ P_.T, Xb @ P_.T
    Ca_p, Cb_p = Cc @ P_.T, Cd @ P_.T
    R = procrustes_R(Ca_p, Cb_p)
    assert ortho_err(R) < 1e-8
    loo = loo_aligned_acc(Xa_p, ya, Cb_p, list(range(k)))
    assert loo == 1.0, loo
    ax = axis_analysis(Ca_p, Cb_p, center=True)
    assert isinstance(ax['axis_angle'], float)
    print(f'SELFTEST-5 geometry ok (loo={loo}, angle={ax["axis_angle"]})')
    # verdict branches
    for args in [(.9, .9, .2, .2, .5, .1), (.9, .9, .2, .2, .05, .1),
                 (.3, .3, .9, .9, .05, .1), (.5, .5, .5, .5, .05, .1)]:
        assert isinstance(report(verdict_from(*args)), str)
    print('SELFTEST-6 verdict branches ok')
    print('P3F-SELFTEST-OK')


def run(model, rows, choices, smoke=False):
    t = model.t
    tech = {}
    rows = reencode_material(rows, model.tok)
    tok_ids = [model.tok.encode(' ' + c, add_special_tokens=False)[-1] for c in COLORS]
    assert len(set(tok_ids)) == 11, tok_ids
    sem, mis_sem = gamma_semantics_probe(model)
    tech['gamma_semantics'] = sem
    tech['gamma_semantics_mis'] = mis_sem
    gamma0_eff = model.decoder.norm.weight if sem == 'w' else 1 + model.decoder.norm.weight
    Hm_by_arm, H_by_arm = {}, {}
    for arm in ARMS:
        sub = [r for r in rows if r['arm'] == arm]
        if smoke:
            sub = sub[:SMOKE_N]
        Hm, H, order = forward_two_layers(model, sub)
        assert order == [r['case_id'] for r in sub]
        H_by_arm[arm] = H
        Hm_by_arm[arm] = Hm
        for r, o in zip(sub, order):
            r['_ord'] = o
    # identity gate
    h0 = t.as_tensor(H_by_arm['base'][:4], device='cuda').to(t.bfloat16)
    tech['rmsnorm_identity_mis'] = float((model.logits(h0).float() - rmsnorm_gpu(model, h0, gamma0_eff)).abs().max())
    # identity gate: bf16 ulp floor measured 0.1875 on Qwen 5120-dim logits scale
    # (1-2 ulp; semantics is independently hard-gated by gamma_semantics_probe)
    assert tech['rmsnorm_identity_mis'] < 0.25, tech['rmsnorm_identity_mis']
    WU_np = model.model.lm_head.weight.float().cpu().numpy()
    gamma_eff_np = gamma0_eff.float().cpu().numpy()
    # E1 decomposition
    res = {}
    for arm in ARMS:
        sub = [r for r in rows if r['arm'] == arm][:len(H_by_arm[arm])]
        res[arm] = analyse_arm(model, H_by_arm[arm], sub, choices, gamma_eff_np, WU_np, tok_ids)
    # behaviour profile (Qwen's own; no GLM-anchor gate — cross-model behaviour differs)
    classes = COLORS if not smoke else sorted({r['taught'] for a in ARMS for r in [x for x in rows if x['arm'] == a][:len(H_by_arm[a])]})
    beh = {}
    for arm in ARMS:
        sub = [r for r in rows if r['arm'] == arm][:len(H_by_arm[arm])]
        wc, _ = winner_cols(res[arm]['lg'], choices)
        ok = np.array([COLORS[w] == r['taught'] if w < 11 else COLORS[w - 11] == r['taught'] for r, w in zip(sub, wc)])
        beh[arm] = dict(correct=round(float(ok.mean()), 4),
                        en_frac=round(float((wc >= 11).mean()), 4), n=len(sub))
    # ---- E2 interventions (P3a verbatim) ----
    h_all_np = np.concatenate([H_by_arm[a] for a in ARMS], 0)
    rows_all = [r for a in ARMS for r in [x for x in rows if x['arm'] == a][:len(H_by_arm[a])]]
    ta_vec = np.array([COLORS.index(r['taught']) for r in rows_all])
    cf_vec = np.array([(COLORS.index(r['taught']) + 5) % 11 for r in rows_all])
    ta_tok = np.array([tok_ids[i] for i in ta_vec])
    cf_tok = np.array([tok_ids[i] for i in cf_vec])
    h_all = t.as_tensor(h_all_np, device='cuda').to(t.bfloat16)
    def margins(lg):
        L = lg.cpu().numpy()
        return L[np.arange(len(rows_all)), ta_tok] - L[np.arange(len(rows_all)), cf_tok]
    def acc22(lg):
        wc, _ = winner_cols(lg.cpu().numpy(), choices)
        ok = np.array([(w < 11 and COLORS[w] == COLORS[tv]) or (w >= 11 and COLORS[w - 11] == COLORS[tv])
                       for w, tv in zip(wc, ta_vec)])
        return float(ok.mean()), ok
    base_lg = rmsnorm_gpu(model, h_all, gamma0_eff)
    m0 = margins(base_lg)
    a0, ok0 = acc22(base_lg)
    dW_all = WU_np[ta_tok] - WU_np[cf_tok]
    rms_all = np.sqrt((h_all_np ** 2).mean(-1, keepdims=True) + EPS)
    dir_vec = ((h_all_np * dW_all / rms_all).mean(0))
    nv = float(np.linalg.norm(dir_vec))
    dir_vec = dir_vec / max(nv, 1e-12) * float(np.linalg.norm(gamma_eff_np))
    dir_t = t.as_tensor(dir_vec, device='cuda').to(t.bfloat16)
    rng = np.random.default_rng(SEED)
    inter = dict(directed={}, shuffle=[], zoom={})
    for lam in LAMBDA:
        gv = gamma0_eff + lam * dir_t
        lg = rmsnorm_gpu(model, h_all, gv)
        m = margins(lg)
        a, ok = acc22(lg)
        inter['directed'][str(lam)] = dict(dmargin_mean=float((m - m0).mean()),
                                           dacc=float(a - a0),
                                           dmargin_frac_pos=float((m - m0 > 0).mean()))
    for sd in SHUF_SEEDS:
        perm = rng.permutation(gamma0_eff.shape[0])
        w_sh = gamma0_eff[perm] if sem == 'w' else (1 + model.decoder.norm.weight[perm])
        lg = rmsnorm_gpu(model, h_all, w_sh)
        m = margins(lg)
        a, _ = acc22(lg)
        inter['shuffle'].append(dict(seed=sd, dmargin_mean=float((m - m0).mean()), dacc=float(a - a0)))
    for z in (0.9, 1.1):
        lg = rmsnorm_gpu(model, h_all, gamma0_eff * z)
        a_z, _ = acc22(lg)
        m = margins(lg)
        inter['zoom'][str(z)] = dict(dmargin_mean=float((m - m0).mean()), dacc=float(a_z - a0))
    shuf_p95 = float(np.max([x['dacc'] for x in inter['shuffle']]))
    best_dir = max(inter['directed'].values(), key=lambda x: x['dacc'])
    # ---- geometry (GEO profile) ----
    geo = {}
    for ln, store in (('L39', H_by_arm), ('L20', Hm_by_arm)):
        Xa, Xb = store['base'], store['conflict-ask-en']
        ya = np.array([r['taught'] for r in rows if r['arm'] == 'base'][:len(Xa)])
        yb = np.array([r['taught'] for r in rows if r['arm'] == 'conflict-ask-en'][:len(Xb)])
        # joint centroid subspace projection (P3c convention: LOO on samples)
        Cc, Cd = centroids(Xa, ya, classes), centroids(Xb, yb, classes)
        _, sc_, Vt_ = np.linalg.svd(np.concatenate([Cc, Cd], axis=0), full_matrices=False)
        P_ = Vt_[:int((sc_ > sc_.max() * 1e-10).sum())]
        Xa_p, Xb_p = Xa @ P_.T, Xb @ P_.T
        Ca_p, Cb_p = Cc @ P_.T, Cd @ P_.T
        assert np.abs(Ca_p - centroids(Xa_p, ya, classes)).max() < 1e-5
        R = procrustes_R(Ca_p, Cb_p)
        pre_a, _ = nn_centroid_acc(Xa_p, ya, Cb_p, classes)
        loo_a = loo_aligned_acc(Xa_p, ya, Cb_p, classes)
        pre_b, _ = nn_centroid_acc(Xb_p, yb, Ca_p, classes)
        loo_b = loo_aligned_acc(Xb_p, yb, Ca_p, classes)
        ax = axis_analysis(Ca_p, Cb_p, center=True)
        axn = axis_nulls(Ca_p, Cb_p, 20 if smoke else 200, SEED + (0 if ln == 'L39' else 1))
        geo[ln] = dict(pre=dict(a2b=round(pre_a, 4), b2a=round(pre_b, 4)),
                       loo=dict(a2b=round(loo_a, 4), b2a=round(loo_b, 4)),
                       axis=ax, axis_nulls=axn, subspace_dim=int(P_.shape[0]))
        print(f'GEO {ln}: pre={pre_a:.4f}/{pre_b:.4f} loo={loo_a:.4f}/{loo_b:.4f} '
              f'axis_angle={ax["axis_angle"]} rho={ax["rho_order"]}', flush=True)
    return dict(res=res, tech=tech, inter=inter, base=dict(acc=a0, margin_mean=float(m0.mean())),
                shuffle_p95=shuf_p95, best_directed=best_dir, n_rows=len(rows_all),
                sem=sem, ok0=ok0, beh=beh, geo=geo, classes=classes)


def main(smoke=False):
    import torch as t
    rows, choices = load_material()
    assert t.cuda.is_available() and t.cuda.is_bf16_supported()
    with GpuLease(), t.inference_mode():
        model = bounded_engine(Qwen14Engine)()
        try:
            out = run(model, rows, choices, smoke=smoke)
        finally:
            model.close()
    a, b = out['res']['base'], out['res']['conflict-ask-en']
    vname = verdict_from(a['rho_rmsfix'], b['rho_rmsfix'], a['rho_Mfix'], b['rho_Mfix'],
                         out['best_directed']['dacc'], out['shuffle_p95'])
    vmsg = report(vname)
    eclass = {'GAIN-CARRIES-CONTROLLED': 'E3', 'GAIN-CARRIES-UNCONTROLLED': 'E3',
              'RMS-CARRIES': 'E1', 'MIXED': 'D16'}[vname]
    ver = dict(verdict=vname, e_class=eclass, msg=vmsg, smoke=smoke, n_rows=out['n_rows'],
               gamma_semantics=out['sem'], tech=out['tech'],
               E1=dict(base={k: a[k] for k in ('rho_rmsfix', 'rho_Mfix', 'ident_rel', 'cap20', 'cap50', 'split_jaccard')},
                       conflict_ask_en={k: b[k] for k in ('rho_rmsfix', 'rho_Mfix', 'ident_rel', 'cap20', 'cap50', 'split_jaccard')}),
               E2=dict(directed=out['inter']['directed'], shuffle=out['inter']['shuffle'],
                       zoom=out['inter']['zoom'], shuffle_p95=out['shuffle_p95'],
                       best_directed=out['best_directed'], base_acc=out['base']['acc']),
               behavior=out['beh'], geometry=out['geo'],
               cross_model=dict(p3a_glm9='GAIN-CARRIES-UNCONTROLLED (rho_rmsfix 0.999, cap50 3.7%, dacc -0.04)',
                                p2i_pythia='gain carries 0.73', p2m_pythia='directed<shuffle-p95'),
               prereg='COLOUR_P3F_QWEN14_TRIANGLE_PREREG_v1.md',
               next_step='E3 三角=家族 3/3；判决后更新「定向不可控」计数与理论综合')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'report.json').write_text(json.dumps(ver, ensure_ascii=False, indent=1, default=str), encoding='utf-8')
    print('P3F-VERDICT:', vname, flush=True)
    print(vmsg, flush=True)
    print('p3f done ->', OUT / 'report.json', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'main'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(smoke=True)
    else:
        main()
