# -*- coding: utf-8 -*-
"""P4418 SAE aux-loss: encoder-row-crowding hypothesis test.

Single-variable change vs P4409 C1: auxiliary reconstruction loss
(OpenAI TopK paper scheme). Everything else identical: width 16384,
k=64, batch 2048, seq 512, lr 3e-4, steps 16000, SEED 4409 (same data
order), per-step decoder column renorm, 8192-row held-out eval.
New metrics: encoder-row cosine (gate G_ENCCOS q95<0.45, calibrated
anchors in result/p4418_baseline_anchors.json), decoder-col cosine,
readout profile-overlap counts.

Honest notes (v1, prereg-freeze-time):
- C1 spec is width 16384 x 2560 (over-completeness 6.4x), k=64.
- Decoder-column parallel collapse was REFUTED by direct measurement
  (cos_mean 0.0007 vs D-segment 0.0012); crowding is on encoder rows.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
CORPUS_DIR = 'D:/AI2050/corpus'
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4418_PREREG_v1.md'), 'rb').read()).hexdigest()

WIDTH = 16384
K = 64
K_AUX = 64
LAMBDA_AUX = 1.0 / 8.0
BATCH = 2048
SEQ = 512
LR = 3e-4
STEPS = 16000
EVAL_ROWS = 8192
G_RECON = 0.85
G_DEAD = 0.10
G_ENCCOS_Q95 = 0.45
SEED = 4409
RES = os.path.join(HERE, 'result', 'p4418_sae_c1_aux')
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def row_cos_stats(W, seed, n_pairs=300000):
    """W: (n, d) rows. Returns cosine stats over random pairs."""
    Wn = W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-8)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, W.shape[0], n_pairs)
    j = rng.integers(0, W.shape[0], n_pairs)
    ok = i != j
    cos = (Wn[i[ok]] * Wn[j[ok]]).sum(1)
    return dict(mean=round(float(cos.mean()), 4),
                q95=round(float(np.quantile(cos, 0.95)), 4),
                q99=round(float(np.quantile(cos, 0.99)), 4),
                max=round(float(cos.max()), 4),
                frac_gt02=round(float((cos > 0.2).mean()), 6))


def col_cos_stats(W, seed, n_pairs=300000):
    """W: (d, width) columns."""
    Wn = W / np.maximum(np.linalg.norm(W, axis=0, keepdims=True), 1e-8)
    rng = np.random.default_rng(seed)
    i = rng.integers(0, W.shape[1], n_pairs)
    j = rng.integers(0, W.shape[1], n_pairs)
    ok = i != j
    cos = (Wn[:, i[ok]] * Wn[:, j[ok]]).sum(0)
    return dict(mean=round(float(cos.mean()), 4),
                q99=round(float(np.quantile(cos, 0.99)), 4),
                max=round(float(cos.max()), 4))


def selftest():
    import torch
    import torch.nn as nn
    torch.manual_seed(0)
    d, w, k, k_aux = 16, 32, 4, 4
    enc = nn.Linear(d, w, bias=True)
    dec = nn.Linear(w, d, bias=False)
    x = torch.randn(64, d)

    def full_step(lam):
        h = enc(x)
        topk = torch.topk(h, k=k, dim=-1)
        mask = torch.zeros_like(h)
        mask.scatter_(-1, topk.indices, 1.0)
        h_k = h * mask
        xh = dec(h_k)
        loss_main = ((x - xh) ** 2).sum(-1).mean()
        if lam == 0.0:
            return loss_main, h_k
        hin = h.clone()
        hin.scatter_(-1, topk.indices, float('-inf'))
        aux_top = torch.topk(hin, k=k_aux, dim=-1)
        aux_mask = torch.zeros_like(h)
        aux_mask.scatter_(-1, aux_top.indices, 1.0)
        h_aux = h * aux_mask
        xh_aux = dec(h_aux)
        loss_aux = ((xh.detach() - xh_aux) ** 2).sum(-1).mean()
        return loss_main + lam * loss_aux, h_k

    # st1: lambda=0 identical to P4409 loss path; aux selects only inactive
    l0, h_k0 = full_step(0.0)
    assert int((h_k0 != 0).sum(-1).unique().item()) == k
    l1, _ = full_step(1.0)
    assert torch.isfinite(l1) and l1 >= 0
    # st2: aux selection excludes top-k indices (per row)
    h = enc(x)
    topk = torch.topk(h, k=k, dim=-1)
    hin = h.clone()
    hin.scatter_(-1, topk.indices, float('-inf'))
    aux_idx = torch.topk(hin, k=k_aux, dim=-1).indices
    tk = topk.indices
    for r in range(h.shape[0]):
        assert not (set(tk[r].tolist()) & set(aux_idx[r].tolist())), r
    # and aux values are all finite (never picked a -inf slot)
    assert torch.isfinite(h.gather(-1, aux_idx)).all()
    # st3: aux gradient reaches inactive decoder columns
    dec.weight.grad = None
    l2, _ = full_step(1.0)
    l2.backward()
    # pick one aux column and confirm nonzero grad on its decoder column
    a0 = aux_idx[0, 0].item()
    g = dec.weight.grad[:, a0]
    assert g.abs().sum() > 0, 'aux loss gave no gradient to aux column'
    # st4: row/col cosine stats on synthetic correlated rows
    W = torch.randn(100, 16)
    W[10] = W[0] * 2            # duplicate direction
    s = row_cos_stats(W.numpy(), seed=1, n_pairs=20000)
    assert s['max'] > 0.99 and s['q95'] < s['max']
    s2 = col_cos_stats(W.t().numpy(), seed=1, n_pairs=20000)
    assert 0 <= s2['mean'] <= 1
    log('selftest PASS (4 items)')


def load_texts():
    import pandas as pd
    texts = []
    for i in (0, 1):
        f = os.path.join(CORPUS_DIR, f'wiki103_train_p{i}.parquet')
        df = pd.read_parquet(f)
        texts.extend(df[df.columns[0]].tolist())
    return texts


def smoke():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    mdir = os.path.join(ROOT, 'models', 'hf', 'qwen3-4b')
    tok = AutoTokenizer.from_pretrained(mdir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        mdir, local_files_only=True, device_map='cuda',
        torch_dtype=torch.bfloat16).eval()
    assert model.config.num_hidden_layers == 36 and \
        model.config.hidden_size == 2560
    got = {}
    h = model.model.layers[34].register_forward_hook(
        lambda m, i, o: got.__setitem__(
            'res', (o[0] if isinstance(o, tuple) else o).detach()))
    ids = tok('The quick brown fox.', return_tensors='pt').to('cuda')
    with torch.no_grad():
        model(**ids)
    h.remove()
    res = got['res']
    assert res.shape[-1] == 2560
    used = torch.cuda.memory_allocated() / 2 ** 30
    log(f'SMOKE PASS res{tuple(res.shape)} VRAM {used:.1f}GiB')


class Streamer:
    def __init__(self, model, tok, device, layer_idx):
        self.model, self.tok = model, tok
        self.device = device
        self.got = {}
        self.hook = model.model.layers[layer_idx].register_forward_hook(
            self._hook)
        self.buf, self.tbuf = [], []
        self.token_count = 0
        self.texts = []

    def _hook(self, m, i, o):
        out = o[0] if isinstance(o, tuple) else o
        self.got['res'] = out.detach()

    def fill(self, n_rows):
        import torch
        rng = np.random.default_rng(SEED + len(self.buf))
        while len(self.buf) < n_rows:
            txts = [self.texts[int(rng.integers(len(self.texts)))]
                    for _ in range(8)]
            ids = self.tok(txts, return_tensors='pt', padding=True,
                           truncation=True, max_length=SEQ).to(self.device)
            with torch.no_grad():
                self.model(**ids)
            res = self.got['res'].float().cpu().numpy()
            am = ids['attention_mask'].cpu().numpy().astype(bool)
            tids = ids['input_ids'].cpu().numpy()
            self.buf.extend(res[am])
            self.tbuf.extend(tids[am])
            self.token_count += int(am.sum())
        out = np.stack(self.buf[:n_rows])
        toks = np.array(self.tbuf[:n_rows])
        self.buf = self.buf[n_rows:]
        self.tbuf = self.tbuf[n_rows:]
        return out, toks


def main():
    import torch
    import torch.nn as nn
    from transformers import AutoModelForCausalLM, AutoTokenizer
    os.makedirs(RES, exist_ok=True)
    rng = np.random.default_rng(SEED)
    mdir = os.path.join(ROOT, 'models', 'hf', 'qwen3-4b')
    tok = AutoTokenizer.from_pretrained(mdir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        mdir, local_files_only=True, device_map='cuda',
        torch_dtype=torch.bfloat16).eval()
    assert model.config.num_hidden_layers == 36 and \
        model.config.hidden_size == 2560
    log(f'A1 config ok: 36L / 2560H / vocab {model.config.vocab_size}')

    texts = load_texts()
    texts = [t for t in texts if isinstance(t, str) and len(t) >= 64]
    log(f'corpus filtered rows: {len(texts)}')
    idx = rng.permutation(len(texts))
    n_ev = max(2000, int(0.05 * len(texts)))
    ev_texts = [texts[i] for i in idx[:n_ev]]
    tr_texts = [texts[i] for i in idx[n_ev:]]
    tr_chars = sum(len(t) for t in tr_texts)
    log(f'A4 corpus: {len(tr_texts)} train rows, {tr_chars/1e6:.0f}M chars')

    st = Streamer(model, tok, 'cuda', 34)
    st.texts = tr_texts

    d = 2560
    sae_enc = nn.Linear(d, WIDTH, bias=True).cuda()
    sae_dec = nn.Linear(WIDTH, d, bias=False).cuda()
    nn.init.kaiming_uniform_(sae_enc.weight, a=5 ** 0.5)
    with torch.no_grad():
        sae_dec.weight.copy_(sae_enc.weight.T)
        sae_dec.weight.div_(sae_dec.weight.norm(dim=0, keepdim=True))
    opt = torch.optim.Adam(
        list(sae_enc.parameters()) + list(sae_dec.parameters()), lr=LR)

    first, _ = st.fill(BATCH)
    mu = torch.tensor(first.mean(0), device='cuda')
    log(f'A2 first batch shape {first.shape} var {first.var():.2f}')

    def train_step():
        rows, _ = st.fill(BATCH)
        x = torch.tensor(rows, device='cuda', dtype=torch.float32) - mu
        h = sae_enc(x)
        topk = torch.topk(h, k=K, dim=-1)
        mask = torch.zeros_like(h)
        mask.scatter_(-1, topk.indices, 1.0)
        h_k = h * mask
        xh = sae_dec(h_k)
        loss_main = ((x - xh) ** 2).sum(-1).mean()
        # ---- single variable: auxiliary loss on inactive features ----
        hin = h.detach().clone()
        hin.scatter_(-1, topk.indices, float('-inf'))
        aux_idx = torch.topk(hin, k=K_AUX, dim=-1).indices   # detached
        aux_mask = torch.zeros_like(h)
        aux_mask.scatter_(-1, aux_idx, 1.0)
        h_aux = h * aux_mask                                  # grads flow
        xh_aux = sae_dec(h_aux)
        loss_aux = ((xh.detach() - xh_aux) ** 2).sum(-1).mean()
        loss = loss_main + LAMBDA_AUX * loss_aux
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            sae_dec.weight.div_(sae_dec.weight.norm(
                dim=0, keepdim=True).clamp(min=1e-8))
        return (float(loss_main.detach()), float(loss_aux.detach()), h_k)

    hist = []
    for step in range(STEPS):
        lm, la, h_k = train_step()
        if step % 500 == 0 or step == STEPS - 1:
            l0 = float((h_k != 0).float().sum(-1).mean())
            vram = torch.cuda.memory_allocated() / 2 ** 30
            log(f'step {step}/{STEPS} main={lm:.1f} aux={la:.1f} '
                f'L0={l0:.1f} tok={st.token_count/1e6:.1f}M '
                f'VRAM={vram:.1f}GiB')
            hist.append(dict(step=step, main=round(lm, 1), aux=round(la, 1),
                             l0=round(l0, 1)))
        if step in (3999, 7999, STEPS - 2):
            torch.save({'enc': sae_enc.state_dict(),
                        'dec': sae_dec.state_dict(), 'mu': mu.cpu()},
                       os.path.join(RES, f'ckpt_{step}.pt'))

    # ---- evaluation ----
    st.texts = ev_texts
    ev_rows, ev_toks = st.fill(EVAL_ROWS)
    x = torch.tensor(ev_rows, device='cuda', dtype=torch.float32) - mu
    with torch.no_grad():
        h = sae_enc(x)
        topk = torch.topk(h, k=K, dim=-1)
        mask = torch.zeros_like(h)
        mask.scatter_(-1, topk.indices, 1.0)
        h_k = h * mask
        xh = sae_dec(h_k)
        recon_var = float(1 - ((x - xh) ** 2).sum() /
                          ((x - x.mean(0)) ** 2).sum())
        active = (h_k != 0).any(0)
        dead = float((~active).float().mean())
        l0_eval = float((h_k != 0).float().sum(-1).mean())
        freq = (h_k != 0).float().sum(0)
        top_feats = torch.topk(freq, 8).indices.tolist()
        readout = {}
        for fi in top_feats:
            col = h_k[:, fi]
            top_rows = torch.topk(col, 8).indices.cpu().numpy()
            tids = ev_toks[top_rows].tolist()
            toks = [tok.decode([t]) if t != tok.pad_token_id else '<pad>'
                    for t in tids]
            readout[int(fi)] = dict(
                freq=int(freq[fi]), top_tokens=toks,
                top_token_ids=[int(t) for t in tids])
    log(f'EVAL: recon_var={recon_var:.4f} dead={dead:.4f} L0={l0_eval:.1f}')

    # ---- collapse metrics (frozen artifacts FIRST, then verdict) ----
    enc_w = sae_enc.weight.detach().cpu().numpy()
    dec_w = sae_dec.weight.detach().cpu().numpy()
    enc_cos = row_cos_stats(enc_w, seed=4418)
    dec_cos = col_cos_stats(dec_w, seed=4418)
    # readout token-profile overlap: pairwise identical positions among top8
    ids_list = [readout[f]['top_token_ids'] for f in readout]
    overlap = []
    for a in range(len(ids_list)):
        for b in range(a + 1, len(ids_list)):
            same = sum(1 for u, v in zip(ids_list[a], ids_list[b]) if u == v)
            overlap.append(same)
    raw = dict(recon_var=recon_var, dead=dead, l0=l0_eval,
               enc_cos=enc_cos, dec_cos=dec_cos,
               readout_overlap=overlap, readout=readout, hist=hist)
    torch.save({'enc': sae_enc.state_dict(), 'dec': sae_dec.state_dict(),
                'mu': mu.cpu()}, os.path.join(RES, 'sae_final.pt'))
    with open(os.path.join(RES, 'raw_eval.json'), 'w',
              encoding='utf-8') as f:
        json.dump(raw, f, indent=1, default=str)
    log('raw_eval.json + sae_final.pt saved (pre-verdict)')

    g_recon = bool(recon_var >= G_RECON)
    g_dead = bool(dead < G_DEAD)
    g_cos = bool(enc_cos['q95'] < G_ENCCOS_Q95)
    rd_ok = all(len(v['top_tokens']) == 8 and
                any(t.strip() for t in v['top_tokens'])
                for v in readout.values())
    base = 'PASS' if (g_recon and g_dead) else 'FAIL'
    verdict = f'SAE_C1_AUX_{base}_' + ('ENCCOS_LOW' if g_cos
                                       else 'ENCCOS_HIGH')
    report = dict(
        verdict=verdict, prereg_sha=PREREG_SHA,
        model='qwen3-4b', width=WIDTH, k=K, k_aux=K_AUX,
        lambda_aux=LAMBDA_AUX, steps=STEPS, seed=SEED,
        gates=dict(
            G_RECON=dict(passed=g_recon, value=round(recon_var, 4),
                         gate='>=0.85'),
            G_DEAD=dict(passed=g_dead, value=round(dead, 4), gate='<0.10'),
            G_ENCCOS=dict(passed=g_cos, value=enc_cos['q95'],
                          gate='<0.45',
                          anchor_fail=0.533, anchor_pass=0.372),
            G_L0=dict(value=round(l0_eval, 2), constructed=K),
            G_READOUT=dict(registered=True, feats=8, decode_ok=rd_ok,
                           pairwise_overlap_max=int(max(overlap)),
                           pairwise_overlap_mean=round(
                               float(np.mean(overlap)), 2))),
        anchors=dict(A1_config_ok=True,
                     A2_first_var=round(float(first.var()), 4),
                     A3_steps=STEPS,
                     A3_obs_millions=round(st.token_count / 1e6, 2),
                     A4_corpus_rows=len(tr_texts),
                     A4_corpus_mchars=round(tr_chars / 1e6, 1),
                     A5_readout_nonempty=bool(rd_ok),
                     enc_cos=enc_cos, dec_cos=dec_cos),
        train_hist=hist, readout=readout)
    with open(os.path.join(RES, 'report.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, indent=1, default=str)
    log(f'VERDICT = {verdict}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'smoke':
        smoke()
    else:
        main()
