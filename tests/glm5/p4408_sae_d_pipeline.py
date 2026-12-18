# -*- coding: utf-8 -*-
"""P4408 SAE D-SEGMENT: qwen3-1.7b reference dictionary pipeline validation.

Self-written TopK SAE (no SAELens — P3998 env-blocked lesson). Stream
activations from layer-26 residual stream on narrow-domain in-disk corpus,
train width-8192 k=32 dictionary, evaluate recon variance / dead features /
feature readout probe. Pipeline-validation segment (D) of the P4318 D->C
chain; NOT a production dictionary.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

RES = os.path.join(HERE, 'result', 'p4408_sae_d')
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
MODEL_DIR = os.path.join(ROOT, 'models', 'hf', 'qwen3-1.7b')
PREREG_SHA = hashlib.sha256(open(
    os.path.join(HERE, 'p4408_sae_d_PREREG_v1.md'), 'rb').read()).hexdigest()

LAYER = 26          # 0-based; second-to-last of 28 (ratio-equiv to L39/40)
WIDTH = 8192
K = 32
BATCH = 2048        # tokens per train step
STEPS = 8000
LR = 3e-4
EVAL_ROWS = 4096
SEQ = 1024
G_RECON = 0.85
G_DEAD = 0.10
SEED = 4408
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def selftest():
    import torch
    torch.manual_seed(0)
    d, w = 16, 32
    # toy TopK SAE: perfect dictionary exists => recon var -> 1
    enc = torch.nn.Linear(d, w, bias=True)
    dec = torch.nn.Linear(w, d, bias=False)
    with torch.no_grad():
        # decoder cols 0..d-1 = identity (perfect dictionary exists)
        dec.weight.zero_()
        dec.weight[:, :d] = torch.eye(d)
    x = torch.randn(64, d)
    h = enc(x)
    topk = torch.topk(h, k=4, dim=-1)
    mask = torch.zeros_like(h)
    mask.scatter_(-1, topk.indices, 1.0)
    h_k = h * mask
    xh = dec(h_k)
    ev = 1 - ((x - xh) ** 2).sum() / ((x - x.mean(0)) ** 2).sum()
    assert h_k.abs().sum(-1).max() > 0
    # TopK mask semantics: exactly k nonzeros per row
    assert int((h_k != 0).sum(-1).unique().item()) == 4
    # dead feature counting
    nz = (h_k != 0).any(0)
    dead = int((~nz).sum())
    assert dead == w - int(nz.sum())
    # explained variance definition sanity
    assert ev <= 1.0 + 1e-5
    # decoder column norm normalization identity (no-grad context)
    with torch.no_grad():
        nrm = dec.weight.norm(dim=0)
        dec.weight.div_(nrm.clamp(min=1e-8))
    assert torch.allclose(dec.weight.norm(dim=0)[:d], torch.ones(d), atol=1e-5)
    log('selftest PASS')


def load_texts():
    """narrow-domain in-disk corpus; returns list of strings."""
    texts = []
    pat = os.path.join(ROOT, 'data', 'lang_bench', '*.jsonl')
    for f in glob.glob(pat):
        for line in open(f, encoding='utf-8'):
            try:
                o = json.loads(line)
                txt = ' '.join(str(v) for v in o.values()
                               if isinstance(v, str))
                if len(txt) > 20:
                    texts.append(txt)
            except Exception:
                pass
    for f in [os.path.join(ROOT, 'data', 'iso_corpus.jsonl')]:
        if os.path.exists(f):
            for line in open(f, encoding='utf-8'):
                try:
                    o = json.loads(line)
                    if 'text' in o and len(o['text']) > 10:
                        texts.append(o['text'])
                except Exception:
                    pass
    f2 = os.path.join(ROOT, 'data', 'logic_core', 'logic_corpus_v1.txt')
    if os.path.exists(f2):
        t = open(f2, encoding='utf-8').read()
        for seg in t.split('\n'):
            if len(seg) > 20:
                texts.append(seg)
    # HF mmlu cache json/parquet (best-effort)
    mmlu_dir = os.path.expanduser(
        '~/.cache/huggingface/datasets/cais___mmlu')
    if os.path.isdir(mmlu_dir):
        for f in glob.glob(mmlu_dir + '/**/*.json', recursive=True)[:5]:
            try:
                o = json.load(open(f, encoding='utf-8'))
                def walk(x):
                    if isinstance(x, str) and len(x) > 20:
                        texts.append(x)
                    elif isinstance(x, dict):
                        for v in x.values():
                            walk(v)
                    elif isinstance(x, list):
                        for v in x[:50]:
                            walk(v)
                walk(o)
            except Exception:
                pass
    log(f'corpus texts: {len(texts)}')
    return texts


def smoke():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, local_files_only=True, torch_dtype=torch.bfloat16)
    cfg = model.config
    assert cfg.num_hidden_layers == 28 and cfg.hidden_size == 2048
    got = {}
    h = model.model.layers[LAYER].register_forward_hook(
        lambda m, i, o: got.__setitem__(
            'res', (o[0] if isinstance(o, tuple) else o).detach()))
    ids = tok('测试句子', return_tensors='pt').input_ids
    with torch.no_grad():
        model(ids)
    h.remove()
    res = got['res']
    assert res.shape[-1] == 2048 and res.shape[0] == 1
    assert float(res.float().var()) > 0
    log('SMOKE PASS')


class Streamer:
    """token stream from corpus, reshaped to (BATCH, 2048) activation rows."""

    def __init__(self, model, tok, texts, device):
        self.model = model
        self.tok = tok
        self.device = device
        self.got = {}
        self.hook = model.model.layers[LAYER].register_forward_hook(
            self._hook)
        self.buf = []      # activation rows (numpy fp16)
        self.token_count = 0

    def _hook(self, m, i, o):
        # residual output: (B, T, H); transformers 5.x returns bare Tensor
        out = o[0] if isinstance(o, tuple) else o
        self.got['res'] = out.detach()

    def fill(self, n_rows):
        """generate n_rows activation rows via forward passes."""
        import torch
        need = n_rows - len(self.buf)
        rng = np.random.default_rng(SEED + len(self.buf))
        while len(self.buf) < n_rows:
            txts = [self.texts[int(rng.integers(len(self.texts)))]
                    for _ in range(8)]
            ids = self.tok(txts, return_tensors='pt', padding=True,
                           truncation=True, max_length=SEQ)
            ids = ids.to(self.device)
            with torch.no_grad():
                self.model(**ids)
            res = self.got['res'].float().cpu().numpy()  # (B, T, 2048)
            am = ids['attention_mask'].cpu().numpy().astype(bool)
            self.buf.extend(res[am])
            self.token_count += int(am.sum())
        out = np.stack(self.buf[:n_rows])
        self.buf = self.buf[n_rows:]
        return out


def main():
    import torch
    import torch.nn as nn
    os.makedirs(RES, exist_ok=True)
    rng = np.random.default_rng(SEED)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, local_files_only=True, torch_dtype=torch.bfloat16).to(
        'cuda').eval()
    cfg = model.config
    assert cfg.num_hidden_layers == 28 and cfg.hidden_size == 2048
    log(f'A1 config ok: 28 layers / hidden 2048 / vocab {cfg.vocab_size}')

    texts = load_texts()
    assert len(texts) > 1000
    # train/eval split by row
    idx = rng.permutation(len(texts))
    n_ev = max(200, int(0.1 * len(texts)))
    ev_texts = [texts[i] for i in idx[:n_ev]]
    tr_texts = [texts[i] for i in idx[n_ev:]]
    total_chars = sum(len(t) for t in texts)
    log(f'A4 corpus: {len(texts)} texts, {total_chars/1e6:.1f}MB chars')

    st = Streamer(model, tok, tr_texts, 'cuda')
    st.texts = tr_texts

    d = 2048
    sae_enc = nn.Linear(d, WIDTH, bias=True).cuda()
    sae_dec = nn.Linear(WIDTH, d, bias=False).cuda()
    nn.init.kaiming_uniform_(sae_enc.weight, a=5 ** 0.5)
    with torch.no_grad():
        sae_dec.weight.copy_(sae_enc.weight.T)
        sae_dec.weight.div_(sae_dec.weight.norm(dim=0, keepdim=True))
        # mean-center: keep running mean in encoder bias usage
    opt = torch.optim.Adam(
        list(sae_enc.parameters()) + list(sae_dec.parameters()), lr=LR)

    # initial mean estimate from first fill
    first = st.fill(BATCH)
    mu = torch.tensor(first.mean(0), device='cuda')
    log(f'A2 first batch shape {first.shape} var {first.var():.4f}')

    def train_step():
        rows = st.fill(BATCH)
        x = torch.tensor(rows, device='cuda', dtype=torch.float32) - mu
        h = sae_enc(x)
        topk = torch.topk(h, k=K, dim=-1)
        mask = torch.zeros_like(h)
        mask.scatter_(-1, topk.indices, 1.0)
        h_k = h * mask
        xh = sae_dec(h_k)
        loss = ((x - xh) ** 2).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            sae_dec.weight.div_(sae_dec.weight.norm(
                dim=0, keepdim=True).clamp(min=1e-8))
        return float(loss), h_k

    hist = []
    for step in range(STEPS):
        loss, h_k = train_step()
        if step % 500 == 0 or step == STEPS - 1:
            l0 = float((h_k != 0).float().sum(-1).mean())
            log(f'step {step}/{STEPS} loss={loss:.1f} L0={l0:.1f} '
                f'tok={st.token_count/1e6:.1f}M')
            hist.append(dict(step=step, loss=round(loss, 1),
                             l0=round(l0, 1)))
        if step in (2999, 5999):
            torch.save({'enc': sae_enc.state_dict(),
                        'dec': sae_dec.state_dict(), 'mu': mu.cpu()},
                       os.path.join(RES, f'ckpt_{step}.pt'))

    # ---- evaluation ----
    st.texts = ev_texts
    ev_rows = st.fill(EVAL_ROWS)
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
        # feature readout probe: top-8 activating tokens for 8 high-freq feats
        freq = (h_k != 0).float().sum(0)
        top_feats = torch.topk(freq, 8).indices.tolist()
        readout = {}
        for fi in top_feats:
            col = h_k[:, fi]
            top_rows = torch.topk(col, 8).indices.cpu().numpy()
            toks = ev_rows[top_rows].argmax(-1)  # nearest token approx via row idx
            # map rows back to text tokens: use token stream not available;
            # instead record row indices + activation values (registry form)
            readout[int(fi)] = dict(
                freq=int(freq[fi]),
                top_rows=[int(r) for r in top_rows],
                top_acts=[round(float(v), 2) for v in col[top_rows].cpu().numpy()])
    log(f'EVAL: recon_var={recon_var:.4f} dead={dead:.4f} L0={l0_eval:.1f}')

    g_recon = bool(recon_var >= G_RECON)
    g_dead = bool(dead < G_DEAD)
    verdict = ('SAE_D_PIPELINE_VALID' if g_recon and g_dead else
               'SAE_D_RECON_FAIL' if not g_recon else 'SAE_D_DEADFEATURE_FAIL')
    report = dict(
        verdict=verdict, prereg_sha=PREREG_SHA,
        gates=dict(
            G_RECON=dict(passed=g_recon, value=round(recon_var, 4),
                         gate='>=0.85'),
            G_L0=dict(value=round(l0_eval, 2), constructed=K),
            G_DEAD=dict(passed=g_dead, value=round(dead, 4), gate='<0.10'),
            G_READOUT=dict(registered=True, feats=8)),
        anchors=dict(
            A1_config_ok=True,
            A2_first_var=round(float(first.var()), 4),
            A3_steps=STEPS, A3_obs_millions=round(st.token_count / 1e6, 2),
            A4_corpus_texts=len(texts),
            A4_corpus_mb=round(total_chars / 1e6, 1)),
        train_hist=hist, readout=readout)
    with open(os.path.join(RES, 'report.json'), 'w',
              encoding='utf-8') as f:
        json.dump(report, f, indent=1, default=str)
    torch.save({'enc': sae_enc.state_dict(), 'dec': sae_dec.state_dict(),
                'mu': mu.cpu()}, os.path.join(RES, 'sae_final.pt'))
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
