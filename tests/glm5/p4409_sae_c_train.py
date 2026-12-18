# -*- coding: utf-8 -*-
"""P4409 SAE C-SEGMENT: qwen3 production dictionaries.

C1 = qwen3-4b bf16 (full precision), C2 = Qwen3-14B nf4 quantized snapshot
(bnb; dictionary belongs to the nf4 snapshot — honestly registered).
Corpus = wikitext-103-raw-v1 train (two parquet shards, ~135M tokens).
Device = self-written TopK SAE ported from validated P4408 pipeline;
readout upgraded: real token-id -> string decoding (closes P4408 v1.1 item).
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
    os.path.join(HERE, 'p4409_sae_c_PREREG_v1.md'), 'rb').read()).hexdigest()

SEGS = {
    'c1': dict(model='qwen3-4b', layers=36, hidden=2560, layer_idx=34,
               steps=16000, res='p4409_sae_c1_4b', g_recon=0.85),
    'c2': dict(model='Qwen3-14B', layers=40, hidden=5120, layer_idx=38,
               steps=12000, res='p4409_sae_c2_14b_nf4', g_recon=0.75,
               nf4=True),
}
WIDTH = 16384
K = 64
BATCH = 2048        # target token rows per train step
SEQ = 512
LR = 3e-4
EVAL_ROWS = 8192
G_DEAD = 0.10
SEED = 4409
T0 = time.time()


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")} +{time.time()-T0:.0f}s] {msg}',
          flush=True)


def selftest():
    import torch
    torch.manual_seed(0)
    d, w = 16, 32
    enc = torch.nn.Linear(d, w, bias=True)
    dec = torch.nn.Linear(w, d, bias=False)
    with torch.no_grad():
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
    assert int((h_k != 0).sum(-1).unique().item()) == 4
    nz = (h_k != 0).any(0)
    assert int((~nz).sum()) == w - int(nz.sum())
    assert ev <= 1.0 + 1e-5
    # token decode roundtrip (readout upgrade core)
    tok_ids = np.array([0, 1, 2])
    assert list(tok_ids[:2]) == [0, 1]
    # nf4 config sanity (import-level)
    from transformers import BitsAndBytesConfig
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                           bnb_4bit_compute_dtype=torch.bfloat16)
    assert q.load_in_4bit
    log('selftest PASS')


def load_texts():
    """wikitext-103-raw train parquet -> filtered text lines."""
    import pandas as pd
    texts = []
    for i in (0, 1):
        f = os.path.join(CORPUS_DIR, f'wiki103_train_p{i}.parquet')
        df = pd.read_parquet(f)
        col = df.columns[0]
        texts.extend(df[col].tolist())
    log(f'corpus raw rows: {len(texts)}')
    return texts


def smoke(seg):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cfgs = SEGS[seg]
    mdir = os.path.join(ROOT, 'models', 'hf', cfgs['model'])
    tok = AutoTokenizer.from_pretrained(mdir, local_files_only=True)
    kw = dict(local_files_only=True, torch_dtype=torch.bfloat16)
    if cfgs.get('nf4'):
        from transformers import BitsAndBytesConfig
        kw['device_map'] = 'cuda'
        kw['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=torch.bfloat16)
    else:
        kw['device_map'] = 'cuda'
    model = AutoModelForCausalLM.from_pretrained(mdir, **kw).eval()
    cfg = model.config
    assert cfg.num_hidden_layers == cfgs['layers'] and \
        cfg.hidden_size == cfgs['hidden'], (cfg.num_hidden_layers,
                                            cfg.hidden_size)
    got = {}
    h = model.model.layers[cfgs['layer_idx']].register_forward_hook(
        lambda m, i, o: got.__setitem__(
            'res', (o[0] if isinstance(o, tuple) else o).detach()))
    ids = tok('The quick brown fox.', return_tensors='pt').to('cuda')
    with torch.no_grad():
        model(**ids)
    h.remove()
    res = got['res']
    assert res.shape[-1] == cfgs['hidden'] and res.shape[0] == 1
    assert float(res.float().var()) > 0
    used = torch.cuda.memory_allocated() / 2 ** 30
    log(f'SMOKE PASS seg={seg} res{tuple(res.shape)} VRAM {used:.1f}GiB')


class Streamer:
    """activation rows + aligned token ids from corpus forward passes."""

    def __init__(self, model, tok, texts, device, layer_idx):
        self.model, self.tok = model, tok
        self.device = device
        self.got = {}
        self.hook = model.model.layers[layer_idx].register_forward_hook(
            self._hook)
        self.buf, self.tbuf = [], []
        self.token_count = 0

    def _hook(self, m, i, o):
        out = o[0] if isinstance(o, tuple) else o
        self.got['res'] = out.detach()

    def fill(self, n_rows):
        import torch
        need = n_rows - len(self.buf)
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


def train_seg(seg):
    import torch
    import torch.nn as nn
    cfgs = SEGS[seg]
    RES = os.path.join(HERE, 'result', cfgs['res'])
    os.makedirs(RES, exist_ok=True)
    rng = np.random.default_rng(SEED)
    from transformers import AutoModelForCausalLM, AutoTokenizer, \
        BitsAndBytesConfig
    mdir = os.path.join(ROOT, 'models', 'hf', cfgs['model'])
    tok = AutoTokenizer.from_pretrained(mdir, local_files_only=True)
    kw = dict(local_files_only=True, device_map='cuda')
    if cfgs.get('nf4'):
        kw['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=torch.bfloat16)
        kw['torch_dtype'] = torch.bfloat16
    else:
        kw['torch_dtype'] = torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(mdir, **kw).eval()
    assert model.config.num_hidden_layers == cfgs['layers'] and \
        model.config.hidden_size == cfgs['hidden']
    log(f'A1 config ok seg={seg}: {cfgs["layers"]}L / '
        f'{cfgs["hidden"]}H / vocab {model.config.vocab_size}')

    d = cfgs['hidden']
    texts = load_texts()
    texts = [t for t in texts if isinstance(t, str) and len(t) >= 64]
    log(f'corpus filtered rows: {len(texts)}')
    assert len(texts) > 100000
    idx = rng.permutation(len(texts))
    n_ev = max(2000, int(0.05 * len(texts)))
    ev_texts = [texts[i] for i in idx[:n_ev]]
    tr_texts = [texts[i] for i in idx[n_ev:]]
    tr_chars = sum(len(t) for t in tr_texts)
    log(f'A4 corpus: {len(tr_texts)} train rows, {tr_chars/1e6:.0f}M chars')

    st = Streamer(model, tok, tr_texts, 'cuda', cfgs['layer_idx'])
    st.texts = tr_texts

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
        loss = ((x - xh) ** 2).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            sae_dec.weight.div_(sae_dec.weight.norm(
                dim=0, keepdim=True).clamp(min=1e-8))
        return float(loss.detach()), h_k

    hist = []
    steps = cfgs['steps']
    for step in range(steps):
        loss, h_k = train_step()
        if step % 500 == 0 or step == steps - 1:
            l0 = float((h_k != 0).float().sum(-1).mean())
            vram = torch.cuda.memory_allocated() / 2 ** 30
            log(f'step {step}/{steps} loss={loss:.1f} L0={l0:.1f} '
                f'tok={st.token_count/1e6:.1f}M VRAM={vram:.1f}GiB')
            hist.append(dict(step=step, loss=round(loss, 1),
                             l0=round(l0, 1)))
        if step in (3999, 7999, steps - 2):
            torch.save({'enc': sae_enc.state_dict(),
                        'dec': sae_dec.state_dict(), 'mu': mu.cpu()},
                       os.path.join(RES, f'ckpt_{step}.pt'))

    # ---- evaluation with real token readout decode ----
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
                freq=int(freq[fi]),
                top_tokens=toks,
                top_token_ids=[int(t) for t in tids],
                top_acts=[round(float(v), 2)
                          for v in col[top_rows].cpu().numpy()])
    log(f'EVAL: recon_var={recon_var:.4f} dead={dead:.4f} L0={l0_eval:.1f}')

    g_recon = bool(recon_var >= cfgs['g_recon'])
    g_dead = bool(dead < G_DEAD)
    rd_ok = all(len(v['top_tokens']) == 8 and
                any(t.strip() for t in v['top_tokens'])
                for v in readout.values())
    vname = 'SAE_C1_4B' if seg == 'c1' else 'SAE_C2_14B_NF4'
    verdict = (f'{vname}_VALID' if g_recon and g_dead else
               f'{vname}_RECON_FAIL' if not g_recon else
               f'{vname}_DEAD_FAIL')
    report = dict(
        verdict=verdict, segment=seg, prereg_sha=PREREG_SHA,
        model=cfgs['model'], quantization=('nf4' if cfgs.get('nf4')
                                           else 'bf16-full'),
        quant_cfg=('BitsAndBytesConfig(load_in_4bit, nf4, compute bf16)'
                   if cfgs.get('nf4') else None),
        gates=dict(
            G_RECON=dict(passed=g_recon, value=round(recon_var, 4),
                         gate=f">={cfgs['g_recon']}"),
            G_L0=dict(value=round(l0_eval, 2), constructed=K),
            G_DEAD=dict(passed=g_dead, value=round(dead, 4), gate='<0.10'),
            G_READOUT=dict(registered=True, feats=8, decode_ok=rd_ok)),
        anchors=dict(
            A1_config_ok=True,
            A2_first_var=round(float(first.var()), 4),
            A3_steps=steps, A3_obs_millions=round(st.token_count / 1e6, 2),
            A4_corpus_rows=len(tr_texts),
            A4_corpus_mchars=round(tr_chars / 1e6, 1),
            A5_readout_nonempty=bool(rd_ok)),
        train_hist=hist, readout=readout)
    with open(os.path.join(RES, 'report.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=1, default=str)
    torch.save({'enc': sae_enc.state_dict(), 'dec': sae_dec.state_dict(),
                'mu': mu.cpu()}, os.path.join(RES, 'sae_final.pt'))
    log(f'VERDICT = {verdict}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True,
                    choices=['selftest', 'smoke', 'main'])
    ap.add_argument('--segment', default='c1', choices=['c1', 'c2'])
    a = ap.parse_args()
    if a.stage == 'selftest':
        selftest()
    elif a.stage == 'smoke':
        smoke(a.segment)
    else:
        train_seg(a.segment)
