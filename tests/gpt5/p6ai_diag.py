# -*- coding: utf-8 -*-
"""Diagnostic for P6ai exact_resid=0.724: where does g.dh diverge from
dlogit? Checks (40-row smoke material):
  A) f(hf_KO)-f(hf_NAT) vs captured LG diff  (hf capture validity)
  B) g.(hf_KO-hf_NAT) vs sum of per-block scalars (scalar capture validity)
  C) LG diff vs g.dh  (norm Jacobian nonlinearity size)
"""
import sys

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from kv_bf_glm9 import Engine                                    # noqa: E402
import p6k_gap_attention as p6k                                  # noqa: E402
import p6u_head_ko as p6u                                        # noqa: E402
import p6ai_boost_pathway as P                                   # noqa: E402


def rmsnorm_logit(x, gamma, Wrow, eps):
    r = np.sqrt(np.mean(x * x) + eps)
    return float(Wrow @ (x * gamma / r))


def main():
    rows = p6k.build_rows(True)
    prompts = [r['prompt'] for r in rows]
    n = len(rows)
    model = Engine()
    try:
        tok = model.tok
        ans_ids = {w: int(tok.encode(w, add_special_tokens=False)[0])
                   for w in p6k.SUBJ}
        ans_tok = np.array([ans_ids[r['ans']] for r in rows])
        cfg = model.model.config
        eps = float(getattr(cfg, 'rms_norm_eps', 1e-5))
        gamma = model.decoder.norm.weight.detach().float().cpu().numpy() \
            .astype(np.float64)
        WU = model.model.lm_head.weight.detach().float().cpu().numpy() \
            .astype(np.float64)
        Wrows = WU[ans_tok]
        nat = P.forward_capture(model, prompts, {})
        g = np.stack([P.rmsnorm_grad(nat['hf'][i], gamma, Wrows[i], eps)
                      for i in range(n)])
        import torch
        g_t = torch.tensor(g, dtype=torch.float32, device='cuda')
        ko = forward = P.forward_capture(model, prompts, {32: P.SPEC5},
                                         g_t=g_t)
        lg_nat = nat['LG'][np.arange(n), ans_tok]
        lg_ko = ko['LG'][np.arange(n), ans_tok]
        dlogit = lg_ko - lg_nat
        # A) recompute logits from captured hf
        f_nat = np.array([rmsnorm_logit(nat['hf'][i], gamma, Wrows[i],
                                        eps) for i in range(n)])
        f_ko = np.array([rmsnorm_logit(ko['hf'][i], gamma, Wrows[i],
                                       eps) for i in range(n)])
        print('A: max|f(hf)-LG| nat', float(np.abs(f_nat - lg_nat).max()),
              ' ko', float(np.abs(f_ko - lg_ko).max()))
        print('A: dlogit(hf) mean', float(np.mean(f_ko - f_nat)),
              ' dlogit(LG) mean', float(np.mean(dlogit)))
        # B) g.dh from hf vs block-scalar sum
        dh = ko['hf'] - nat['hf']
        gdh = np.sum(g * dh, 1)
        blksum = ((ko['ca'] + ko['cm']) - (nat2ca := nat['ca']) -
                  (nat2cm := nat['cm'])).sum(1) \
            if False else \
            (ko['ca'] - nat['ca'] + ko['cm'] - nat['cm']).sum(1)
        print('B: mean g.dh', float(np.mean(gdh)),
              ' mean blksum', float(np.mean(blksum)),
              ' mean|gdh-blksum|', float(np.mean(np.abs(gdh - blksum))))
        # C) sizes
        print('C: mean dlogit(LG)', float(np.mean(dlogit)),
              ' mean g.dh', float(np.mean(gdh)),
              ' corr', float(np.corrcoef(dlogit, gdh)[0, 1]))
        print('C: mean|dlogit|', float(np.mean(np.abs(dlogit))),
              ' mean|g.dh|', float(np.mean(np.abs(gdh))))
        # per-head output norms at ans pos (NAT)
        with model.block(32) as layer:
            Wo = layer.self_attn.o_proj.weight.detach().float(
                ).cpu().numpy().astype(np.float64)
        Z = nat['Z32'].astype(np.float64)
        hn = []
        for h in P.SPEC5:
            u = Z[:, h, :] @ Wo[:, h * P.HD:(h + 1) * P.HD].T
            hn.append(float(np.mean(np.linalg.norm(u, axis=1))))
        print('head output norms (SPEC5):', [round(x, 2) for x in hn])
        print('hf norms: nat', float(np.mean(np.linalg.norm(
            nat['hf'], axis=1))), ' dh norm',
            float(np.mean(np.linalg.norm(dh, axis=1))))
    finally:
        model.close()


if __name__ == '__main__':
    main()
