# -*- coding: utf-8 -*-
"""P6u (3930): L32 specialist five-head knockout causality on B-line
material. Zero-ablation of heads before o_proj; prereg
P6U_HEAD_KO_PREREG_v1.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from kv_bf_glm9 import Engine                                    # noqa: E402
import p6k_gap_attention as p6k                                  # noqa: E402

OUT = Path('tests/gpt5/result/p6u_head_ko')
BATCH = 12
N_BLOCKS = 40
SPEC5 = [13, 4, 8, 26, 5]
TOP36 = [28, 30, 18, 19, 24]
RAND_SEEDS = (39301, 39302, 39303)
DLG_GATE = 0.01
CONFIRM_GATE = 0.02
OVERTURN_GATE = 0.05


def forward_ko(model, prompts, ko):
    """ko: dict block -> iterable of head indices to zero (pre-o_proj).
    Returns last-position logits (n, V)."""
    t = model.t
    n = len(prompts)
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    widths = [len(x) for x in enc]
    width = ((max(widths) + 7) // 8) * 8
    LG = []
    ko = {b: set(h) for b, h in ko.items()}
    with t.no_grad():
        for st in range(0, n, BATCH):
            chunk = list(range(st, min(st + BATCH, n)))
            nn = len(chunk)
            ids = t.full((nn, width), model.tok.pad_token_id,
                         dtype=t.long, device='cuda')
            vb = t.zeros((nn, width), dtype=t.bool, device='cuda')
            for i, x in enumerate([enc[i] for i in chunk]):
                ids[i, -len(x):] = t.tensor(x, device='cuda')
                vb[i, -len(x):] = True
            pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
            mask = vb[:, None, None, :] & t.ones(
                width, width, dtype=t.bool, device='cuda').tril()
            xb = model.decoder.embed_tokens(ids).cuda()
            ang = model.rope(xb, pos)
            H = model.heads
            hd = p6k.HEAD_DIM
            for b in range(N_BLOCKS):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    if b in ko:
                        z[:, :, sorted(ko[b])] = 0
                    z = z.reshape(nn, width, H * hd)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    xb = pp + layer.mlp.down_proj(hh)
            lg = model.model.lm_head(model.decoder.norm(xb))
            LG.append(lg[:, -1].detach().cpu().float().numpy())
            print(f'packet {st // BATCH + 1}/'
                  f'{(n + BATCH - 1) // BATCH}', flush=True)
    return np.concatenate(LG, 0)


def verdict_from(drop5, drop_r, drop36):
    if drop_r >= OVERTURN_GATE:
        return 'CONFOUNDED-NONSPECIFIC'
    if drop5 <= CONFIRM_GATE:
        return 'CONFIRM-ACCOMPANIED'
    if drop5 >= OVERTURN_GATE:
        return 'OVERTURN-P6N'
    return 'GRAY'


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = p6k.build_rows(smoke)
    model = Engine()
    try:
        ans_ids = {}
        for w in p6k.SUBJ:
            tid = model.tok.encode(w, add_special_tokens=False)
            assert len(tid) == 1, (w, tid)
            ans_ids[w] = int(tid[0])
        prompts = [r['prompt'] for r in rows]
        rng = np.random.default_rng(39300)
        arms = dict(NAT={}, )
        arms['KO32-5HEAD'] = {32: SPEC5}
        arms['KO36-TOP5'] = {36: TOP36}
        for s in RAND_SEEDS:
            arms[f'KO32-R{s}'] = {32: sorted(int(h) for h in rng.choice(
                [h for h in range(32) if h not in SPEC5], 5,
                replace=False))}
        if smoke:
            arms = {k: arms[k] for k in ('NAT', 'KO32-5HEAD')}
        res, LGS = {}, {}
        for name, ko in arms.items():
            LG = forward_ko(model, prompts, ko)
            LGS[name] = LG
            tab, wrongs = p6k.closed_acc(LG, rows, ans_ids)
            res[name] = tab
            print(f'{name} acc: {tab}', flush=True)
    finally:
        model.close()

    nat = LGS['NAT']
    dlog = {k: round(float(np.mean(np.abs(LGS[k] - nat))), 4)
            for k in LGS if k != 'NAT'}
    dead = [k for k, v in dlog.items() if v <= DLG_GATE]

    def max_drop(name):
        return max(res['NAT'][a] - res[name][a] for a in res['NAT'])

    drop5 = round(max_drop('KO32-5HEAD'), 4)
    drop36 = round(max_drop('KO36-TOP5'), 4) if 'KO36-TOP5' in res else None
    drop_r = round(max(max_drop(f'KO32-R{s}') for s in RAND_SEEDS), 4) \
        if 'KO32-R39301' in res else None
    v = 'SMOKE' if smoke else verdict_from(drop5, drop_r, drop36)
    body = dict(phase=3930, smoke=smoke, verdict=v,
                prereg='research/glm5/docs/P6U_HEAD_KO_PREREG_v1.md',
                arms={k: {str(b): sorted(h) for b, h in v_.items()}
                      for k, v_ in arms.items()},
                acc=res, dlogit=dlog, machinery_dead=dead,
                max_drop=dict(ko32_5head=drop5, ko36_top5=drop36,
                              ko32_rand5=drop_r))
    (OUT / ('smoke_report.json' if smoke else 'report.json')).write_text(
        json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'dlogit: {dlog} dead={dead}', flush=True)
    print(f'drops: 5head={drop5} 36top5={drop36} rand5={drop_r}',
          flush=True)
    print(f'VERDICT: {v}', flush=True)
    return body


def selftest():
    rng = np.random.default_rng(39300)
    pool = [h for h in range(32) if h not in SPEC5]
    for s in RAND_SEEDS:
        arms = [int(h) for h in rng.choice(pool, 5, replace=False)]
        assert len(arms) == 5 and len(set(arms)) == 5
        assert not set(arms) & set(SPEC5)
    assert SPEC5 == [13, 4, 8, 26, 5] and TOP36 == [28, 30, 18, 19, 24]
    assert verdict_from(0.0, 0.01, 0.0) == 'CONFIRM-ACCOMPANIED'
    assert verdict_from(0.06, 0.01, 0.0) == 'OVERTURN-P6N'
    assert verdict_from(0.01, 0.06, 0.0) == 'CONFOUNDED-NONSPECIFIC'
    assert verdict_from(0.03, 0.01, 0.0) == 'GRAY'
    rows = p6k.build_rows(True)
    assert len(rows) == 40, len(rows)
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
