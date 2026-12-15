# -*- coding: utf-8 -*-
"""P4237 Q1_BINDPARAM_KEYSIDE — glm9 W_K/W_V 参数级键侧归因（GPU）。

词位级（P5ae KEY-SIDE-CARRIER）→ 参数级：单层单通路，asked span 的
k_proj(旋转前)/v_proj 输出在选定 kv 头上替换为同 row placebo span 的对应输出。
三级漏斗：Stage1 层×通路全扫(40x2, n=64) → Stage2 头级+确认(n=198) →
Stage3 dim 级+归因互证。

PREREG: result/p4237_q1_bindparam/PREREG_v1.md
"""
import gc
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REPO = HERE.parent.parent
sys.path[:0] = [str(REPO / 'tests' / 'gpt5'), str(REPO / 'tests' / 'glm5')]

import unaided_colour_p5c_glm9_attn_face as P5C  # noqa: E402
import unaided_colour_p5o_glm9_avoiddissect as P5O  # noqa: E402
from unaided_colour_p3i_glm9_hrank_collect import gen_material_v2  # noqa: E402
from kv_bf_glm9 import Engine, HEAD_DIM  # noqa: E402

OUT = REPO / 'tests/glm5/result/p4237_q1_bindparam'
N_BLOCKS = 40
MEAS_BLOCKS = (2, 4, 6, 8)
N_KV = 2
BATCH = P5C.BATCH  # 12，与 P5ae 一致
PLACEBO_OF = {'color': 'ground_size', 'size': 'ground_color',
              'texture': 'ground_color'}
NAT_FLIP_GATE = 0.8
ATTN_MOVE_GATE = 1e-4
FLIP_GATE = 0.10          # Δflip 显著门（PREREG Stage1/2）
GOLD_GATE = 1.0           # |Δgold| nat 共现证据
SHUFFLE_SEED = 20261215
N_S1 = 64
N_S2 = 198


def log(msg):
    print(msg, flush=True)


# ---------------- 材料与 span ----------------

def build_rows():
    rows = [r for r in gen_material_v2() if r['ask'] in P5C.SINGLE_ASKS]
    tok = P5C.get_tok()
    out = []
    dropped = 0
    for r in rows:
        prompt = r['prompt']
        ids = tok.encode(prompt, add_special_tokens=False)
        nv = len(ids)
        spans = P5C.spans_for_row(prompt, r['ask'])
        attr = P5C.attr_values(r)['attr']
        dst = list(spans[P5O.VAL_KEY[attr]])
        src = list(spans[PLACEBO_OF[attr]])
        av = P5C.attr_values(r)
        tid = tok.encode(' ' + av['asked_val'], add_special_tokens=False)
        if len(tid) != 1 or not dst or not src:
            dropped += 1
            continue
        if len(dst) != len(src):
            dropped += 1
            continue
        if set(dst) & set(src):
            dropped += 1
            continue
        assert all(0 <= p < nv for p in dst + src), (r, dst, src, nv)
        out.append(dict(prompt=prompt, ids=ids, nv=nv, dst=dst, src=src,
                        ask_attr=attr, ans_id=tid[0]))
    log(f'material: {len(out)} rows kept, {dropped} dropped')
    return out, tok


# ---------------- forward with param-level swap ----------------

def forward_arms(model, rows, arms, tok, n_max=None):
    """arms: list of dict(layer, pathway in {'k','v'}, kv_head or None,
    mode in {'swap','shuffle'}, perm or None). Returns per-arm metrics +
    attention profiles. All arms share identical batching (row order fixed).

    Returns dict: arm_name -> {flip, gold(np), ratio{L4,L8}, attn_move} and
    'NAT' entry. perm: for shuffle mode, row permutation applied within each
    batch (fixed per batch composition).
    """
    t = model.t
    if n_max is not None:
        rows = rows[:n_max]
    n = len(rows)
    ans_ids = [r['ans_id'] for r in rows]
    res = {}
    n_batches = (n + BATCH - 1) // BATCH
    for ai, arm in enumerate(arms):
        name = arm['name']
        LG, GOLD = [], []
        P = {b: [] for b in MEAS_BLOCKS}
        move_acc = []
        with t.no_grad():
            for st in range(0, n, BATCH):
                part = rows[st:st + BATCH]
                nsel = len(part)
                ids_list = [r['ids'] for r in part]
                width = ((max(len(x) for x in ids_list) + 7) // 8) * 8
                ids = t.full((nsel, width), model.tok.pad_token_id,
                             dtype=t.long, device='cuda')
                vb = t.zeros((nsel, width), dtype=t.bool, device='cuda')
                for i, x in enumerate(ids_list):
                    ids[i, -len(x):] = t.tensor(x, device='cuda')
                    vb[i, -len(x):] = True
                pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
                mask = vb[:, None, None, :] & t.ones(
                    width, width, dtype=t.bool, device='cuda').tril()
                # right-aligned column indices
                dst_cols, src_cols = [], []
                for i, r in enumerate(part):
                    dst_cols.append([width - r['nv'] + p for p in r['dst']])
                    src_cols.append([width - r['nv'] + p for p in r['src']])
                xb = model.decoder.embed_tokens(ids)
                ang = model.rope(xb.cuda(), pos)
                xb = xb.cuda()
                # per-batch shuffle permutation (fixed seed, no self-match)
                perm = None
                if arm['mode'] == 'shuffle':
                    rng = np.random.default_rng(SHUFFLE_SEED + 1000 * ai + st)
                    perm = rng.permutation(nsel)
                    # avoid self-row sourcing where possible
                    for i in range(nsel):
                        if perm[i] == i and nsel > 1:
                            j = (i + 1) % nsel
                            perm[i], perm[j] = perm[j], perm[i]
                kh = arm['kv_head']
                kh_slice = slice(None) if kh is None else kh
                dim = arm.get('dim')
                for b in range(N_BLOCKS):
                    with model.block(b) as layer:
                        v_in = layer.input_layernorm(xb)
                        s = (*v_in.shape[:-1], -1, HEAD_DIM)
                        m = layer.self_attn
                        q_raw = m.q_proj(v_in).view(s).transpose(1, 2)
                        k_raw = m.k_proj(v_in).view(s).transpose(1, 2)
                        val = m.v_proj(v_in).view(s).transpose(1, 2)
                        if b == arm['layer']:
                            for i in range(nsel):
                                if arm['mode'] == 'swap':
                                    dcols, j, scols = dst_cols[i], i, src_cols[i]
                                elif arm['mode'] == 'sym':
                                    # placebo<-asked: overwrite src cols with dst
                                    dcols, j, scols = src_cols[i], i, dst_cols[i]
                                else:  # shuffle: source from other row
                                    j = int(perm[i])
                                    dcols, scols = dst_cols[i], src_cols[j]
                                if dim is not None:
                                    if arm['pathway'] == 'k':
                                        k_raw[i, kh_slice, dcols, dim] = \
                                            k_raw[j, kh_slice, scols, dim].clone()
                                    else:
                                        val[i, kh_slice, dcols, dim] = \
                                            val[j, kh_slice, scols, dim].clone()
                                else:
                                    if arm['pathway'] == 'k':
                                        k_raw[i, kh_slice, dcols] = \
                                            k_raw[j, kh_slice, scols].clone()
                                    else:
                                        val[i, kh_slice, dcols] = \
                                            val[j, kh_slice, scols].clone()
                        q, k = model.rotate(q_raw, k_raw, *ang)
                        k_exp = k.repeat_interleave(model.groups, dim=1)
                        sc = (q * HEAD_DIM ** -0.5) @ k_exp.transpose(-1, -2)
                        sc = sc.masked_fill(~mask, t.finfo(sc.dtype).min)
                        pr = t.softmax(sc, dim=-1)
                        if b in MEAS_BLOCKS:
                            P[b].append(pr[:, :, -1].detach().float()
                                        .cpu().numpy())
                        z = model.attention(layer, q, k, val, mask).reshape_as(xb)
                        p_ = xb + layer.self_attn.o_proj(z)
                        h_ = layer.post_attention_layernorm(p_)
                        hh = model.mlp_hidden(layer, h_)
                        xb = p_ + layer.mlp.down_proj(hh)
                lg = model.model.lm_head(model.decoder.norm(xb))
                lgv = lg[:, -1].detach().float().cpu().numpy()
                LG.append(lgv)
                GOLD.append(np.array([lgv[i, ans_ids[st + i]]
                                      for i in range(nsel)]))
        lg_all = np.concatenate(LG, 0)
        gold = np.concatenate(GOLD, 0)
        flip = float(np.mean([int(np.argmax(lg_all[i]) == ans_ids[i])
                              for i in range(n)]))
        Pb = {b: np.concatenate(v, 0) for b, v in P.items()}
        res[name] = dict(flip=flip, gold=gold, probs=Pb, arm=arm)
    return res


def ratio_metrics(probs_nat, probs_arm, rows, tok, ask_attrs):
    """asked-ratio L4/L8 对齐 P5O 口径；返回 (ratio_arm, ratio_nat) dict。"""
    n_toks = [len(r['ids']) for r in rows]
    spans_all = []
    for r in rows:
        # spans_for_row needs prompt + ask; rebuild spans dict per row
        spans_all.append(P5C.spans_for_row(r['prompt'], r['ask_attr']))
    out = {}
    for b in MEAS_BLOCKS:
        r_a, _, _, _ = P5O.asked_ratio(probs_arm[b], spans_all, n_toks,
                                       ask_attrs)
        r_n, _, _, _ = P5O.asked_ratio(probs_nat[b], spans_all, n_toks,
                                       ask_attrs)
        out[f'L{b}'] = dict(arm=round(float(r_a), 4),
                            nat=round(float(r_n), 4))
    return out


def attn_move(probs_nat, probs_arm):
    return float(np.mean([
        np.abs(probs_arm[b][i] - probs_nat[b][i]).max()
        for b in MEAS_BLOCKS
        for i in range(min(len(probs_arm[b]), len(probs_nat[b])))]))


# ---------------- verdict ----------------

def verdict_from(nat_gold_med, any_move, s1_hits, s2_hits, s3_frac):
    if nat_gold_med < 1.0 or not any_move:
        return 'MACHINERY_FAIL'
    if not s1_hits:
        return 'BINDING_DISTRIBUTED'
    if not s2_hits:
        return 'BAND_ONLY_NO_HEAD'
    if s3_frac is None:
        return 'HEAD_LEVEL_ONLY'
    if s3_frac >= 0.5:
        return 'PARAM_ADDRESS_LOCALIZED'
    return 'HEAD_LEVEL_ONLY'


def arm_sig(gold_med, gold_null_med):
    """PREREG v1.1: |gold_med|>=1.0 且 null 扣除后 >=0.5。"""
    return bool(abs(gold_med) >= GOLD_GATE and
                abs(gold_med) - abs(gold_null_med) >= 0.5)


# ---------------- stage runners ----------------

def run_stage1(model, rows, tok):
    ask_attrs = [r['ask_attr'] for r in rows[:N_S1]]
    smoke = os.environ.get('P4237_SMOKE') == '1'
    arms = [dict(name='NAT', layer=-1, pathway='k', kv_head=None,
                 mode='swap')]
    keep6 = {'S1_k2', 'S1_k20', 'S1_k38', 'N1_k2', 'N1_k20', 'N1_k38'}
    for l in range(N_BLOCKS):
        for pw in ('k', 'v'):
            nm_s, nm_n = f'S1_{pw}{l}', f'N1_{pw}{l}'
            if smoke and (nm_s not in keep6 or nm_n not in keep6):
                continue
            arms.append(dict(name=nm_s, layer=l, pathway=pw,
                             kv_head=None, mode='swap'))
            arms.append(dict(name=nm_n, layer=l, pathway=pw,
                             kv_head=None, mode='shuffle'))
    log(f'arms: {len(arms)}')
    res = forward_arms(model, rows, arms, tok, n_max=N_S1)
    nat = res['NAT']
    nat_gold_med = float(np.median(nat['gold']))
    log(f"NAT flip={nat['flip']:.4f} gold_med={nat_gold_med:.4f}")
    hits, table = [], {}
    for arm in arms[1:]:
        r = res[arm['name']]
        rnull = res['N1_' + arm['name'][3:]]
        gm = float(np.median(r['gold'] - nat['gold']))
        gmn = float(np.median(rnull['gold'] - nat['gold']))
        sig = arm_sig(gm, gmn)
        table[arm['name']] = dict(
            gold_med=round(gm, 4), gold_null_med=round(gmn, 4), sig=sig)
        if sig:
            hits.append(dict(layer=arm['layer'], pathway=arm['pathway']))
        log(f"  {arm['name']:10s} gold_med={gm:+.2f} null={gmn:+.2f} "
            f"sig={sig}")
    if smoke:
        hits = []
        table = {k: v for k, v in table.items()}
        report = dict(stage=1, smoke=True, n=N_S1, nat_flip=nat['flip'],
                      table=table, hits=hits)
        (OUT / 'report_stage1_smoke.json').write_text(
            json.dumps(report, ensure_ascii=False, indent=1),
            encoding='utf-8')
        log('smoke report written; machinery observation only')
        return report
    # machinery gate
    any_move = any(attn_move(nat['probs'], res[a['name']]['probs'])
                   > ATTN_MOVE_GATE for a in arms[1:])
    mv = {a['name']: attn_move(nat['probs'], res[a['name']]['probs'])
          for a in arms[1:8]}  # sample for report
    report = dict(stage=1, n=N_S1, nat_flip=nat['flip'],
                  nat_gold_med=round(nat_gold_med, 4),
                  machinery=bool(nat_gold_med >= 1.0 and any_move),
                  attn_move_sample={k: round(v, 5) for k, v in mv.items()},
                  table=table, hits=hits)
    (OUT / 'report_stage1.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    # free
    del res
    gc.collect()
    model.t.cuda.empty_cache()
    return report


def run_stage2(model, rows, tok, s1_hits):
    n = min(N_S2, len(rows))
    ask_attrs = [r['ask_attr'] for r in rows[:n]]
    arms = [dict(name='NAT', layer=-1, pathway='k', kv_head=None,
                 mode='swap')]
    for h in s1_hits:
        l, pw = h['layer'], h['pathway']
        for kh in range(N_KV):
            arms.append(dict(name=f'S2_{pw}{l}h{kh}', layer=l, pathway=pw,
                             kv_head=kh, mode='swap'))
            arms.append(dict(name=f'N2_{pw}{l}h{kh}', layer=l, pathway=pw,
                             kv_head=kh, mode='shuffle'))
            # placebo-symmetric arm: swap source/dst (placebo<-asked)
            arms.append(dict(name=f'P2_{pw}{l}h{kh}', layer=l, pathway=pw,
                             kv_head=kh, mode='sym'))
    res = forward_arms(model, rows, arms, tok, n_max=n)
    nat = res['NAT']
    hits2, table = [], {}
    for h in s1_hits:
        l, pw = h['layer'], h['pathway']
        for kh in range(N_KV):
            nm = f'S2_{pw}{l}h{kh}'
            r, rnull, rsym = res[nm], res[f'N2_{pw}{l}h{kh}'], \
                res[f'P2_{pw}{l}h{kh}']
            gm = float(np.median(r['gold'] - nat['gold']))
            gmn = float(np.median(rnull['gold'] - nat['gold']))
            gms = float(np.median(rsym['gold'] - nat['gold']))
            sig = arm_sig(gm, gmn)
            table[nm] = dict(gold_med=round(gm, 4),
                             gold_null_med=round(gmn, 4),
                             gold_sym_med=round(gms, 4),
                             sig=sig)
            if sig:
                hits2.append(dict(layer=l, pathway=pw, kv_head=kh,
                                  d_gold=gm))
            log(f"  {nm:12s} gold_med={gm:+.2f} null={gmn:+.2f} "
                f"sym={gms:+.2f} sig={sig}")
    report = dict(stage=2, n=n, nat_flip=nat['flip'], table=table,
                  hits=hits2)
    (OUT / 'report_stage2.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    del res
    gc.collect()
    model.t.cuda.empty_cache()
    return report


def run_stage3(model, rows, tok, s2_hits):
    n = N_S1
    arms = [dict(name='NAT', layer=-1, pathway='k', kv_head=None,
                 mode='swap')]
    for h in s2_hits:
        l, pw, kh = h['layer'], h['pathway'], h['kv_head']
        for d in range(HEAD_DIM):
            arms.append(dict(name=f'S3_{pw}{l}h{kh}d{d}', layer=l,
                             pathway=pw, kv_head=kh, mode='swap', dim=d))
    res = forward_arms(model, rows, arms, tok, n_max=n)
    nat = res['NAT']
    dim_hits, table = [], {}
    for h in s2_hits:
        l, pw, kh = h['layer'], h['pathway'], h['kv_head']
        for d in range(HEAD_DIM):
            nm = f'S3_{pw}{l}h{kh}d{d}'
            r = res[nm]
            gm = float(np.median(r['gold'] - nat['gold']))
            sig = bool(abs(gm) >= GOLD_GATE)
            table[nm] = dict(gold_med=round(gm, 4), sig=sig)
            if sig:
                dim_hits.append(dict(layer=l, pathway=pw, kv_head=kh, dim=d,
                                     d_gold=gm))
        log(f"  head {pw}{l}h{kh}: "
            f"{sum(1 for d in range(HEAD_DIM) if table[f'S3_{pw}{l}h{kh}d{d}']['sig'])}"
            f"/{HEAD_DIM} dims sig")
    report = dict(stage=3, n=n, table=table, dim_hits=dim_hits)
    (OUT / 'report_stage3.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    del res
    gc.collect()
    model.t.cuda.empty_cache()
    return report


def run_stage0(model, rows, tok):
    """PREREG v1.2 装置对照臂：JOINT_EMB（P5ae 口径复刻）+ JOINT_SWAP（联合 swap）。"""
    import torch
    n = N_S1
    part = rows[:n]
    ask_attrs = [r['ask_attr'] for r in part]
    n_toks = [len(r['ids']) for r in part]
    spans_all = [P5C.spans_for_row(r['prompt'], r['ask_attr']) for r in part]
    JOINT_BLOCKS = (2, 4, 6, 8)
    t = model.t
    ans_ids = [r['ans_id'] for r in part]

    def forward(mode):
        LG, GOLD = [], []
        P = {b: [] for b in MEAS_BLOCKS}
        with t.no_grad():
            for st in range(0, n, BATCH):
                sub = part[st:st + BATCH]
                nsel = len(sub)
                ids_list = [r['ids'] for r in sub]
                width = ((max(len(x) for x in ids_list) + 7) // 8) * 8
                ids = t.full((nsel, width), model.tok.pad_token_id,
                             dtype=t.long, device='cuda')
                vb = t.zeros((nsel, width), dtype=t.bool, device='cuda')
                for i, x in enumerate(ids_list):
                    ids[i, -len(x):] = t.tensor(x, device='cuda')
                    vb[i, -len(x):] = True
                pos = (vb.cumsum(-1) - 1).masked_fill(~vb, 0)
                mask = vb[:, None, None, :] & t.ones(
                    width, width, dtype=t.bool, device='cuda').tril()
                dst_cols = [[width - r['nv'] + p for p in r['dst']]
                            for r in sub]
                src_cols = [[width - r['nv'] + p for p in r['src']]
                            for r in sub]
                xb = model.decoder.embed_tokens(ids)
                ang = model.rope(xb.cuda(), pos)
                xb = xb.cuda()
                for b in range(N_BLOCKS):
                    if mode == 'emb' and b in JOINT_BLOCKS:
                        for i in range(nsel):
                            xb[i, dst_cols[i]] = model.decoder.embed_tokens(
                                ids[i, dst_cols[i]])
                    with model.block(b) as layer:
                        v_in = layer.input_layernorm(xb)
                        s = (*v_in.shape[:-1], -1, HEAD_DIM)
                        m = layer.self_attn
                        q_raw = m.q_proj(v_in).view(s).transpose(1, 2)
                        k_raw = m.k_proj(v_in).view(s).transpose(1, 2)
                        val = m.v_proj(v_in).view(s).transpose(1, 2)
                        if mode == 'swap' and b in JOINT_BLOCKS:
                            for i in range(nsel):
                                k_raw[i, slice(None), dst_cols[i]] = \
                                    k_raw[i, slice(None), src_cols[i]].clone()
                                val[i, slice(None), dst_cols[i]] = \
                                    val[i, slice(None), src_cols[i]].clone()
                        q, k = model.rotate(q_raw, k_raw, *ang)
                        k_exp = k.repeat_interleave(model.groups, dim=1)
                        sc = (q * HEAD_DIM ** -0.5) @ k_exp.transpose(-1, -2)
                        sc = sc.masked_fill(~mask, t.finfo(sc.dtype).min)
                        pr = t.softmax(sc, dim=-1)
                        if b in MEAS_BLOCKS:
                            P[b].append(pr[:, :, -1].detach().float()
                                        .cpu().numpy())
                        z = model.attention(layer, q, k, val,
                                            mask).reshape_as(xb)
                        p_ = xb + layer.self_attn.o_proj(z)
                        h_ = layer.post_attention_layernorm(p_)
                        hh = model.mlp_hidden(layer, h_)
                        xb = p_ + layer.mlp.down_proj(hh)
                lg = model.model.lm_head(model.decoder.norm(xb))
                lgv = lg[:, -1].detach().float().cpu().numpy()
                LG.append(lgv)
                GOLD.append(np.array([lgv[i, ans_ids[st + i]]
                                      for i in range(nsel)]))
        lg_all = np.concatenate(LG, 0)
        return dict(
            gold=np.concatenate(GOLD, 0),
            flip=float(np.mean([int(np.argmax(lg_all[i]) == ans_ids[i])
                                for i in range(n)])),
            probs={b: np.concatenate(v, 0) for b, v in P.items()})

    nat = forward('nat')
    emb = forward('emb')
    swp = forward('swap')

    def ratio_lift(probs_arm):
        out = {}
        for b in MEAS_BLOCKS:
            r_a, _, _, _ = P5O.asked_ratio(probs_arm[b], spans_all, n_toks,
                                           ask_attrs)
            r_n, _, _, _ = P5O.asked_ratio(nat['probs'][b], spans_all, n_toks,
                                           ask_attrs)
            out[f'L{b}'] = dict(arm=round(float(r_a), 4),
                                nat=round(float(r_n), 4),
                                lift=round(float(r_a - r_n), 4))
        return out

    rep = dict(
        stage=0, n=n, joint_blocks=list(JOINT_BLOCKS),
        nat=dict(flip=nat['flip'],
                 gold_med=round(float(np.median(nat['gold'])), 4)),
        joint_emb=dict(flip=emb['flip'],
                       gold_med=round(float(np.median(emb['gold'] - nat['gold'])), 4),
                       ratio=ratio_lift(emb['probs'])),
        joint_swap=dict(flip=swp['flip'],
                        gold_med=round(float(np.median(swp['gold'] - nat['gold'])), 4),
                        ratio=ratio_lift(swp['probs'])),
    )
    (OUT / 'report_stage0.json').write_text(
        json.dumps(rep, ensure_ascii=False, indent=1), encoding='utf-8')
    log(json.dumps(rep, indent=1))
    return rep


def main(stage):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, tok = build_rows()
    if os.environ.get('P4237_SMOKE') == '1':
        global N_S1
        N_S1 = 12
        rows = rows[::17][:12]
        log('SMOKE mode: n=12, stage1 only')
        stage = 1
    model = Engine()
    try:
        if stage == 0:
            run_stage0(model, rows, tok)
        elif stage == 1:
            run_stage1(model, rows, tok)
        elif stage == 2:
            s1 = json.loads((OUT / 'report_stage1.json').read_text(
                encoding='utf-8'))
            if not s1['hits']:
                log('stage1 no hits; skip stage2')
                (OUT / 'report_stage2.json').write_text(json.dumps(
                    dict(stage=2, hits=[]), ensure_ascii=False),
                    encoding='utf-8')
                return
            run_stage2(model, rows, tok, s1['hits'])
        elif stage == 3:
            s2 = json.loads((OUT / 'report_stage2.json').read_text(
                encoding='utf-8'))
            if not s2['hits']:
                log('stage2 no hits; skip stage3')
                (OUT / 'report_stage3.json').write_text(json.dumps(
                    dict(stage=3, hits=[]), ensure_ascii=False),
                    encoding='utf-8')
                return
            run_stage3(model, rows, tok, s2['hits'])
    finally:
        model.close()
        gc.collect()


def selftest():
    # verdict tree (v1.1: nat_gold_med gate)
    assert verdict_from(7.8, True, [], None, None) == 'BINDING_DISTRIBUTED'
    assert verdict_from(0.5, True, [], None, None) == 'MACHINERY_FAIL'
    assert verdict_from(7.8, False, [1], None, None) == 'MACHINERY_FAIL'
    assert verdict_from(7.8, True, [1], [], None) == 'BAND_ONLY_NO_HEAD'
    assert verdict_from(7.8, True, [1], [1], None) == 'HEAD_LEVEL_ONLY'
    assert verdict_from(7.8, True, [1], [1], 0.6) == 'PARAM_ADDRESS_LOCALIZED'
    assert verdict_from(7.8, True, [1], [1], 0.3) == 'HEAD_LEVEL_ONLY'
    # arm_sig (v1.1)
    assert arm_sig(-1.5, -0.2) is True
    assert arm_sig(-1.5, -1.4) is False   # null-explained
    assert arm_sig(-0.8, -0.0) is False   # below gate
    assert arm_sig(1.2, 0.0) is True
    # right-aligned column arithmetic
    width, nv = 16, 10
    assert width - nv + 3 == 9
    assert PLACEBO_OF['color'] == 'ground_size'
    assert P5O.VAL_KEY['color'] == 'ground_color'
    # shuffle permutation covers all indices
    rng = np.random.default_rng(0)
    p = rng.permutation(12)
    assert sorted(p.tolist()) == list(range(12))
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    else:
        stage = int(sys.argv[2]) if len(sys.argv) > 2 else 1
        main(stage)
