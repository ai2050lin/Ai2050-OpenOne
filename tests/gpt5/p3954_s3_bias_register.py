# -*- coding: utf-8 -*-
"""P3954 (S3): bias-register watershed. KO #8833 + family energy-rank
neurons on NEUTRAL natural text (32 preregistered sentences) and measure
teacher-forced CE loss dose response (top1/4/16/64) + rescue asymmetry
(pos0 reinject measured V vs random value) + ISO class-spread check.
Gate G3 decides BIAS-REGISTER vs SEMANTIC-COMPONENT.
Prereg: research/glm5/docs/P3954_S3_BIAS_REGISTER_PREREG_v1.md
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from kv_bf_glm9 import Engine                                    # noqa: E402
import p6x_mlp_carrier as p6x                                    # noqa: E402
import p6c_isa_expanded as p6cA                                  # noqa: E402
import p6h_seed_replication as p6hB                              # noqa: E402
from p3952_s0_perpos import load_family                          # noqa: E402

OUT = Path('tests/gpt5/result/p3954_s3_bias_register')
V_A, V_B = 556.7, 552.6
SEED = 39541
NL = 8                          # early-loss positions bucket
G_A, G_RAND, G_DOSE = 0.05, 0.02, 0.02
G_POS0, G_RESC, G_RRESC = 0.7, 0.5, 0.2
G_SPREAD = 3.0
VOCABS = (('A', p6cA, V_A), ('B', p6hB, V_B))
NEUTRAL = [
    '今天天气晴朗，微风轻拂，适合外出散步。',
    '夜晚的城市灯火通明，街道上行人渐渐稀少。',
    '学习一门新的语言需要长期的坚持和练习。',
    '春天来了，公园里的植物开始发芽。',
    '图书馆里很安静，大家都在认真看书。',
    '这座桥建成于几十年前，至今仍在使用。',
    '清晨的阳光透过窗帘洒进房间。',
    '孩子们在操场上奔跑，笑声不断。',
    '海水在阳光下呈现出深浅不一的颜色。',
    '清晨的空气清新，适合户外运动。',
    '音乐能够跨越文化和语言的界限。',
    '这部电影讲述了普通人奋斗的故事。',
    '数学是许多科学研究的共同基础。',
    '冬天的雪覆盖了整个山顶。',
    '厨房里飘来饭菜的香味。',
    '地铁在城市地下穿行，连接各个区域。',
    '古老的城墙见证了历史的变迁。',
    '电脑已经成为日常工作的必需工具。',
    '雨后的彩虹横跨天空。',
    '每天保持充足的睡眠对健康很重要。',
    '河流从山脉流向平原，最终汇入大海。',
    '这家书店经营了二十多年，顾客众多。',
    '星空在远离城市的郊外格外明亮。',
    '手工艺品的制作需要耐心和技巧。',
    '秋天是收获的时节，田野一片金黄。',
    '朋友们围坐在篝火旁分享各自的经历。',
    '公路的建设改变了区域的交通格局。',
    '空气中的湿度会影响人的体感温度。',
    '这篇报道引发了公众的广泛讨论。',
    '建筑师在设计时兼顾了美观与实用。',
    '波光在湖面上闪烁，涟漪层层扩散。',
    '无人机技术在农业监测中得到应用。',
]
BANNED = ['鸟', '鱼', '昆虫', '哺乳动物', '汽车', '船', '飞机', '火车',
          '水果', '蔬菜', '饮料', '主食', '桌子', '椅子', '床', '柜子',
          '咖啡', '面包', '米饭', '牛奶', '面条', '馒头', '香蕉']


def loss_forward(model, prompts, ko_idx=None, ko_pos0_only=False,
                 inject_idx=None, inject_val=None, batch=None,
                 want_pos0_hh=False, n8833=None):
    """Teacher-forced CE over full 40 blocks. ko_idx: HH neurons zeroed
    (all positions or pos0-only). inject: set hh[...,inject_idx]=val at
    pos0 columns. Returns dict(loss=float, early=float, rest=float,
    per_row=list)."""
    t = model.t
    n = len(prompts)
    enc = [model.tok.encode(p, add_special_tokens=False) for p in prompts]
    widths = [len(x) for x in enc]
    width = ((max(widths) + 7) // 8) * 8
    B = batch or p6x.BATCH
    tot_tok, tot_ce, tot_early, tot_rest = 0, 0.0, 0.0, 0.0
    n_early, n_rest = 0, 0
    per_row = []
    pos0_hh = []
    with t.no_grad():
        for st in range(0, n, B):
            chunk = list(range(st, min(st + B, n)))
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
            for b in range(len(model.decoder.layers)):
                with model.block(b) as layer:
                    q, k, v = model.qkv(layer, xb, ang)
                    z = model.attention(layer, q, k, v, mask)
                    z = z.reshape(nn, width, -1)
                    pp = xb + layer.self_attn.o_proj(z)
                    h = layer.post_attention_layernorm(pp)
                    hh = model.mlp_hidden(layer, h)
                    if b == 4 and (ko_idx is not None
                                   or inject_idx is not None):
                        hh = hh.clone()
                        if ko_idx is not None:
                            idx = t.as_tensor(np.asarray(ko_idx),
                                              device=hh.device)
                            if ko_pos0_only:
                                p0r, p0c = (pos == 0).nonzero(
                                    as_tuple=True)
                                hh[p0r[:, None], p0c[:, None],
                                   idx[None, :]] = 0
                            else:
                                hh[:, :, idx] = 0
                        if inject_idx is not None:
                            p0m = (pos == 0).nonzero(as_tuple=True)
                            hh[p0m[0], p0m[1], inject_idx] = float(
                                inject_val)
                    if (b == 4 and want_pos0_hh
                            and inject_idx is None):
                        p0m = (pos == 0).nonzero(as_tuple=True)
                        pos0_hh.extend(hh[p0m[0], p0m[1], n8833].detach(
                            ).float().cpu().numpy().tolist())
                    xb = pp + layer.mlp.down_proj(hh)
            lg = model.logits(xb)                       # (nn, width, V)
            lg = lg.float()
            # shift: position j predicts token j+1 (both real)
            sh = vb[:, 1:] & vb[:, :-1]
            tgt = ids[:, 1:]
            ce = t.nn.functional.cross_entropy(
                lg[:, :-1].reshape(-1, lg.shape[-1]),
                tgt.reshape(-1), reduction='none')
            ce = ce.reshape(nn, width - 1)
            ce = ce * sh.float()
            row_tok = sh.sum(-1)
            row_ce = ce.sum(-1)
            per_row.extend((row_ce / row_tok.clamp(min=1)).cpu().numpy(
                ).tolist())
            # early bucket: predicted positions 1..NL (logical)
            lp = (pos[:, 1:] - 0)                        # predicted-token pos
            early_m = (lp >= 1) & (lp <= NL) & sh
            rest_m = (lp > NL) & sh
            tot_early += float(ce[early_m].sum())
            tot_rest += float(ce[rest_m].sum())
            n_early += int(early_m.sum())
            n_rest += int(rest_m.sum())
            tot_tok += int(row_tok.sum())
            tot_ce += float(row_ce.sum())
    return dict(loss=tot_ce / max(tot_tok, 1),
                early=tot_early / max(n_early, 1),
                rest=tot_rest / max(n_rest, 1),
                n_tokens=tot_tok, per_row=per_row,
                pos0_hh=(pos0_hh if want_pos0_hh else None))


def energy_order(model, iso_prompts, n8833):
    """p6ag V2 energy ranking from ISO0 HH/MD means."""
    caps, _ = p6x.forward_cap(model, iso_prompts,
                              [list(range(len(model.tok.encode(
                                  p, add_special_tokens=False))))
                               for p in iso_prompts], None, [4],
                              need_full=True)
    HH = caps[(4, 'HH')].astype(np.float64)
    MD = caps[(4, 'MD')].astype(np.float64)
    hh_mean = HH.mean(0)
    m_nat = MD.mean(0)
    with model.block(4) as layer:
        W = layer.mlp.down_proj.weight.detach().float().cpu().numpy(
            ).astype(np.float64)
    C = hh_mean * np.abs(m_nat @ W)
    return np.argsort(C)[::-1]


def gate_g3(res, v):
    st = res[v]
    arms = st['neutral']
    fails = []
    d = lambda a: arms[a]['loss'] - arms['NAT']['loss']
    ok_a = d('KO1') >= G_A and d('KO16-RAND') < G_RAND
    if not ok_a:
        fails.append('G3a')
    seq = [d('KO1'), d('KO4'), d('KO16'), d('KO64')]
    ok_b = all(seq[i] <= seq[i + 1] + G_DOSE for i in range(3))
    if not ok_b:
        fails.append('G3b')
    ok_c = d('KO16-POS0') >= G_POS0 * d('KO16')
    if not ok_c:
        fails.append('G3c')
    gap = d('KO16')
    rv = (gap - d('KO16+RV')) / gap if abs(gap) > 1e-9 else float('nan')
    rr = (gap - d('KO16+RR')) / gap if abs(gap) > 1e-9 else float('nan')
    ok_d = rv >= G_RESC and rr < G_RRESC
    if not ok_d:
        fails.append('G3d')
    spread = st.get('iso_class', {})
    sem = (spread.get('max_over_median', 0) >= G_SPREAD)
    verdict = ('G3-PASS' if not fails
               else 'G3-WEAK-BIAS' if fails == ['G3a']
               else 'G3-PARTIAL')
    return dict(g3=verdict, failed=fails, rescue_v=round(rv, 4),
                rescue_rand=round(rr, 4),
                semantic_spread=sem), fails


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    fam, n8833 = load_family()
    rng = np.random.default_rng(SEED)
    neutral = NEUTRAL[:8] if smoke else NEUTRAL
    model = Engine()
    res = {v: dict(V=V, arms={}) for v, _, V in VOCABS}
    try:
        for tag, mod, V in VOCABS:
            if smoke and tag == 'B':
                continue
            mat = p6x.true_material(mod, model, smoke)
            iso = mat['iso']
            e_order = energy_order(model, iso, n8833)
            top = {k: [int(x) for x in e_order[:k]]
                   for k in (1, 4, 16, 64)}
            res[tag]['top'] = {k: v[:4] + ['...'] for k, v in top.items()}
            pool = [int(x) for x in e_order[64:]]
            rand16 = [int(x) for x in rng.choice(pool, 16, replace=False)]
            rr_val = float(V * np.exp(rng.uniform(-0.2, 0.2)))
            # neutral NAT first to measure V_neutral at pos0
            nat = loss_forward(model, neutral, want_pos0_hh=True,
                               n8833=n8833)
            v_neutral = float(np.median(nat['pos0_hh']))
            res[tag]['v_neutral'] = round(v_neutral, 2)
            res[tag]['pos0_hh_iqr'] = [round(float(np.percentile(nat['pos0_hh'], q)), 2) for q in (10, 50, 90)]
            arms = [
                ('NAT', dict()),
                ('KO1', dict(ko_idx=top[1])),
                ('KO4', dict(ko_idx=top[4])),
                ('KO16', dict(ko_idx=top[16])),
                ('KO64', dict(ko_idx=top[64])),
                ('KO16-RAND', dict(ko_idx=rand16)),
                ('KO16-POS0', dict(ko_idx=top[16], ko_pos0_only=True)),
                ('KO16+RV', dict(ko_idx=top[16], inject_idx=n8833,
                                 inject_val=v_neutral)),
                ('KO16+RR', dict(ko_idx=top[16], inject_idx=n8833,
                                 inject_val=rr_val)),
            ]
            for aname, kw in arms:
                r = nat if aname == 'NAT' else loss_forward(model,
                                                            neutral, **kw)
                r = dict(r)
                r.pop('per_row')
                r.pop('pos0_hh', None)
                res[tag]['arms'][aname] = r
                print(f'{tag} NEU {aname}: loss={r["loss"]:.4f} '
                      f'early={r["early"]:.4f} rest={r["rest"]:.4f}',
                      flush=True)
            res[tag]['neutral'] = res[tag]['arms']
            # ISO class-spread arms
            iso_arms = []
            for aname, kw in [('NAT', dict()), ('KO16', dict(ko_idx=top[16])),
                              ('KO16-POS0', dict(ko_idx=top[16],
                                                 ko_pos0_only=True))]:
                r = loss_forward(model, iso, **kw)
                iso_arms.append((aname, r))
            labels = list(mat['ilabels'])
            d16 = [iso_arms[1][1]['per_row'][i]
                   - iso_arms[0][1]['per_row'][i] for i in range(len(iso))]
            by_cls = {}
            for c in sorted(set(labels)):
                sel = [i for i in range(len(labels)) if labels[i] == c]
                by_cls[c] = round(float(np.mean([d16[i] for i in sel])), 4)
            vals = np.array(list(by_cls.values()))
            spread = dict(by_class=by_cls,
                          max_over_median=round(
                              float(np.max(vals) / max(np.median(vals),
                                                       1e-9)), 3))
            res[tag]['iso_class'] = spread
            for aname, r in iso_arms:
                res[tag]['arms'][f'ISO-{aname}'] = dict(
                    loss=r['loss'], early=r['early'], rest=r['rest'])
                print(f'{tag} ISO {aname}: loss={r["loss"]:.4f}', flush=True)
            res[tag].pop('arms', None)
        # verdicts
        if not smoke:
            for v in ('A', 'B'):
                vd, fails = gate_g3(res, v)
                res[v]['verdict'] = vd
                print(f'{v} {vd["g3"]} failed={fails} '
                      f'spread={res[v]["iso_class"]["max_over_median"]}',
                      flush=True)
        else:
            for v in ('A', 'B'):
                res[v]['verdict'] = dict(g3='SMOKE-SKIP', failed=[])
    finally:
        model.close()
    name = 'smoke_report.json' if smoke else 'report.json'
    OUT.joinpath(name).write_text(json.dumps(res, ensure_ascii=False,
                                             indent=1), encoding='utf-8')
    return res


def selftest():
    assert len(NEUTRAL) == 32
    for s in NEUTRAL:
        for b in BANNED:
            assert b not in s, (b, s)
    # dose monotonic gate
    d = {'NAT': dict(loss=2.0), 'KO1': dict(loss=2.10),
         'KO4': dict(loss=2.20), 'KO16': dict(loss=2.30),
         'KO64': dict(loss=2.40), 'KO16-RAND': dict(loss=2.005),
         'KO16-POS0': dict(loss=2.28), 'KO16+RV': dict(loss=2.15),
         'KO16+RR': dict(loss=2.29)}
    res = {v: dict(arms=dict(d), neutral=dict(d))
           for v in ('A', 'B')}
    res['A']['iso_class'] = dict(max_over_median=1.5)
    vd, f = gate_g3(res, 'A')
    assert vd['g3'] == 'G3-PASS' and f == [], (vd, f)
    assert abs(vd['rescue_v'] - 0.5) < 0.01, vd
    assert abs(vd['rescue_rand'] - 0.0333) < 0.01, vd
    # a fails: KO1 too small
    r2 = json.loads(json.dumps(res))
    r2['A']['arms']['KO1']['loss'] = 2.01
    r2['A']['neutral']['KO1']['loss'] = 2.01
    vd, f = gate_g3(r2, 'A')
    assert 'G3a' in f, (vd, f)
    # b fails: dose inversion beyond tolerance
    r3 = json.loads(json.dumps(res))
    r3['A']['arms']['KO4']['loss'] = 2.45
    r3['A']['neutral']['KO4']['loss'] = 2.45
    vd, f = gate_g3(r3, 'A')
    assert 'G3b' in f, (vd, f)
    # c fails: pos0 only small
    r4 = json.loads(json.dumps(res))
    r4['A']['arms']['KO16-POS0']['loss'] = 2.05
    r4['A']['neutral']['KO16-POS0']['loss'] = 2.05
    vd, f = gate_g3(r4, 'A')
    assert 'G3c' in f, (vd, f)
    # d fails: rescue ineffective
    r5 = json.loads(json.dumps(res))
    r5['A']['arms']['KO16+RV']['loss'] = 2.29
    r5['A']['neutral']['KO16+RV']['loss'] = 2.29
    vd, f = gate_g3(r5, 'A')
    assert 'G3d' in f, (vd, f)
    # shift/CE mask sanity on synthetic logits
    lg = np.log(np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]]))
    ce = -lg[np.arange(2), [0, 1]]
    assert abs(ce[0] - (-np.log(0.7))) < 1e-9
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
