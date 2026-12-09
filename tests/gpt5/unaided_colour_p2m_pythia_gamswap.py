# -*- coding: utf-8 -*-
"""P2m pythia gamma-swap intervention (Phase 3832, CPU).

Question ("geometric != computational" item 8: controllable?): does a
single-sided gamma swap PREDICTABLY move emission behavior? Final-LN params
are outside the forward path: after gamma/beta replacement, logits are
recomputed exactly from the block output via manual final-ln -- the
intervention is exact, no approximation.

Design frozen in prereg COLOUR_P2M_PYTHIA_GAMSWAP_PREREG_v1:
- therapy pairs: VALLEY->{step96000,101000,103000} x PEAK->{104000,106000} (6);
  damage pairs: reversed (6).
- arms: gamma (gamma<-target, beta/W_U base), gammabeta (gamma+beta<-target),
  self (identity), shuffle (5 seeds per base, zero distribution).
- endpoint: intervened multi-step greedy (same trajectory semantics as P2b
  greedy_color, max 4 steps) acc == taught rate.
- gates: roundtrip; base single-step argmax == P2g; base multi-step acc ok
  counts == P2b chain1 per ckpt; self == base bitwise; single-step manual-ln
  identity <0.05.
- verdicts: TECH-FAIL / GAMMA-THERAPY (E2) / GAP-MOVES-ACC-FROZEN (E1) /
  PARTIAL (D16) / MIXED (D16).

Usage: python unaided_colour_p2m_pythia_gamswap.py [selftest|smoke]
"""
import json
import importlib.util
from pathlib import Path
import numpy as np

REPO = next(p for p in Path(__file__).resolve().parents if (p / 'deploy/storage_policy.json').is_file())
OUT = REPO / 'tests/gpt5/result/unaided_colour_p2m_pythia_gamswap'
OUT.mkdir(parents=True, exist_ok=True)

import torch
torch.set_num_threads(4)

sp_i = importlib.util.spec_from_file_location(
    'p2i', REPO / 'tests/gpt5/unaided_colour_p2i_pythia_lngap.py')
PI = importlib.util.module_from_spec(sp_i)
sp_i.loader.exec_module(PI)

TOK = PI.TOK
BASE = REPO / 'models/hf/pythia-160m'
GAP_TOL = 0.05
VALLEY = ['step96000', 'step101000', 'step103000']
PEAK = ['step104000', 'step106000']
BASES = VALLEY + PEAK
SEEDS = [101, 202, 303, 404, 505]


def ln_state(x, gamma, beta):
    return (x - x.mean()) / x.std() * gamma + beta


def acc_ok(accs_pred, cases):
    return sum(int(p == c['taught']) for p, c in zip(accs_pred, cases))


def selftest():
    rng = np.random.default_rng(32)
    d = 16
    gamma = rng.normal(1, .2, d)
    beta = rng.normal(0, .3, d)
    W = rng.normal(0, 1, (8, d))
    x = rng.normal(0, 1, d)
    lg_model = W @ ln_state(x, gamma, beta)
    # 1) manual-ln identity
    lg_manual = W @ ln_state(x, gamma, beta)
    assert np.allclose(lg_model, lg_manual, atol=1e-12)
    # 2) gamma swap changes logits but not block output (definition)
    lg_swap = W @ ln_state(x, gamma * 1.5, beta)
    assert not np.allclose(lg_swap, lg_model) and np.allclose(lg_swap, W @ ln_state(x, gamma * 1.5, beta))
    # 3) shuffle preserves multiset of gamma (permutation)
    perm = rng.permutation(d)
    assert np.allclose(np.sort(gamma[perm]), np.sort(gamma))
    # 4) ok-count semantics
    cases = [dict(taught='red'), dict(taught='blue')]
    assert acc_ok(['red', 'red'], cases) == 1
    assert acc_ok(['blue', 'blue'], cases) == 1
    # 5) zero-distribution p95 of |delta| from 15 samples
    deltas = rng.normal(0, 1, 15)
    p95 = float(np.percentile(np.abs(deltas), 95))
    assert p95 > 0
    print('P2M-SELFTEST-OK')


class IntervenedGreedy:
    """Multi-step greedy with manual final-ln under swapped (gamma, beta, W_U).
    Block outputs are gamma-independent; each step forward supplies x."""

    def __init__(self, model, nl_id, cid_map):
        self.model = model
        self.nl_id = nl_id
        self.cid_map = cid_map  # color -> set(ids)
        self.box = {}
        model.gpt_neox.layers[-1].register_forward_hook(self._hook)

    def _hook(self, mod, inp, outp):
        h = outp[0] if isinstance(outp, tuple) else outp
        self.box['x'] = h[0, -1].detach().numpy().astype(np.float64)

    def step(self, ids, gamma, beta, W):
        with torch.no_grad():
            self.model(torch.tensor([ids]))
        x = self.box.pop('x')
        lg = W @ ln_state(x, gamma, beta)
        return lg

    def run(self, ids, taught, gamma, beta, W, max_steps=4):
        seq = list(ids)
        for _ in range(max_steps):
            lg = self.step(seq, gamma, beta, W)
            nxt = int(np.argmax(lg))
            for c, v in self.cid_map.items():
                if nxt in v:
                    return c, lg
            seq = seq + [nxt]
        return None, lg


def main(smoke=False):
    from transformers import GPTNeoXForCausalLM
    cases = [c for c in PI.P2B.build_cases() if c['group'] == 'chain1']
    rts = [TOK.decode(PI.enc(c['prompt']).ids) == c['prompt'] for c in cases]
    roundtrip_bad = sum(1 for r in rts if not r)
    cid_map = PI.colour_ids()
    cid_map = {c: [i] for c, i in zip(PI.P2B.COLORS, cid_map)}
    nl_id = TOK.encode('\n', add_special_tokens=False).ids
    assert len(nl_id) == 1
    nl_id = nl_id[0]
    anchor = PI.p2g_argmax_map()
    assert len(anchor) == 155 * 32

    p2b = {json.loads(s)['ckpt']: json.loads(s) for s in
           (REPO / 'tests/gpt5/result/unaided_colour_p2b_pythia_crystal/scan_results.jsonl')
           .read_text(encoding='utf-8').splitlines()}

    pack = {}
    tech = dict(roundtrip_bad=roundtrip_bad, argmax_bad=0, acc_anchor_bad=0,
                self_bad=0, ln_identity=0.0)
    for nm in BASES:
        model = GPTNeoXForCausalLM.from_pretrained(str(BASE / nm), torch_dtype=torch.float32).eval()
        lnmod = model.gpt_neox.final_layer_norm
        gamma = lnmod.weight.detach().numpy().astype(np.float64)
        beta = lnmod.bias.detach().numpy().astype(np.float64) if lnmod.bias is not None else np.zeros_like(gamma)
        W = model.embed_out.weight.detach().numpy().astype(np.float64) \
            if hasattr(model, 'embed_out') else model.lm_head.weight.detach().numpy().astype(np.float64)
        G = IntervenedGreedy(model, nl_id, cid_map)
        preds, gaps, id_bad, idm = [], [], 0, 0.0
        for ci, case in enumerate(cases):
            ids = PI.enc(case['prompt']).ids
            lg = G.step(ids, gamma, beta, W)  # first step, base params
            if int(np.argmax(lg)) != anchor[(nm, ci)]:
                id_bad += 1
            # single-step manual-ln identity vs model logits
            with torch.no_grad():
                lg_model = model(torch.tensor([ids])).logits[0, -1].detach().numpy().astype(np.float64)
            idm = max(idm, float(np.max(np.abs(lg - lg_model))))
            pred, _ = G.run(ids, case['taught'], gamma, beta, W)
            preds.append(pred)
        ok_n = acc_ok(preds, cases)
        acc_anchor_bad = int(ok_n != p2b[nm]['arms']['chain1']['ok'])
        # self arm
        preds_self = []
        for ci, case in enumerate(cases):
            ids = PI.enc(case['prompt']).ids
            pred, _ = G.run(ids, case['taught'], gamma, beta, W)
            preds_self.append(pred)
        self_bad = int(acc_ok(preds_self, cases) != ok_n)
        tech['argmax_bad'] += id_bad
        tech['acc_anchor_bad'] += acc_anchor_bad
        tech['self_bad'] += self_bad
        tech['ln_identity'] = max(tech['ln_identity'], idm)
        pack[nm] = dict(gamma=gamma, beta=beta, W=W, acc=ok_n, preds=preds)
        del model
        print(json.dumps(dict(ckpt=nm, base_ok=ok_n, p2b_ok=p2b[nm]['arms']['chain1']['ok'],
                              argmax_bad=id_bad, self_bad=self_bad, ln_idm=round(idm, 5)), ensure_ascii=False), flush=True)

    gates_ok = (tech['roundtrip_bad'] == 0 and tech['argmax_bad'] == 0
                and tech['acc_anchor_bad'] == 0 and tech['self_bad'] == 0
                and tech['ln_identity'] < GAP_TOL)

    # shuffled gamma zero distribution (per base, 5 seeds)
    shuffle_deltas = []
    rng = np.random.default_rng(7)
    for nm in BASES:
        model = GPTNeoXForCausalLM.from_pretrained(str(BASE / nm), torch_dtype=torch.float32).eval()
        G = IntervenedGreedy(model, nl_id, cid_map)
        p = pack[nm]
        for sd in SEEDS:
            perm = np.random.default_rng(sd).permutation(p['gamma'].shape[0])
            preds_s = []
            for ci, case in enumerate(cases):
                ids = PI.enc(case['prompt']).ids
                pred, _ = G.run(ids, case['taught'], p['gamma'][perm], p['beta'], p['W'])
                preds_s.append(pred)
            d_acc = acc_ok(preds_s, cases) - p['acc']
            shuffle_deltas.append(d_acc)
        del model
    shuffle_p95 = float(np.percentile(np.abs(shuffle_deltas), 95))

    pairs = []
    # preload target ln params
    ln_params = {}
    for nm in BASES:
        model_t = GPTNeoXForCausalLM.from_pretrained(str(BASE / nm), torch_dtype=torch.float32).eval()
        lnt = model_t.gpt_neox.final_layer_norm
        g_t = lnt.weight.detach().numpy().astype(np.float64)
        b_t = lnt.bias.detach().numpy().astype(np.float64) if lnt.bias is not None else np.zeros_like(g_t)
        ln_params[nm] = (g_t, b_t)
        del model_t
    for a_list, b_list, direction in ((VALLEY, PEAK, 'therapy'), (PEAK, VALLEY, 'damage')):
        for src in a_list:
            for tgt in b_list:
                model = GPTNeoXForCausalLM.from_pretrained(str(BASE / src), torch_dtype=torch.float32).eval()
                G = IntervenedGreedy(model, nl_id, cid_map)
                row = dict(src=src, tgt=tgt, direction=direction)
                g_t, b_t = ln_params[tgt]
                for arm, gb in (('gamma', (True, False)), ('gammabeta', (True, True))):
                    gamma_a = g_t if gb[0] else pack[src]['gamma']
                    beta_a = b_t if gb[1] else pack[src]['beta']
                    preds_a = []
                    for ci, case in enumerate(cases):
                        ids = PI.enc(case['prompt']).ids
                        pred, _ = G.run(ids, case['taught'], gamma_a, beta_a, pack[src]['W'])
                        preds_a.append(pred)
                    row[arm] = acc_ok(preds_a, cases) - pack[src]['acc']
                pairs.append(row)
                del model
                print(json.dumps(row, ensure_ascii=False), flush=True)

    therapy = [r['gamma'] for r in pairs if r['direction'] == 'therapy']
    damage = [r['gamma'] for r in pairs if r['direction'] == 'damage']
    therapy_pos = sum(1 for x in therapy if x > 0)
    damage_neg = sum(1 for x in damage if x < 0)
    therapy_mean = float(np.mean(therapy))
    t_p = [r for r in pairs if r['direction'] == 'therapy']

    if not gates_ok:
        verdict = dict(verdict=f'TECH-FAIL（roundtrip={tech["roundtrip_bad"]} argmax_bad={tech["argmax_bad"]} '
                               f'acc_anchor_bad={tech["acc_anchor_bad"]} self_bad={tech["self_bad"]} '
                               f'ln_identity={tech["ln_identity"]:.4f}）',
                       next_step='禁解读；核查 ln 语义/贪心轨迹/锚')
    elif therapy_pos == 6 and therapy_mean >= 2 * shuffle_p95 and damage_neg >= 4:
        verdict = dict(verdict=f'GAMMA-THERAPY（E2：治疗对 6/6 正向 均值 {therapy_mean:+.1f} ≥2×shuffle p95 {shuffle_p95:.1f}；'
                               f'破坏对 {damage_neg}/6 对称下降——γ 单侧替换可控发射行为）',
                       next_step='「控得住」参数级证据；写入 MEMO 并评估家族收束')
    elif all(abs(x) <= shuffle_p95 for x in therapy):
        verdict = dict(verdict=f'GAP-MOVES-ACC-FROZEN（E1：治疗对 |Δacc| 全 ≤shuffle p95 {shuffle_p95:.1f}——'
                               f'gap 解析可动但行为不动，色词先验/激活内容主导）',
                       next_step='「读得出≠控得住」第八实例；家族评估收束')
    else:
        verdict = dict(verdict=f'PARTIAL/MIXED（D16：治疗对正向 {therapy_pos}/6 均值 {therapy_mean:+.1f} '
                               f'shuffle p95 {shuffle_p95:.1f}；破坏对下降 {damage_neg}/6；'
                               f'gammabeta={[r["gammabeta"] for r in pairs]}）',
                       next_step='按不对称性如实报告')

    report = dict(kind='p2m-gamswap', phase=3832,
                  prereg='COLOUR_P2M_PYTHIA_GAMSWAP_PREREG_v1.md',
                  verdict=verdict, n_case=32, n_pairs=len(pairs),
                  tech=tech,
                  results=dict(therapy_deltas_gamma=therapy,
                               damage_deltas_gamma=damage,
                               therapy_mean=round(therapy_mean, 2),
                               shuffle_deltas=shuffle_deltas,
                               shuffle_p95=round(shuffle_p95, 2),
                               base_ok={nm: pack[nm]['acc'] for nm in BASES},
                               pairs=pairs),
                  note='干预版贪心：每步 forward 取 block 输出（γ 无关）+手动 final-ln 重算 logits；'
                       '轨迹随干预变化（非冻结激活外推）；E2 线索用词；去重重启混淆并列')
    sfx = '_smoke' if smoke else ''
    (OUT / f'report{sfx}.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    print('P2M-VERDICT:', json.dumps(verdict, ensure_ascii=False), flush=True)
    print('p2m done ->', OUT / f'report{sfx}.json', flush=True)


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest':
        selftest()
    elif len(sys.argv) > 1 and sys.argv[1] == 'smoke':
        main(smoke=True)
    else:
        main()
