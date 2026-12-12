"""P6n (3921): placeholder-token late-window reset causality L32-36.

Question: is the P6k gap attention-read epiphenomenal, and why does the
SOMEONE (content placeholder) read disappear while acc stays 1.0?

Arms (B-line material, WHO mode, 64 facts):
  STD (qword 谁) / BOX (□) / SOMEONE (某人)
  interventions: bare-embedding reset of cond span vs act-span placebo,
  at RESET_BLOCKS windows (32,), (36,), (32,34,36).

verdicts: FLOOR-WEAK | PLACEBO-CONFOUND | STD-NULL-LATE+PH-CARRIER |
STD-NULL-LATE+PH-INERT | MIXED
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

import p6_bline_qword_keyside as B  # noqa: E402
import p6k_gap_attention as P6K  # noqa: E402
import p6g_bline_latesweep as P6G  # noqa: E402
from kv_bf_glm9 import Engine  # noqa: E402

OUT = Path('tests/gpt5/result/p6n_placeholder_reset')
OUT.mkdir(parents=True, exist_ok=True)

ARMS = ('STD', 'BOX', 'SOMEONE')
WINDOWS = ((32,), (36,), (32, 34, 36))
DROP_NULL = 0.02
DROP_CARRIER = 0.05


def build_rows3(smoke=False):
    rows = P6K.build_rows(smoke)
    rows = [dict(r, mode='WHO')
            for r in rows if r['arm'] in ARMS]
    return rows


def verdict_from(floors, drops, pla_drops):
    """floors: dict arm->nat acc; drops/pla_drops: dict (arm, wdw)->drop
    for cond-reset and act-placebo reset."""
    if min(floors.values()) < 0.85:
        return 'FLOOR-WEAK'
    if max(pla_drops.values()) >= DROP_CARRIER:
        return 'PLACEBO-CONFOUND'
    std_null = all(drops[('STD', w)] < DROP_NULL for w in WINDOWS)
    ph = [a for a in ('BOX', 'SOMEONE')
          if drops[(a, (32, 34, 36))] >= DROP_CARRIER]
    if std_null and ph:
        return 'STD-NULL-LATE+PH-CARRIER'
    if std_null and all(drops[(a, w)] < DROP_NULL
                        for a in ('BOX', 'SOMEONE') for w in WINDOWS):
        return 'STD-NULL-LATE+PH-INERT'
    return 'MIXED'


def main(smoke=False):
    rows = build_rows3(smoke)
    tok = P6G.P5C.get_tok()
    first_of, id2word, union_ids, set_of = P6G._candidate_maps(tok)
    for r in rows:
        r['ans_first_idx'] = B.CAND['WHO'].index(r['ans'])
    model = Engine()
    cond_span, act_span = {}, {}
    for i, r in enumerate(rows):
        sp = P6K.spans_for_row(model, r)
        cond_span[i] = sp['cond']
        act_span[i] = sp['act']
    try:
        def spec_cond(i, x, nv, width):
            return [(width - nv + c, x[c]) for c in cond_span[i]]

        def spec_act(i, x, nv, width):
            return [(width - nv + c, x[c]) for c in act_span[i]]

        print('== NAT ==', flush=True)
        _, LG_nat = B.forward_capture(model, rows, (), None, tok)
        acc_by_arm = {}
        for arm in ARMS:
            LG_sub = LG_nat[[i for i, r in enumerate(rows)
                             if r['arm'] == arm]]
            rows_sub = [r for r in rows if r['arm'] == arm]
            acc_by_arm[arm] = round(float(B.restricted_acc(
                LG_sub, rows_sub, first_of)), 4)
        print(f'-- NAT acc_by_arm {acc_by_arm}', flush=True)

        drops, pla_drops, detail = {}, {}, {}
        for wdw in WINDOWS:
            B.RESET_BLOCKS = wdw
            row_w = {}
            for arm in ARMS:
                idx = [i for i, r in enumerate(rows) if r['arm'] == arm]
                sub = [rows[i] for i in idx]
                for tag, spec, store in (('cond', spec_cond, drops),
                                         ('act', spec_act, pla_drops)):
                    _, LG = B.forward_capture(model, sub, (), spec, tok)
                    acc = B.restricted_acc(LG, sub, first_of)
                    d = round(acc_by_arm[arm] - acc, 4)
                    store[(arm, wdw)] = d
                    row_w[f'{arm}.{tag}'] = dict(
                        acc=round(float(acc), 4), drop=d)
            detail[str(wdw)] = row_w
            print(f'-- L{wdw}: {row_w}', flush=True)
    finally:
        model.close()
        B.RESET_BLOCKS = B.__dict__.get('_RESET_ORIG', B.RESET_BLOCKS)

    v = verdict_from(acc_by_arm, drops, pla_drops)
    body = dict(verdict=v, phase=3921, smoke=smoke,
                prereg='research/glm5/docs/'
                       'P6N_PLACEHOLDER_RESET_PREREG_v1.md',
                nat=acc_by_arm, drops={f'{a}-{w}': d for (a, w), d
                                       in drops.items()},
                pla_drops={f'{a}-{w}': d for (a, w), d
                           in pla_drops.items()},
                detail=detail)
    (OUT / f'{"smoke_" if smoke else ""}report.json').write_text(
        json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'VERDICT: {v}', flush=True)
    return body


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        rows = build_rows3(True)
        assert all(r['arm'] in ARMS for r in rows)
        arms = {r['arm'] for r in rows}
        assert arms == set(ARMS), arms
        rows_f = build_rows3(False)
        assert len(rows_f) == 192, len(rows_f)
        assert all(r['ans'] in P6K.SUBJ for r in rows_f)
        # verdict-tree logic
        W = WINDOWS
        floors = {'STD': 1.0, 'BOX': 1.0, 'SOMEONE': 1.0}
        assert verdict_from(floors, {('STD', w): 0.0 for w in W} |
                            {('BOX', w): 0.0 for w in W} |
                            {('SOMEONE', w): 0.0 for w in W},
                            {('STD', w): 0.0 for w in W} |
                            {('BOX', w): 0.0 for w in W} |
                            {('SOMEONE', w): 0.0 for w in W}
                            ) == 'STD-NULL-LATE+PH-INERT'
        d = {('STD', w): 0.0 for w in W}
        d.update({('BOX', w): 0.0 for w in W})
        d.update({('SOMEONE', (32, 34, 36)): 0.10,
                  ('SOMEONE', (32,)): 0.02, ('SOMEONE', (36,)): 0.03})
        p = {k: 0.0 for k in d}
        assert verdict_from(floors, d, p) == 'STD-NULL-LATE+PH-CARRIER'
        assert verdict_from({'STD': 0.5, 'BOX': 1.0, 'SOMEONE': 1.0},
                            d, p) == 'FLOOR-WEAK'
        p2 = dict(p)
        p2[('STD', (32, 34, 36))] = 0.06
        assert verdict_from(floors, d, p2) == 'PLACEBO-CONFOUND'
        print('selftest ok', flush=True)
    elif mode == 'smoke':
        main(smoke=True)
    elif mode == 'main':
        main(smoke=False)
