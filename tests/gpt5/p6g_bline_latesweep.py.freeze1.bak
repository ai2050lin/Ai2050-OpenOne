# -*- coding: utf-8 -*-
"""P6g (3913): B-line late-block qword intervention sweep L12-32.

Reuses the frozen 3904 machine (p6_bline_qword_keyside): same material,
spans, scoring. RESET_BLOCKS is set per window (single block); arms
QSELF / QCROSS / PLACEBO per window; NAT baseline once.
Arms: selftest | smoke | main
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]
import p6_bline_qword_keyside as B  # noqa: E402
import unaided_colour_p5c_glm9_attn_face as P5C  # noqa: E402
from kv_bf_glm9 import Engine  # noqa: E402

OUT = Path('tests/gpt5/result/p6g_bline_latesweep')
OUT.mkdir(parents=True, exist_ok=True)

WINDOWS = (12, 18, 24, 28, 32)
N_PERM = 0  # no permutation stats in this phase


def selftest():
    rows = B.build_rows(True)
    tok = P5C.get_tok()
    qspans, aspans = B.spans_of(tok, rows)
    assert len(qspans) == len(rows) and all(qspans)
    # scoring helpers exist and behave
    first_of, id2word, union_ids, set_of = _candidate_maps(tok)
    LG = np.zeros((len(rows), int(union_ids.max()) + 1))
    for i, r in enumerate(rows):
        r['ans_first_idx'] = B.CAND[r['mode']].index(r['ans'])
        tid = tok.encode(r['ans'], add_special_tokens=False)[0]
        LG[i, tid] = 5.0
    acc = B.restricted_acc(LG, rows, first_of)
    assert acc > 0.9, acc
    # monkeypatch hook works
    old = B.RESET_BLOCKS
    B.RESET_BLOCKS = (12,)
    assert B.RESET_BLOCKS == (12,)
    B.RESET_BLOCKS = old
    print('selftest ok', flush=True)


def _candidate_maps(tok):
    first_of, id2word = {}, {}
    for m, words in B.CAND.items():
        ids = []
        for w in words:
            tid = tok.encode(w, add_special_tokens=False)[0]
            ids.append(tid)
            id2word[tid] = w
        assert len(set(ids)) == len(ids), (m, ids)
        first_of[m] = ids
    union_ids = np.array(sorted(id2word))
    set_of = {}
    for m, words in B.CAND.items():
        for w in words:
            set_of[w] = m
    return first_of, id2word, union_ids, set_of


def run(smoke=False):
    rows = B.build_rows(smoke)
    tok = P5C.get_tok()
    first_of, id2word, union_ids, set_of = _candidate_maps(tok)
    for r in rows:
        r['ans_first_idx'] = B.CAND[r['mode']].index(r['ans'])
    qspans, aspans = B.spans_of(tok, rows)
    model = Engine()
    try:
        def spec_q(i, x, nv, width):
            return [(width - nv + c, x[c]) for c in qspans[i]]

        def spec_cross(i, x, nv, width):
            repl = tok.encode(B.CROSS_OF[rows[i]['qw']],
                              add_special_tokens=False)[0]
            return [(width - nv + c, repl) for c in qspans[i]]

        def spec_placebo(i, x, nv, width):
            return [(width - nv + c, x[c]) for c in aspans[i]]

        print('== NAT ==', flush=True)
        _, LG_nat = B.forward_capture(model, rows, (), None, tok)
        acc_nat = B.restricted_acc(LG_nat, rows, first_of)
        print(f'-- NAT acc_own {acc_nat:.4f}', flush=True)

        def expect_of(r):
            inj_mode = B.MODE_OF_QW[B.CROSS_OF[r['qw']]]
            if inj_mode == 'WHO':
                return r['s']
            if inj_mode == 'WHAT':
                return r['a']
            if inj_mode == 'WHERE':
                return r['p']
            return '否' if r['neg'] else '是'

        def follow(LG):
            w = B.union_argmax_words(LG, rows, union_ids, id2word)
            hit = [int(w[i] == expect_of(rows[i]))
                   for i in range(len(rows))]
            return float(np.mean(hit)), w

        f_nat, w_nat = follow(LG_nat)
        per_window = {}
        for wdw in WINDOWS:
            B.RESET_BLOCKS = (wdw,)
            _, LG_s = B.forward_capture(model, rows, (), spec_q, tok)
            acc_s = B.restricted_acc(LG_s, rows, first_of)
            _, LG_c = B.forward_capture(model, rows, (), spec_cross, tok)
            f_c, w_c = follow(LG_c)
            _, LG_p = B.forward_capture(model, rows, (), spec_placebo, tok)
            acc_p = B.restricted_acc(LG_p, rows, first_of)
            f_p, _ = follow(LG_p)
            switch = float(np.mean([w_c[i] != w_nat[i]
                                    for i in range(len(rows))]))
            per_window[str(wdw)] = dict(
                acc_self=round(acc_s, 4), drop=round(acc_nat - acc_s, 4),
                follow_cross=round(f_c, 4), follow_pla=round(f_p, 4),
                acc_pla=round(acc_p, 4), switch=round(switch, 4))
            print(f'-- L{wdw}: acc_self {acc_s:.4f} '
                  f'(drop {acc_nat - acc_s:.4f}) follow_cross {f_c:.4f} '
                  f'follow_pla {f_p:.4f} switch {switch:.4f}', flush=True)
    finally:
        model.close()
        B.RESET_BLOCKS = B.__dict__.get('_RESET_ORIG', B.RESET_BLOCKS)

    read_w = [w for w in WINDOWS
              if per_window[str(w)]['drop'] >= 0.05]
    write_w = [w for w in WINDOWS
               if per_window[str(w)]['follow_cross'] >= 0.10
               and per_window[str(w)]['follow_cross']
               - per_window[str(w)]['follow_pla'] >= 0.05]
    write = 'LATE-WRITE-LOCALIZED' if write_w else 'QWORD-LATE-NULL'
    read = 'LATE-READ-LOCALIZED' if read_w else 'LATE-READ-NULL'
    verdict = write + '|' + read
    body = dict(phase=3913, verdict=verdict, smoke=smoke,
                prereg='P6G_BLINE_LATESWEEP_PREREG_v1.md',
                acc_nat=round(acc_nat, 4), follow_nat=round(f_nat, 4),
                read_windows=read_w, write_windows=write_w,
                per_window=per_window)
    (OUT / f'{"smoke_" if smoke else ""}report.json').write_text(
        json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
    print('VERDICT:', verdict, flush=True)
    return body


if __name__ == '__main__':
    arm = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    {'selftest': selftest, 'smoke': lambda: run(True),
     'main': lambda: run(False)}[arm]()
