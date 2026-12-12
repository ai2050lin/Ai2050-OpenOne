# -*- coding: utf-8 -*-
"""P6ab (3937): token-family decomposition of the P6u dlogit=0.222 signal.
Where does the L32 five-head KO logit mass land? Prereg
P6AB_DLOGIT_SOURCE_PREREG_v1.md.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']
from kv_bf_glm9 import Engine                                    # noqa: E402
import p6k_gap_attention as p6k                                  # noqa: E402
import p6u_head_ko as p6u                                        # noqa: E402

OUT = Path('tests/gpt5/result/p6ab_dlogit_source')
SPEC5 = p6u.SPEC5
RAND_SEEDS = p6u.RAND_SEEDS
FAM_GATE = 0.3
RATIO_GATE = 2.0
SPEC_GATE = 0.1
SIGNED_GATE = 0.1

FAM_ORDER = ['ANS', 'ACT', 'PLACE', 'FEW_ENT', 'TPL']
FEW_ENT_WORDS = ['爷爷', '奶奶', '教室', '菜园', '下棋', '浇花']
TPL_WORDS = ['在', '？', '。', '答', '：', '谁', '什么', '哪里',
             '是否', '是', '否']


def build_family_map(tok, V):
    """token_id -> family name with priority ANS>ACT>PLACE>FEW_ENT>TPL;
    everything else REST. Returns fam->ids dict (disjoint, covers V)."""
    fam_words = {
        'ANS': list(p6k.SUBJ),
        'ACT': list(p6k.ACT),
        'PLACE': list(p6k.PLACE),
        'FEW_ENT': FEW_ENT_WORDS,
        'TPL': TPL_WORDS,
    }
    ids = {}
    for fam, words in fam_words.items():
        s = []
        for w in words:
            s += list(tok.encode(w, add_special_tokens=False))
        ids[fam] = sorted(set(s))
    tmap = {}
    for fam in FAM_ORDER:                       # priority: first wins
        for i in ids[fam]:
            if i not in tmap:
                tmap[i] = fam
    # resolve final per-id family after priority
    final = {f: [] for f in FAM_ORDER + ['REST']}
    for i, f in tmap.items():
        final[f].append(i)
    final['REST'] = [i for i in range(V) if i not in tmap]
    total = sum(len(v) for v in final.values())
    assert total == V, (total, V)
    return final


def family_profiles(dlog_mat, fam_ids):
    """dlog_mat: (n, V) mean|Δlogit| per row already abs-ed.
    Returns fam -> mean over rows&family ids."""
    prof = {}
    for f, idl in fam_ids.items():
        if not idl:
            prof[f] = 0.0
            continue
        prof[f] = float(np.mean(dlog_mat[:, idl]))
    return prof


def verdict_v1(prof):
    rest = prof['REST']
    fa, fc = prof['ANS'], prof['FEW_ENT'] + prof['TPL']
    if fa >= RATIO_GATE * rest and fa >= FAM_GATE:
        return 'ANSWER-TOKEN-DOMINANT'
    if fc >= RATIO_GATE * rest and fc >= FAM_GATE:
        return 'CONTEXT-TOKEN-DOMINANT'
    if fa >= RATIO_GATE * rest or fc >= RATIO_GATE * rest:
        return 'MIXED-TARGET'
    return 'DIFFUSE-DELTA'


def verdict_v2(prof_5, profs_rand):
    spec = {f: prof_5[f] - float(np.mean([p[f] for p in profs_rand]))
            for f in ('ANS', 'ACT', 'PLACE', 'FEW_ENT', 'TPL')}
    if spec['ANS'] >= SPEC_GATE:
        return 'ANSWER-SPECIFIC', spec
    best = max(spec, key=spec.get)
    if spec[best] >= SPEC_GATE:
        return f'FAMILY-SPECIFIC:{best}', spec
    return 'NONSPECIFIC-PROFILE', spec


def verdict_v3(d_signed):
    if d_signed <= -SIGNED_GATE:
        return 'SUPPRESS'
    if d_signed >= SIGNED_GATE:
        return 'BOOST'
    return 'NEUTRAL'


def main(smoke=False):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = p6k.build_rows(smoke)
    prompts = [r['prompt'] for r in rows]
    model = Engine()
    try:
        tok = model.tok
        V = int(model.decoder.embed_tokens.weight.shape[0])
        fam_ids = build_family_map(tok, V)
        subj_ids = sorted(set().union(*[set(tok.encode(w,
                       add_special_tokens=False)) for w in p6k.SUBJ]))
        for w in p6k.SUBJ:
            assert len(tok.encode(w, add_special_tokens=False)) == 1, w
        ans_ids = {}
        for w in p6k.SUBJ:
            ans_ids[w] = int(tok.encode(w, add_special_tokens=False)[0])
        other_subj = {r['ans']: [w for w in p6k.SUBJ if w != r['ans']]
                      for r in rows}

        rng = np.random.default_rng(39300)
        arms = dict(NAT={})
        arms['KO32-5HEAD'] = {32: SPEC5}
        if not smoke:
            for s in RAND_SEEDS:
                arms[f'KO32-R{s}'] = {32: sorted(
                    int(h) for h in rng.choice(
                        [h for h in range(32) if h not in SPEC5], 5,
                        replace=False))}
        LGS = {}
        for name, ko in arms.items():
            LGS[name] = p6u.forward_ko(model, prompts, ko)
            print(f'{name} done', flush=True)
    finally:
        model.close()

    nat = LGS['NAT']
    res = {'arms': list(LGS)}
    dabs = {k: np.abs(LGS[k] - nat) for k in LGS if k != 'NAT'}
    prof5 = family_profiles(dabs['KO32-5HEAD'], fam_ids)
    profs_rand = [family_profiles(dabs[f'KO32-R{s}'], fam_ids)
                  for s in RAND_SEEDS] if not smoke else []
    v1 = verdict_v1(prof5)
    if profs_rand:
        v2, spec = verdict_v2(prof5, profs_rand)
    else:
        v2, spec = 'SMOKE', {}

    # signed delta & margin on true answer token
    aidx = np.array([ans_ids[r['ans']] for r in rows])
    d_signed = float(np.mean(
        LGS['KO32-5HEAD'][np.arange(len(rows)), aidx] -
        nat[np.arange(len(rows)), aidx]))
    marg_nat, marg_ko = [], []
    for i, r in enumerate(rows):
        oth = [ans_ids[w] for w in other_subj[r['ans']]]
        marg_nat.append(float(nat[i, aidx[i]] - max(nat[i, oth])))
        marg_ko.append(float(LGS['KO32-5HEAD'][i, aidx[i]] -
                             max(LGS['KO32-5HEAD'][i, oth])))
    v3 = verdict_v3(d_signed)

    # top-30 tokens by mean|Δ| (5HEAD)
    mt = dabs['KO32-5HEAD'].mean(0)
    top = np.argsort(mt)[-30:][::-1]
    top_tokens = [{'id': int(i), 'tok': tok.decode([int(i)]),
                   'd': round(float(mt[i]), 4)} for i in top]

    body = dict(phase=3937, smoke=smoke,
                verdict=dict(V1=v1, V2=v2, V3=v3),
                prereg='research/glm5/docs/P6AB_DLOGIT_SOURCE_PREREG_v1.md',
                prof5HEAD={k: round(v, 4) for k, v in prof5.items()},
                prof_rand=[{k: round(v, 4) for k, v in p.items()}
                           for p in profs_rand],
                spec={k: round(v, 4) for k, v in spec.items()},
                d_signed_true_ans=round(d_signed, 4),
                margin_nat=round(float(np.mean(marg_nat)), 4),
                margin_ko5=round(float(np.mean(marg_ko)), 4),
                top_tokens=top_tokens,
                global_dlog=round(float(np.mean(dabs['KO32-5HEAD'])), 4))
    (OUT / ('smoke_report.json' if smoke else 'report.json')).write_text(
        json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({k: body[k] for k in
                      ('verdict', 'prof5HEAD', 'spec',
                       'd_signed_true_ans', 'margin_nat', 'margin_ko5',
                       'global_dlog')}, ensure_ascii=False), flush=True)
    return body


def selftest():
    assert SPEC5 == [13, 4, 8, 26, 5]
    assert verdict_v1({'ANS': 0.4, 'ACT': 0.1, 'PLACE': 0.1,
                       'FEW_ENT': 0.1, 'TPL': 0.1, 'REST': 0.1}) == \
        'ANSWER-TOKEN-DOMINANT'
    assert verdict_v1({'ANS': 0.1, 'ACT': 0.1, 'PLACE': 0.1,
                       'FEW_ENT': 0.2, 'TPL': 0.2, 'REST': 0.1}) == \
        'CONTEXT-TOKEN-DOMINANT'
    assert verdict_v1({'ANS': 0.25, 'ACT': 0.1, 'PLACE': 0.1,
                       'FEW_ENT': 0.05, 'TPL': 0.05, 'REST': 0.1}) == \
        'MIXED-TARGET'
    assert verdict_v1({'ANS': 0.15, 'ACT': 0.15, 'PLACE': 0.1,
                       'FEW_ENT': 0.1, 'TPL': 0.1, 'REST': 0.12}) == \
        'DIFFUSE-DELTA'
    v, spec = verdict_v2({'ANS': 0.3, 'ACT': 0.1, 'PLACE': 0.1,
                          'FEW_ENT': 0.1, 'TPL': 0.1},
                         [{'ANS': 0.1, 'ACT': 0.1, 'PLACE': 0.1,
                           'FEW_ENT': 0.1, 'TPL': 0.1}] * 2)
    assert v == 'ANSWER-SPECIFIC' and abs(spec['ANS'] - 0.2) < 1e-9
    v, _ = verdict_v2({'ANS': 0.1, 'ACT': 0.25, 'PLACE': 0.1,
                       'FEW_ENT': 0.1, 'TPL': 0.1},
                      [{'ANS': 0.1, 'ACT': 0.1, 'PLACE': 0.1,
                        'FEW_ENT': 0.1, 'TPL': 0.1}] * 2)
    assert v == 'FAMILY-SPECIFIC:ACT'
    v, _ = verdict_v2({'ANS': 0.12, 'ACT': 0.12, 'PLACE': 0.1,
                       'FEW_ENT': 0.1, 'TPL': 0.1},
                      [{'ANS': 0.1, 'ACT': 0.1, 'PLACE': 0.1,
                        'FEW_ENT': 0.1, 'TPL': 0.1}] * 3)
    assert v == 'NONSPECIFIC-PROFILE'
    assert verdict_v3(-0.2) == 'SUPPRESS'
    assert verdict_v3(0.2) == 'BOOST'
    assert verdict_v3(0.02) == 'NEUTRAL'
    rows = p6k.build_rows(True)
    assert len(rows) == 40 and {r['arm'] for r in rows} == \
        {'STD', 'BLANK', 'INV', 'BOX', 'SOMEONE'}
    print('selftest ok', flush=True)


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        selftest()
    elif mode == 'smoke':
        main(True)
    else:
        main(False)
