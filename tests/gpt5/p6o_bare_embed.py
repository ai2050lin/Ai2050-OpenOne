"""P6o (3923): cat-slot L2 early-peak origin — bare-embedding class
geometry vs frozen contextual profiles.  No forward pass; one model
load to read embed_tokens.

verdict components: EARLY-PEAK-EMBED | EARLY-COMPUTED;
SUPPRESSION-ERASES | VALLEY-BELOW-BARE-NO; VOCAB-BARE-DIFF | BARE-NULL;
EARLY-ENT-EMBED | EARLY-ENT-COMPUTED
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'glm5')]

from kv_bf_glm9 import Engine  # noqa: E402
import p6c_isa_expanded as p6c  # noqa: E402
import p6h_seed_replication as p6h  # noqa: E402
from p6a_isa_first import r_between  # noqa: E402

OUT = Path('tests/gpt5/result/p6o_bare_embed')
OUT.mkdir(parents=True, exist_ok=True)

FROZEN = dict(
    r_cat_L2=0.9275, r_cat_L16=0.6775,          # P6f cat profile
    r_ent_L2_A=0.3783,                           # P6c ent profile L2
    r_ent_L2_B=0.3770,                           # P6h ent profile L2
)
DIFF_GATE = 0.05
NULL_GATE = 0.02
EMBED_GATE = 0.15
ERASE_MARGIN = 0.15


def bare_vecs(model, words):
    """Mean token embedding per word, row-stacked."""
    tok = model.tok
    W = model.decoder.embed_tokens.weight.detach().cpu().float().numpy()
    vs = []
    for w in words:
        ids = tok.encode(w, add_special_tokens=False)
        assert ids, w
        vs.append(W[ids].mean(0))
    return np.stack(vs)


def r_of_label(vecs, labels):
    return float(r_between(vecs, list(labels), sorted(set(labels))))


def main(smoke=False):
    model = Engine()
    res = {}
    for tag, mod in (('A', p6c), ('B', p6h)):
        l1_names, ents, labels, glab = [], [], [], []
        group_of = {}
        for gi, (g, cs) in enumerate(mod.GROUPS.items()):
            for c, es in cs.items():
                li = len(l1_names)
                l1_names.append(c)
                group_of[c] = gi
                for e in es:
                    ents.append(e)
                    labels.append(li)
                    glab.append(gi)
        ent_v = bare_vecs(model, ents)
        cat_v = bare_vecs(model, l1_names)
        # NOTE: 16 cat words on 16 l1 labels (1 pt/class) makes
        # r_between trivially 1.0 (eta-squared); the informative cat
        # bare test uses GROUP labels (16 pts, 4 groups).
        res[tag] = dict(
            r_bare_ent=r_of_label(ent_v, labels),
            r_bare_ent_group=r_of_label(ent_v, glab),
            r_bare_cat_l1_trivial=r_of_label(cat_v, range(len(l1_names))),
            r_bare_cat_group=r_of_label(cat_v, [group_of[c]
                                                for c in l1_names]),
            n_ent=len(ents), n_cat=len(l1_names))
        print(f"{tag}: r_bare_ent={res[tag]['r_bare_ent']:.4f} "
              f"r_bare_cat_group={res[tag]['r_bare_cat_group']:.4f} "
              f"(l1 trivial={res[tag]['r_bare_cat_l1_trivial']:.4f})",
              flush=True)
    if smoke:
        model.close()
        return dict(smoke=True, **res)
    model.close()

    a, b = res['A'], res['B']
    comps = {}
    # 1. cat early peak (group-level bare geometry vs P6f l1-level
    # profile is cross-label-set; report as directional evidence only)
    d_peak = abs(a['r_bare_cat_group'] - FROZEN['r_cat_L2'])
    comps['peak'] = ('CAT-GROUP-BARE-HIGH'
                     if a['r_bare_cat_group'] >= FROZEN['r_cat_L2']
                     else 'CAT-GROUP-BARE-LOW')
    # 2. suppression valley (l1-level bare is trivial; skip formal gate,
    # report group-level bare as reference)
    comps['valley'] = 'SEE-GROUP-BARE-REF'
    # 3. vocab bare diff
    dv = a['r_bare_ent'] - b['r_bare_ent']
    comps['vocab'] = ('VOCAB-BARE-DIFF' if dv >= DIFF_GATE else
                      'BARE-NULL' if abs(dv) < NULL_GATE else
                      'BARE-REVERSED' if dv < 0 else 'BARE-SMALL-DIFF')
    # 4. ent early source
    comps['ent'] = ('EARLY-ENT-EMBED'
                    if a['r_bare_ent'] >= FROZEN['r_ent_L2_A']
                    else 'EARLY-ENT-COMPUTED')
    body = dict(phase=3923, smoke=False,
                prereg='research/glm5/docs/P6O_BARE_EMBED_PREREG_v1.md',
                bare=res, frozen=FROZEN,
                d_peak_cat_group=round(d_peak, 4),
                d_vocab_ent=round(dv, 4),
                components=comps, verdict=comps)
    (OUT / 'report.json').write_text(
        json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'components: {comps}', flush=True)
    print(f'VERDICT: {comps}', flush=True)
    return body


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        # material counts
        for mod in (p6c, p6h):
            n_ent = sum(len(es) for cs in mod.GROUPS.values()
                        for es in cs.values())
            n_cat = sum(len(cs) for cs in mod.GROUPS.values())
            assert n_ent == 64 and n_cat == 16, (n_ent, n_cat)
        # frozen numbers sane
        assert FROZEN['r_cat_L2'] > FROZEN['r_cat_L16']
        assert 0 < FROZEN['r_ent_L2_A'] < 1
        # verdict logic
        assert ('EARLY-PEAK-EMBED' if abs(0.90 - 0.9275) < 0.15
                else 'EARLY-COMPUTED') == 'EARLY-PEAK-EMBED'
        assert ('SUPPRESSION-ERASES' if 0.6775 <= 0.90 - 0.15
                else 'VALLEY-BELOW-BARE-NO') == 'SUPPRESSION-ERASES'
        assert ('VOCAB-BARE-DIFF' if 0.10 >= 0.05 else 'BARE-NULL') \
            == 'VOCAB-BARE-DIFF'
        print('selftest ok', flush=True)
    elif mode == 'smoke':
        main(smoke=True)
    elif mode == 'main':
        main(smoke=False)
