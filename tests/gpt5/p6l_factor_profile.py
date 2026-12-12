"""P6l (3919): late-window r-profile material-dependence 2x2 factorial
(vocabulary x fewshot) on is-a material.  Cells A/B reuse frozen reports
(full main for main mode, smoke reports for smoke mode); cells C/D run
capture_fixed + r_scan under the frozen P6c/P6h protocol with local
parameterized span builders (p6h.spans_of/cat_spans_of close over the
module-level FEWSHOT constant, unusable for crossed materials).

verdicts: FLOOR-WEAK | LATE-NULL | VOCAB-DRIVEN | FEWSHOT-DRIVEN |
INTERACTION-DOMINANT | MIXED
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ['tests/gpt5', 'tests/glm5']

from kv_bf_glm9 import Engine  # noqa: E402
import p6c_isa_expanded as p6c  # noqa: E402
import p6h_seed_replication as p6h  # noqa: E402
from p6a_isa_first import entity_mean, r_between  # noqa: E402

OUT = Path('tests/gpt5/result/p6l_factor_profile')
OUT.mkdir(parents=True, exist_ok=True)
CHECK_LAYERS = p6h.CHECK_LAYERS          # tuple(range(2, 40, 2))
FLOOR_GATE = p6h.FLOOR_GATE              # 0.85
LATE_LAYERS = tuple(range(28, 40, 2))    # 28..38
LATE_NULL = 0.02
RATIO = 2.0

VOCAB = {'c': p6c.GROUPS, 'h': p6h.GROUPS}
FEWS = {'c': p6c.FEWSHOT, 'h': p6h.FEWSHOT}
CELLS = {'C': ('h', 'c'), 'D': ('c', 'h')}   # cell -> (vocab, fewshot)
FROZEN = {'A': p6c, 'B': p6h}


def build_rows(groups, fewshot, smoke=False):
    l1_names, group_of_l1 = [], {}
    for gi, (g, cs) in enumerate(groups.items()):
        for c in cs:
            l1_names.append(c)
            group_of_l1[c] = gi
    ents = []
    for g, cs in groups.items():
        for c, es in cs.items():
            use = es[:1] if smoke else es
            for e in use:
                ents.append((e, l1_names.index(c)))
    rows = []
    for e, li in ents:
        cls = l1_names[li]
        own_g = group_of_l1[cls]
        gname = list(groups)[own_g]
        probes = [(cls, 'TRUE_L1'), (gname, 'TRUE_L2')]
        probes += [(c, 'FALSE_SIB') for c in groups[gname] if c != cls]
        probes += [(c, 'FALSE_CROSS') for c in l1_names
                   if group_of_l1[c] != own_g]
        for cat, ptype in probes:
            rows.append(dict(entity=e, cat=cat, ptype=ptype, l1=li,
                             grp=own_g,
                             prompt=f'{fewshot}{e}是一种{cat}吗？答：'))
    if smoke:
        keep_g = {0, 1}
        keep_e = {e for e, li in ents
                  if group_of_l1[l1_names[li]] in keep_g}
        rows = [r for r in rows if r['entity'] in keep_e]
    return rows, ents, l1_names, group_of_l1


def ent_spans_of(model, rows, fewshot):
    out = []
    for r in rows:
        tok = model.tok
        p1 = tok.encode(fewshot, add_special_tokens=False)
        p2 = tok.encode(fewshot + r['entity'], add_special_tokens=False)
        p3 = tok.encode(r['prompt'], add_special_tokens=False)
        assert p3[:len(p2)] == p2 and p2[:len(p1)] == p1, r['entity']
        out.append(list(range(len(p1), len(p2))))
    return out


def cat_spans_of(model, rows, fewshot):
    out = []
    for r in rows:
        p = r['prompt']
        enc = model.tok(p, add_special_tokens=False,
                        return_offsets_mapping=True)
        offs = enc['offset_mapping']
        e_end = len(fewshot) + len(r['entity'])
        a = p.index(r['cat'], e_end)
        b = a + len(r['cat'])
        span = [i for i, (x, y) in enumerate(offs) if x < b and y > a]
        assert span and all(offs[i][0] >= a and offs[i][1] <= b
                            for i in span), r
        out.append(span)
    return out


def verdict_from(ev, ef, inter):
    tri = (ev, ef, inter)
    if max(tri) < LATE_NULL:
        return 'LATE-NULL'
    if ev >= LATE_NULL and ev > RATIO * max(ef, inter):
        return 'VOCAB-DRIVEN'
    if ef >= LATE_NULL and ef > RATIO * max(ev, inter):
        return 'FEWSHOT-DRIVEN'
    if inter >= LATE_NULL and inter > RATIO * max(ev, ef):
        return 'INTERACTION-DOMINANT'
    return 'MIXED'


def effects_from_late(late):
    """Standard 2x2 with cell codes A=y_cc, B=y_hh, C=y_hc, D=y_ch
    (first index vocab, second fewshot).  Returns (ev, ef, inter)."""
    a, b, c, d = late['A'], late['B'], late['C'], late['D']
    ev = abs((a + d) / 2 - (b + c) / 2)          # vocab main
    ef = abs((a + c) / 2 - (b + d) / 2)          # fewshot main
    inter = abs(a + b - c - d) / 2               # interaction
    return ev, ef, inter


def frozen_profile(mod, tag, smoke):
    path = Path(str(mod.OUT)) / ('smoke_report.json' if smoke
                                 else 'report.json')
    rep = json.load(open(path, encoding='utf-8'))
    rs = rep['geometry']['r_scan']
    prof = {int(k): float(v) for k, v in rs.items()}
    assert sorted(prof) == sorted(CHECK_LAYERS), (tag, sorted(prof))
    return prof, rep['floor']['min']


def main(smoke=False):
    model = Engine()
    profs, floors = {}, {}
    for tag, mod in FROZEN.items():
        profs[tag], floors[tag] = frozen_profile(mod, tag, smoke)
    for tag, (vk, fk) in CELLS.items():
        rows, _, l1_names, _ = build_rows(VOCAB[vk], FEWS[fk], smoke)
        prompts = [r['prompt'] for r in rows]
        esp = ent_spans_of(model, rows, FEWS[fk])
        csp = cat_spans_of(model, rows, FEWS[fk])
        assert len(esp) == len(csp) == len(rows)
        Hs_span, Hs_cat, Hs_ans, LG, widths, width = p6h.capture_fixed(
            model, prompts, esp, csp, CHECK_LAYERS)
        yi, ni = p6h.answer_tokens(model)
        two = LG[:, [yi, ni]]
        yes = two.argmax(-1) == 0
        cells = {}
        for pt in ('TRUE_L1', 'TRUE_L2', 'FALSE_SIB', 'FALSE_CROSS'):
            idx = [i for i, r in enumerate(rows) if r['ptype'] == pt]
            want = pt.startswith('TRUE')
            cells[pt] = round(float(np.mean(yes[idx] == want)), 4)
        fmin = min(cells.values())
        floors[tag] = fmin
        print(f'floor {tag}: {cells} min={fmin}', flush=True)
        if fmin < FLOOR_GATE:
            body = dict(verdict='FLOOR-WEAK', phase=3919, smoke=smoke,
                        cell=tag, floor=cells,
                        prereg='research/glm5/docs/'
                               'P6L_FACT_PROFILE_PREREG_v1.md')
            (OUT / f'{"smoke_" if smoke else ""}report.json').write_text(
                json.dumps(body, ensure_ascii=False, indent=1),
                encoding='utf-8')
            print('VERDICT: FLOOR-WEAK', flush=True)
            model.close()
            return body
        l1_labels = [r['l1'] for r in rows]
        r_raw = {}
        for L in CHECK_LAYERS:
            em = entity_mean(Hs_span[L], esp)
            r_raw[L] = float(r_between(em, l1_labels,
                                       sorted(set(l1_labels))))
        profs[tag] = r_raw
        print(f'{tag} r_scan: '
              f'{ {L: round(r_raw[L], 3) for L in CHECK_LAYERS} }',
              flush=True)
    model.close()

    late = {tag: float(np.mean([p[L] for L in LATE_LAYERS]))
            for tag, p in profs.items()}
    ev, ef, inter = effects_from_late(late)
    v = verdict_from(ev, ef, inter)
    allL = sorted(profs['A'])
    dv = (np.mean([abs(profs['A'][L] - profs['D'][L]) for L in allL]) +
          np.mean([abs(profs['B'][L] - profs['C'][L]) for L in allL])) / 2
    dfw = (np.mean([abs(profs['A'][L] - profs['C'][L]) for L in allL]) +
           np.mean([abs(profs['B'][L] - profs['D'][L]) for L in allL])) / 2
    body = dict(verdict=v, phase=3919, smoke=smoke,
                prereg='research/glm5/docs/P6L_FACT_PROFILE_PREREG_v1.md',
                late={k: round(x, 4) for k, x in late.items()},
                eff=dict(vocab=round(float(ev), 4),
                         fewshot=round(float(ef), 4),
                         interaction=round(float(inter), 4)),
                profile_dist=dict(vocab=round(float(dv), 4),
                                  fewshot=round(float(dfw), 4)),
                floors={k: round(float(x), 4) for k, x in floors.items()},
                profiles={k: {str(L): round(float(p[L]), 4)
                              for L in sorted(p)}
                          for k, p in profs.items()})
    (OUT / f'{"smoke_" if smoke else ""}report.json').write_text(
        json.dumps(body, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'late: { {k: round(x, 3) for k, x in late.items()} }',
          flush=True)
    print(f'eff vocab={ev:.4f} fewshot={ef:.4f} inter={inter:.4f}',
          flush=True)
    print(f'VERDICT: {v}', flush=True)
    return body


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    if mode == 'selftest':
        for vk in ('c', 'h'):
            rows, _, l1n, _ = build_rows(VOCAB[vk], FEWS['c'])
            assert len(rows) == 1088, (vk, len(rows))
            assert len(l1n) == 16
        rows_s, _, _, _ = build_rows(VOCAB['h'], FEWS['h'], smoke=True)
        assert 0 < len(rows_s) < 1088
        ents_c = {e for cs in p6c.GROUPS.values()
                  for es in cs.values() for e in es}
        ents_h = {e for cs in p6h.GROUPS.values()
                  for es in cs.values() for e in es}
        assert not (ents_c & ents_h), ents_c & ents_h
        assert not ({'香蕉', '沙发'} & ents_c), 'fewshot c overlaps vocab c'
        assert not ({'章鱼', '台灯'} & ents_h), 'fewshot h overlaps vocab h'
        # frozen profiles loadable and layer-complete
        for tag, mod in FROZEN.items():
            prof, fmin = frozen_profile(mod, tag, False)
            assert 0.0 <= fmin <= 1.0
        assert verdict_from(0.01, 0.005, 0.003) == 'LATE-NULL'
        assert verdict_from(0.05, 0.01, 0.01) == 'VOCAB-DRIVEN'
        assert verdict_from(0.01, 0.05, 0.01) == 'FEWSHOT-DRIVEN'
        assert verdict_from(0.01, 0.01, 0.05) == 'INTERACTION-DOMINANT'
        assert verdict_from(0.04, 0.03, 0.02) == 'MIXED'
        # 2x2 formula sanity on the frozen numbers: interaction must be
        # independent of the vocab main effect
        _ev, _ef, _inter = effects_from_late(
            {'A': 0.495, 'B': 0.447, 'C': 0.440, 'D': 0.504})
        assert abs(_ev - 0.0561) < 0.001, _ev
        assert abs(_ef - 0.0079) < 0.001, _ef
        assert _inter < 0.005, _inter
        assert verdict_from(_ev, _ef, _inter) == 'VOCAB-DRIVEN'
        print('selftest ok', flush=True)
    elif mode == 'smoke':
        main(smoke=True)
    elif mode == 'main':
        main(smoke=False)
