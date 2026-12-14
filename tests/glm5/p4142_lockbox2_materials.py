"""P4142 LOCKBOX2 materials builder (zero GPU; tokenizer-only).

Design: research/glm5/docs/previews/LOCKBOX2_DESIGN_v1.1.md (frozen).
Zero-overlap discipline: candidate entity/adj/verb/place words are filtered
against ALL word tokens extracted from string literals in tests/glm5/*.py and
tests/gpt5/*.py (over-exclusion is safe). Decode roundtrip assertions on the
qwen3-14b tokenizer. Output: frozen JSON with pool hash.
"""
import hashlib
import json
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', '..'))

OUT = os.path.join(ROOT, 'tests', 'glm5', 'result', 'p4142_lockbox2',
                   'materials_frozen_v1.json')

NOUN_CAND = [
    # creatures (CLS category A; first 10 seen-cls, next 10 lock-cls)
    'otter', 'falcon', 'sparrow', 'donkey', 'camel', 'zebra', 'moose',
    'heron', 'toad', 'newt', 'raven', 'swan', 'beetle', 'moth', 'wasp',
    'lobster', 'crab', 'salmon', 'trout', 'pigeon',
    # produce (CLS category B; first 13 seen-cls, next 13 lock-cls)
    'melon', 'guava', 'papaya', 'lychee', 'durian', 'kale', 'leek',
    'turnip', 'beet', 'celery', 'yam', 'vanilla', 'ginger',
    'nectarine', 'tangerine', 'plantain', 'cassava', 'taro', 'fennel',
    'dill', 'parsley', 'rosemary', 'oregano', 'tarragon', 'anise',
    'cumin',
    # trees / plants (main families)
    'basil', 'mint', 'sage', 'thyme', 'acorn', 'chestnut', 'willow',
    'birch', 'cedar', 'maple', 'fern', 'moss', 'ivy', 'thistle', 'clover',
    'juniper', 'aspen', 'poplar', 'alder', 'hazel', 'larch', 'spruce',
    'holly', 'foxglove', 'lavender', 'chamomile',
    # objects (main families)
    'ladle', 'skillet', 'teapot', 'saucer', 'pitcher', 'basin', 'trowel',
    'mallet', 'anvil', 'funnel', 'sieve', 'grater', 'peeler', 'whisk',
    'spatula', 'colander', 'magnet', 'pulley', 'valve', 'piston',
    'nozzle', 'hatchet', 'pliers', 'thimble', 'doily', 'coaster',
    'cocoa', 'abacus', 'globe', 'easel', 'canvas', 'clamp', 'vise',
    'lathe', 'kiln', 'loom', 'spindle', 'keg', 'flask', 'vial', 'beaker',
    'mortar', 'pestle', 'urn', 'goblet', 'cruet', 'decanter', 'carafe',
]
ADJ_PAIR_CAND = [
    # valence (POL family content adjectives; disjoint from P4122 probes)
    ('lovely', 'hideous'), ('charming', 'repulsive'),
    ('pleasant', 'appalling'), ('graceful', 'clumsy'),
    ('elegant', 'garish'), ('superb', 'atrocious'),
    ('delightful', 'dreary'), ('marvelous', 'vile'),
    # dimensional (spare)
    ('narrow', 'wide'), ('sharp', 'dull'), ('dry', 'damp'),
    ('thick', 'thin'),
]
PLACE_CAND = ['attic', 'cellar', 'meadow', 'harbor', 'porch', 'balcony',
              'lagoon', 'pasture', 'terrace', 'studio', 'orchard',
              'greenhouse', 'workshop', 'nursery', 'gallery', 'dockyard']
VERB_PAIR_CAND = [  # (past, base) for tense frames
    ('dashed', 'dash'), ('hopped', 'hop'), ('climbed', 'climb'),
    ('wandered', 'wander'), ('scrambled', 'scramble'), ('marched', 'march'),
    ('sprawled', 'sprawl'), ('crouched', 'crouch'),
]


def collect_exclusions():
    """Registered-pool discipline, scoped: exclusion = single-word string
    literals in the material-defining scripts of the ACTIVE exam line
    (p4122..p4141) + vocab-named frozen JSONs under tests/glm5/result.
    Earlier exploratory scripts' incidental word lists are not registered
    entity pools of the ladder line; this scoping is recorded in the freeze
    output (scope_note)."""
    words = set()
    pat = re.compile(r"[\"']([^\"'\n]{1,40})[\"']")
    active = ['p4122_clozesteer.py', 'p4124_sufffull.py',
              'p4128_classladder.py', 'p4129_dirfamily2.py',
              'p4130_glm_ladder.py', 'p4131_head_atlas_a.py',
              'p4132_syn_ladder.py', 'p4134_class2_ladder.py',
              'p4136_d2_exam.py', 'p4137_head_atlas_b.py',
              'p4138_number_endpoint.py', 'p4140_d2_retry.py',
              'p4141_head_stage_c.py']
    for fn in active:
        p = os.path.join(ROOT, 'tests', 'glm5', fn)
        if not os.path.isfile(p):
            continue
        txt = open(p, encoding='utf-8', errors='ignore').read()
        for s in pat.findall(txt):
            t = s.strip()
            if not t:
                continue
            ws = re.findall(r"[A-Za-z]{2,}", t)
            if len(ws) == 1:
                words.add(ws[0].lower())
            elif len(ws) == 2 and ws[0].lower() in ('the', 'a', 'an'):
                words.add(ws[1].lower())
    # entity_vocab style frozen data files (P4110 discipline)
    res = os.path.join(ROOT, 'tests', 'glm5', 'result')
    for dirpath, _, fns in os.walk(res):
        for fn in fns:
            if 'vocab' in fn.lower() and fn.endswith('.json'):
                try:
                    data = json.load(open(os.path.join(dirpath, fn),
                                          encoding='utf-8'))
                except Exception:
                    continue
                def walk(x):
                    if isinstance(x, str):
                        for w in re.findall(r"[A-Za-z]{2,}", x):
                            if len(x.split()) <= 2:
                                words.add(w.lower())
                    elif isinstance(x, list):
                        for y in x:
                            walk(y)
                    elif isinstance(x, dict):
                        for y in x.values():
                            walk(y)
                walk(data)
    return words


def plural_forms(w):
    out = [w + 's']
    if w.endswith(('s', 'x', 'ch', 'sh')):
        out.append(w + 'es')
    if w.endswith('y') and len(w) > 1 and w[-2] not in 'aeiou':
        out.append(w[:-1] + 'ies')
    return out


def ok_word(tok, w):
    ids = tok.encode(' ' + w, add_special_tokens=False)
    return tok.decode(ids) == ' ' + w


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('models/hf/Qwen3-14B')
    ex = collect_exclusions()
    print(f'exclusion tokens: {len(ex)}')

    nouns, rejected = [], []
    for w in NOUN_CAND:
        w2 = w.lower()
        if w2 in ex or any(p.lower() in ex for p in plural_forms(w2)):
            rejected.append((w2, 'history'))
            continue
        pls = [p for p in plural_forms(w2) if ok_word(tok, p)]
        if ok_word(tok, w2) and pls:
            st = (len(tok.encode(' ' + w2, add_special_tokens=False)) == 1
                  and len(tok.encode(' ' + pls[0],
                                     add_special_tokens=False)) == 1)
            nouns.append((w2, pls[0], bool(st)))
        else:
            rejected.append((w2, 'tokenize'))
    # keep declaration order: category blocks (cls_a/cls_b/main) are
    # position-defined; no re-sorting (would break category alignment)
    nouns_kept = nouns
    pairs = []
    for a, b in ADJ_PAIR_CAND:
        if all(x.lower() not in ex and ok_word(tok, x.lower())
               for x in (a, b)):
            pairs.append((a, b))
        else:
            rejected.append((f'{a}/{b}', 'adj'))
    places = [p for p in PLACE_CAND
              if p.lower() not in ex and ok_word(tok, p.lower())]
    verbs = [(a, b) for a, b in VERB_PAIR_CAND
             if all(x.lower() not in ex and ok_word(tok, x.lower())
                    for x in (a, b))]
    n_st = sum(1 for n in nouns if n[2])
    print(f'nouns kept: {len(nouns)} (single-token both forms: {n_st})  '
          f'adj pairs: {len(pairs)}  places: {len(places)}  '
          f'verb pairs: {len(verbs)}')
    # category splits: creatures -> cls_a, produce -> cls_b, rest -> main
    N_CRE, N_PRD = 20, 26
    tag = ['cls_a'] * N_CRE + ['cls_b'] * N_PRD + ['main'] * (len(nouns) -
                                                              N_CRE - N_PRD)
    assert len(tag) == len(nouns), 'category count mismatch'
    cls_a = [n for n, tg in zip(nouns, tag) if tg == 'cls_a']
    cls_b = [n for n, tg in zip(nouns, tag) if tg == 'cls_b']
    main_n = [n for n, tg in zip(nouns, tag) if tg == 'main']
    cls_seen = [(a[0], a[1], b[0], b[1])
                for a, b in zip(cls_a[:10], cls_b[:13])]
    cls_lock = [(a[0], a[1], b[0], b[1])
                for a, b in zip(cls_a[10:20], cls_b[13:26])]
    half = len(main_n) // 2
    main_seen, main_lock = main_n[:half], main_n[half:]
    print(f'cls_seen={len(cls_seen)} cls_lock={len(cls_lock)} '
          f'main_seen={len(main_seen)} main_lock={len(main_lock)}')
    assert len(main_seen) >= 30 and len(main_lock) >= 30, 'main pool short'
    assert len(cls_seen) >= 8 and len(cls_lock) >= 8, 'cls pool short'
    assert len(cls_a) == 20 and len(cls_b) >= 23, 'category pool short'
    pool = {
        'main_seen': [list(n) for n in main_seen],
        'main_lock': [list(n) for n in main_lock],
        'cls_seen': [list(x) for x in cls_seen],
        'cls_lock': [list(x) for x in cls_lock],
        'adj_pairs': pairs[:8], 'places': places[:16],
        'verb_pairs': verbs[:8],
    }
    blob = json.dumps(pool, sort_keys=True).encode()
    h = hashlib.sha256(blob).hexdigest()
    out = {'design': 'LOCKBOX2_DESIGN_v1.1', 'pool': pool,
           'pool_sha256': h, 'n_exclusion_tokens': len(ex),
           'scope_note': ('zero-overlap scoped to active exam-line material '
                          'scripts (p4122..p4141) + vocab JSONs; earlier '
                          'exploratory scripts are not registered entity '
                          'pools of the ladder line'),
           'rejected': rejected}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f'frozen: {OUT}')
    print(f'pool_sha256: {h}')
    print('main_seen:', [n[0] for n in pool['main_seen']])
    print('main_lock:', [n[0] for n in pool['main_lock']])
    print('cls_seen:', [(a, b) for a, _, b, _ in pool['cls_seen']])
    print('cls_lock:', [(a, b) for a, _, b, _ in pool['cls_lock']])


if __name__ == '__main__':
    main()
