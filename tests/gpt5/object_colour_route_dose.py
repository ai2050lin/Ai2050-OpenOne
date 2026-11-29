"""Check pair geometry and BF16-delivered early writes without running the model."""
from collections import Counter, defaultdict
import time

import numpy as np

from object_colour_route_readiness import D, ENTRY, MODEL, TRAIN, TRANSFER, digest, file_sha, lines, read, save, write_lines


ARMS = ('word', 'color')
FIELDS = ('before20', 'write20', 'after20')


def widen(words):
    return (words.astype(np.uint32) << 16).view(np.float32)


def bf16(value):
    bits = np.asarray(value, dtype=np.float32).view(np.uint32)
    assert np.all(np.isfinite(value))
    return ((bits + np.uint32(32767) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def norm(value):
    return float(np.linalg.norm(value.astype(np.float64)))


def delivered(origin, direction):
    return widen(bf16(origin + direction)) - origin


def sham_at(origin, actual):
    rotation = np.roll(actual, 173)
    rotation[::2] *= -1
    target = norm(actual)
    scale = np.float32(1)
    best = np.zeros_like(actual)
    for _ in range(3):
        trial = delivered(origin, rotation * scale)
        step = norm(trial)
        if abs(step - target) < abs(norm(best) - target):
            best = trial
        if step > 0:
            scale *= np.float32(target / step)
    return best


def load_panel(folder, questions, parent):
    wanted = {q['case_id'] for q in questions}
    fields = {}
    prefix = folder.relative_to(parent).as_posix()
    manifest = read(folder / 'native.json')
    assert manifest['exact'] and tuple(manifest['positions'])[1] == 'last name token'
    assert manifest['weights'] == read(parent / 'protocol.json')['acquisition']['model_snapshot']
    meta = read(D / 'history.json')['parents'][parent.name]
    for n, h in manifest['files'].items():
        key = n if folder == parent else prefix + '/' + n
        assert h == meta['files'][key] == file_sha(folder / n)
        with np.load(folder / n, allow_pickle=False) as z:
            for j, case in enumerate(z['ids'].tolist()):
                if case in wanted:
                    assert case not in fields
                    native = {k: z[k][j].copy() for k in FIELDS}
                    assert all(a.dtype == np.uint16 and a.shape == (4, 5120) for a in native.values())
                    fields[case] = dict(values=native, file=key, sha=h, row=j, run=meta['run'])
    answers = {r['case_id']: r for r in lines(folder / 'native-answers.jsonl') if r['case_id'] in wanted}
    assert fields.keys() == answers.keys() == wanted
    return fields, answers


def geometry(q):
    ids, span = q['input_ids'], q['span']
    end = q['answer_position'] if 'answer_position' in q else len(ids) - 1
    request = q['request_position']
    assert span == list(range(span[0], span[-1] + 1))
    assert span[-1] < request < end == len(ids) - 1 and q['sites'] == [span[0] - 1, span[-1], span[-1] + 1, end]
    assert ids[request] == {'word': 3409, 'color': 1894}[q.get('arm', q['condition'])]
    return q['category'], tuple(span), request, end, tuple(ids[:span[0]]), tuple(ids[span[-1] + 1:])


def compare(q, donor, native, vectors, arrays):
    a, b = [native[r['case_id']]['values'] for r in (q, donor)]
    r, w, y = [widen(a[k][1]) for k in FIELDS]
    dw = widen(b['write20'][1])
    replaced = widen(bf16(r + dw))
    actual = replaced - y
    control = sham_at(y, actual)
    naive = widen(bf16(y + (dw - w)))
    dose, sham = norm(actual), norm(control)
    tolerance = 0.01 if dose < 0.01 else 0.10 * dose
    cosine = float(np.dot(actual.astype(np.float64), control.astype(np.float64)) / (dose * sham)) if dose * sham else None
    name = q['case_id']
    vectors[name] = dict(donor=donor['case_id'], donor_name=donor['noun'],
        target=q['expected'], donor_target=donor['expected'], native_mlp_norm=norm(w),
        donor_mlp_norm=norm(dw), dose=dose, rotated_dose=sham, tolerance=tolerance,
        ratio=sham / dose if dose else None, cosine=cosine, matched=abs(dose - sham) <= tolerance and dose > 0,
        naive_different=int(np.count_nonzero(bf16(naive) != bf16(replaced))), naive_error=norm(naive - replaced),
        native_colours_differ=q['expected'] != donor['expected'])
    arrays[name] = np.stack([r, w, y, dw, actual, control, naive - replaced])


def measure():
    started = time.monotonic()
    lock = read(D / 'freeze.json')
    plan = read(D / 'protocol.json')
    assert read(D / 'registration.json')['state'] == 'running'
    assert digest(plan) == read(D / 'preflight.json')['plan_sha256']
    assert plan['analysis']['selection']['freeze'] == file_sha(D / 'freeze.json')
    assert all(file_sha(ENTRY.with_name(n)) == h for n, h in lock['code'].items())
    assert lock['evaluation'] == file_sha(D / 'questions.jsonl') and lock['discovery'] == file_sha(D / 'discovery-questions.jsonl')
    assert lock['tokenizer'] == file_sha(MODEL / 'tokenizer.json') and lock['history'] == file_sha(D / 'history.json')
    training, older = lines(D / 'discovery-questions.jsonl'), lines(D / 'questions.jsonl')
    qq = training + older
    with (D / 'output.log').open('a', encoding='utf-8', buffering=1) as log:
        print('复核三套原场，进度 0 / 3', file=log, flush=True)
        native, answers = load_panel(TRAIN, training, TRAIN)
        for i, arm in enumerate(ARMS, 1):
            f, a = load_panel(TRANSFER / arm, [q for q in older if q['arm'] == arm], TRANSFER)
            assert not (f.keys() & native.keys())
            native.update(f)
            answers.update(a)
            print(f'已复核 {i + 1} / 3 原场，{time.monotonic() - started:.1f} 秒', file=log, flush=True)
        original = {r['case_id']: r for r in lines(TRANSFER / 'case_results.jsonl')}
        for q in older:
            a, old = answers[q['case_id']], original[q['case_id']]
            assert q['input_ids'] == old['input_ids'] and a['output'] == old['output']
            assert a['first_id'] == old['first'] and a['generated_ids'] == old['generated'] and a['eos'] == old['eos']
        replay = {}
        for q in qq:
            case = q['case_id']
            fields = native[case]['values']
            a, b = [widen(fields[k]) for k in ('before20', 'write20')]
            replay[case] = np.array_equal(bf16(a + b), fields['after20'])
        assert all(replay.values())
        table = defaultdict(dict)
        for q in qq:
            if q.get('anchor'):
                continue
            key = q['id']; arm = q.get('arm', q['condition'])
            assert arm not in table[key]
            table[key][arm] = q
        equality = {}
        for key, item in table.items():
            word, color = [item[a] for a in ARMS]
            change = [i for i, (x, y) in enumerate(zip(word['input_ids'], color['input_ids'], strict=True)) if x != y]
            assert change == [word['request_position']] == [color['request_position']]
            wp, cp = [native[q['case_id']]['values'] for q in (word, color)]
            assert geometry(word)[:5] == geometry(color)[:5]
            equality[key] = dict(prefix_end=word['request_position'] - 1,
                positions=word['sites'][:3], fields={k: bool(np.array_equal(wp[k][:3], cp[k][:3])) for k in FIELDS})
        assert len(equality) == 95 and all(all(x['fields'].values()) for x in equality.values())

        material = read(TRANSFER / 'material.json')
        discover = set(material['training'])
        assert discover == {q['id'] for q in training} and not discover.intersection(material['held'])
        groups = defaultdict(list)
        for key in discover:
            groups[tuple(geometry(table[key][a]) for a in ARMS)].append(key)
        discovery_pairs = []
        for members in groups.values():
            order = sorted(members, key=lambda key: digest([3276, key]))
            discovery_pairs.extend(zip(order[::2], order[1::2]))
        pairs = {'discovery': sorted(discovery_pairs), 'historical': material['pairs']}
        vectors, arrays, outcomes = {}, {}, []
        for panel, seq in pairs.items():
            assert len({k for pair in seq for k in pair}) == len(seq) * 2
            for lft, rgt in seq:
                x, y = [table[k] for k in (lft, rgt)]
                assert x['color']['family'] != y['color']['family']
                shape_ok = all(geometry(x[a]) == geometry(y[a]) for a in ARMS)
                row = dict(panel=panel, ids=[lft, rgt], names=[x['color']['noun'], y['color']['noun']], geometry=shape_ok,
                    colours=[x['color']['expected'], y['color']['expected']])
                if shape_ok:
                    for q, donor in ((x['color'], y['color']), (y['color'], x['color'])):
                        compare(q, donor, native, vectors, arrays)
                    d = [vectors[entry['color']['case_id']] for entry in (x, y)]
                    row.update(matched=all(t['matched'] for t in d), dose=[t['dose'] for t in d],
                        natural_colour=[answers[entry['color']['case_id']]['output'] for entry in (x, y)],
                        natural_word=[answers[entry['word']['case_id']]['output'] for entry in (x, y)],
                        report_both_reference=all(answers[entry['color']['case_id']]['correct'] for entry in (x, y)))
                outcomes.append(row)
        by_arm = {item[a]['case_id']: item['color']['case_id'] for item in table.values() for a in ARMS}
        original_rows = []
        for q in qq:
            case = q['case_id']; src = native[case]; a = answers[case]
            pristine = src['values']['after20'][1]
            evidence = vectors.get(by_arm.get(case))
            original_rows.append(q | dict(output=a['output'], eos=a['eos'], generated=a['generated_ids'], first_id=a['first_id'],
                model_measured=True, prefix_agreement=equality.get(q['id']) if not q.get('anchor') else None,
                original=dict(file=src['file'], sha=src['sha'], row=src['row'], run=src['run'], name_token=q['span'][-1],
                    bf16_values=pristine[:4].tolist(), value=widen(pristine[:4]).tolist()),
                cpu_early_assessment=evidence, late_native=None, causal_output=None))
        write_lines(D / 'case_results.jsonl', original_rows)
        write_lines(D / 'pairs.jsonl', outcomes)
        layout = sorted(arrays)
        assert layout
        np.savez_compressed(D / 'b20-dose-fields.npz', ids=layout, vectors=np.stack([arrays[k] for k in layout]))
        summary = {}
        for panel in pairs:
            counts = Counter()
            for row in (r for r in outcomes if r['panel'] == panel):
                counts['fixed_pairs'] += 1
                counts['geometry'] += row['geometry']
                counts['matched'] += row.get('matched', False)
                counts['matched_reference_different'] += row.get('matched', False) and len(set(row['colours'])) == 2
                counts['matched_reference_different_and_answered'] += row.get('matched', False) and len(set(row['colours'])) == 2 and row['report_both_reference']
            summary[panel] = dict(counts)
        ratios = [v['ratio'] for v in vectors.values() if v['ratio'] is not None]
        cosines = [abs(v['cosine']) for v in vectors.values() if v['cosine'] is not None]
        results = dict(registered=read(D / 'registration.json')['id'], identical_prefix_families=len(equality),
            bf16_native_additions=len(qq) * 4 * 5120, exact_old_questions=len(older), total_rows=len(qq),
            pairs=summary, assessed_directions=len(vectors), dose_checks=Counter(str(v['matched']) for v in vectors.values()),
            dose_ratio_range=[min(ratios), max(ratios)] if ratios else None,
            maximum_absolute_sham_cosine=max(cosines) if cosines else None,
            naive_coordinates_wrong=sum(v['naive_different'] for v in vectors.values()),
            naive_all_coordinates=len(vectors) * 5120, maximum_naive_error=max(v['naive_error'] for v in vectors.values()),
            late_native_QKVO_from_request=False, measured_joint_trajectory=False, new_gpu_forwards=0,
            axes=['post_attention', 'original_mlp', 'original_after_mlp', 'donor_mlp', 'delivered', 'rotate_control', 'naive_minus_exact'])
        save(D / 'conclusion.json', results)
        print(results, file=log, flush=True)
        print(results, flush=True)
