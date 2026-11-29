"""Qualify repeated sentinel row IDs by archive while preserving all frozen operations."""
from pathlib import Path
from unittest.mock import patch

import numpy as np

import object_colour_route_dose as dose
from object_colour_route_readiness import D, TRAIN, TRANSFER, file_sha, lines, read, save


def main():
    discovery = {q['case_id']: q for q in lines(D / 'discovery-questions.jsonl')}
    older = {q['case_id']: q for q in lines(D / 'questions.jsonl')}
    overlap = discovery.keys() & older.keys()
    assert len(overlap) == 4 and all(older[k]['anchor'] for k in overlap)
    assert all(discovery[k]['input_ids'] == older[k]['input_ids'] and discovery[k]['id'] == older[k]['id'] for k in overlap)
    alias = {k: '3268-anchor:' + k for k in overlap}
    original_load = dose.load_panel
    saved = {}
    family_to_noun = {q['family']: q['id'] for q in discovery.values()}
    assert len(family_to_noun) == len(set(family_to_noun.values())) == 53
    assert not family_to_noun.keys() & {q['family'] for q in older.values() if not q['anchor']}

    def json_record(path):
        record = read(path)
        if path == TRANSFER / 'material.json':
            assert set(record['training']) == family_to_noun.keys()
            return record | dict(training=[family_to_noun[f] for f in record['training']])
        return record

    def rows(path):
        values = lines(path)
        if path in (D / 'questions.jsonl', TRANSFER / 'case_results.jsonl'):
            adapted = []
            for r in values:
                if 'condition' not in r:
                    r = r | dict(condition=r['arm'])
                if r['case_id'] in alias:
                    r = r | dict(case_id=alias[r['case_id']], archived_case_id=r['case_id'])
                adapted.append(r)
            return adapted
        return values

    def load(folder, questions, parent):
        if parent == TRAIN:
            f, a = original_load(folder, questions, parent)
            saved.update({k:(f[k], a[k]) for k in alias})
            return f, a
        normalized = [q | dict(case_id=q['archived_case_id']) if 'archived_case_id' in q else q for q in questions]
        f, a = original_load(folder, normalized, parent)
        for k in f.keys() & alias.keys():
            original, previous = saved[k]
            assert all(np.array_equal(f[k]['values'][n], original['values'][n]) for n in dose.FIELDS)
            assert all(a[k][n] == previous[n] for n in ('output', 'generated_ids', 'first_id', 'eos'))
        return ({alias.get(k,k):v for k,v in f.items()}, {alias.get(k,k):v for k,v in a.items()})

    seal = read(D / 'freeze.json')
    save(D / 'case-identity-amendment.json', dict(reason='Qualify the four exact duplicate sentinel review IDs by archive. The frozen loader evaluated the condition key even when arm existed, so copy arm to the missing condition key in memory. The discovery manifest training entries are family keys, while the donor table uses noun keys. Map through the archived 53-member one-to-one relationship and verify family disjointness. Prior attempts stopped before donor comparisons.',
        adapter=file_sha(Path(__file__)), code=seal['code'], source_questions=seal['evaluation'], aliases=alias,
        training_family_map=family_to_noun,
        effects='No behavior, pairing, numeric threshold, mathematical operation or original archived case ID changes.'))
    with patch.object(dose, 'lines', rows), patch.object(dose, 'load_panel', load), patch.object(dose, 'read', json_record):
        dose.measure()


if __name__ == '__main__':
    main()
