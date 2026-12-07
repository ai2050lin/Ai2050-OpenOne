"""Derive anonymous sighted-group vote totals from the public Wang et al. workbook."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile

from openpyxl import load_workbook


EXPECTED_ZIP_SHA256 = 'f6cf6415b00e647b98b29d56e434e3038e3d5170e1556fec687ef1a61068f88b'
EXPECTED_BOOK_SHA256 = '7b8da6a9a322d61e6b92eec22a67c761516c186be4629202788ee3b4abe4f5e0'
WORKBOOK = 'Edata&BehavRating/BehavioralRatingData.xlsx'
TAB = 'object_color_name_generation'


def tally(values):
    first, mentions = Counter(), Counter()
    for value in values:
        colours = [v.strip().lower() for v in value.split('\\')]
        if not all(re.fullmatch('[a-z]+', v) for v in colours):
            raise ValueError('Missing or malformed response')
        first[colours[0]] += 1
        mentions.update(set(colours))
    (winner, count), *runners = first.most_common()
    runner = runners[0][1] if runners else 0
    n = sum(first.values())
    return {'denominator':n, 'ranked_first_hue_votes':dict(first), 'all_listed_hue_mentions':dict(mentions),
            'modal_first_hue':winner, 'modal_first_votes':count,
            'runner_up_hues':[c for c, k in runners if k == runner], 'runner_up_first_votes':runner,
            'passes_numeric_vote_gate':5 * count >= 3 * n and 5 * (count - runner) >= n}


def extract(path):
    if sha256(path.read_bytes()).hexdigest() != EXPECTED_ZIP_SHA256:
        raise ValueError('Different author data package')
    with ZipFile(path) as data:
        workbook_bytes = data.read(WORKBOOK)
    if sha256(workbook_bytes).hexdigest() != EXPECTED_BOOK_SHA256:
        raise ValueError('Different embedded workbook')
    workbook = load_workbook(BytesIO(workbook_bytes), read_only=True, data_only=True)
    try:
        source = list(workbook[TAB].values)
    finally:
        workbook.close()
    names = source[0][1:25]
    sighted = [row for row in source[1:] if isinstance(row[0], str) and re.fullmatch(r'S\d+', row[0])]
    if len(sighted) != 14 or len(set(names)) != 24:
        raise ValueError('Unexpected reference cohort or stimulus count')
    by_subject = defaultdict(list)
    for row in sighted:
        by_subject[row[0]].append(row)
    duplicates = [rows for rows in by_subject.values() if len(rows) > 1]
    if len(duplicates) != 1 or len(duplicates[0]) != 2:
        raise ValueError('Unexpected sighted ID collisions')
    duplicate = duplicates[0]
    unique = [rows[0] for rows in by_subject.values() if len(rows) == 1]
    scenarios = {'all_reported_rows':sighted, 'one_id_keep_earlier_row':unique + duplicate[:1],
                 'one_id_keep_later_row':unique + duplicate[1:], 'unambiguous_ids_only':unique}
    records = []
    for column, name in enumerate(names, 1):
        tallies = {key:tally([row[column] for row in rows]) for key, rows in scenarios.items()}
        robust = all(row['passes_numeric_vote_gate'] for row in tallies.values())
        robust = robust and len({row['modal_first_hue'] for row in tallies.values()}) == 1
        records.append({'name_in_authors_table':name, 'column_1_based':column + 1, 'tallies':tallies,
                        'passes_all_duplicate_handling_scenarios':robust})
    return {'schema':'wang_2020_aggregate_sighted_first_colour.v1', 'doi':'10.1016/j.neuron.2020.04.010',
            'zip_sha256':EXPECTED_ZIP_SHA256, 'workbook_sha256':EXPECTED_BOOK_SHA256, 'sheet':TAB,
            'source_cell_scope':'Header B1:Y1, cohort and responses A15:Y28, verified from group prefix',
            'cohort':'14 sighted rows for native Mandarin speakers, 13 distinct subject IDs with one duplicated ID',
            'duplicate_id_rows_with_different_answers':duplicate[0][1:25] != duplicate[1][1:25],
            'source_encoding':'colour strings separated by backslash. Authors instructed listing in order of relevance. First entry used as first-listed, not unprompted English or a model output.',
            'records':records}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    print(json.dumps(extract(args.archive), ensure_ascii=False, indent=2))
