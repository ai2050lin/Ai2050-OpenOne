"""Reconcile three within-UK workbook spellings without changing the frozen research join."""
from datetime import datetime, timezone
from pathlib import Path

import choice_palette_triangulation as study

MAP={'fireengine':'fire engine','handgrenade':'hand grenade','stopsign':'stop sign'}
ORIGINAL=study.count_votes


def aligned_tables(path):
    tables=ORIGINAL(path)
    uk={r['name'].casefold() for r in study.lines(study.D/'questions.jsonl')}
    keys=set(tables[0])
    assert uk-keys==set(MAP) and keys-uk==set(MAP.values())
    for table in (tables[0],tables[1],tables[2],tables[3]):
        for csv_word, workbook_word in MAP.items():
            assert csv_word not in table and csv_word==workbook_word.replace(' ','')
            if workbook_word in table:
                table[csv_word]=table.pop(workbook_word)
    assert set(tables[0])==set(tables[3])==uk
    return tables


if __name__=='__main__':
    study.save(study.D/'source-alignment-amendment.json',dict(
        timestamp=datetime.now(timezone.utc).isoformat(),code=study.file_sha(Path(__file__)),
        original=study.file_sha(study.ENTRY),locked_identity=study.file_sha(study.D/'identity-join.jsonl'),
        source_columns=MAP,output_before_repair=(study.D/'case_results.jsonl').exists(),
        observation='First attempt stopped before artifact emission on the literal key fireengine. Comparing word-only columns exposed three uniquely whitespace-different within-UK keys. No German/English pair, family, condition, word spelling used in prompts, assessment or threshold changed.',
    ))
    study.count_votes=aligned_tables
    study.score()
