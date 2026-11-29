"""Join a frozen species reference to original prompts, fields and any recorded edits."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from congeneric_flower_material import DATA, OUT, ROOT
from deploy.storage_policy import checked_dir

EXTENSION = OUT / 'congeneric-colour-extension.sqlite3'


def build(work, questions, results, field_location, run):
    checked_dir(OUT, 32 * 2**20, operation='同属花色原题索引')
    panel = json.loads((OUT / 'panel.json').read_bytes())
    target = EXTENSION.with_suffix('.building')
    if target.exists():
        raise ValueError(f'检查未完成的索引 {target}')
    with closing(sqlite3.connect(target)) as con, closing(sqlite3.connect((DATA / 'object-colour.sqlite3').as_uri() + '?mode=ro', uri=True)) as ref:
        con.executescript("""
            CREATE TABLE aliases(entity TEXT PRIMARY KEY, scientific TEXT UNIQUE COLLATE NOCASE,
                common TEXT UNIQUE COLLATE NOCASE, usda TEXT UNIQUE, genus TEXT, flower TEXT, sources TEXT);
            CREATE TABLE questions(run TEXT, case_id TEXT, entity TEXT REFERENCES aliases, task TEXT, route TEXT,
                layout INTEGER, card TEXT, stage TEXT, prompt TEXT, expected TEXT, answer TEXT, eos INTEGER,
                missing TEXT, native_file TEXT, native_row INTEGER, token_position INTEGER, token_id INTEGER,
                replay TEXT, intervention TEXT, missing_intervention TEXT, PRIMARY KEY(run,case_id));
            CREATE INDEX entity_cases ON questions(entity,task,route,stage);
        """)
        con.execute('PRAGMA foreign_keys=ON')
        for stage, species in panel:
            for item in species:
                name = item['noun']
                entity = 'flower:' + name
                assert ref.execute('SELECT 1 FROM entities WHERE id=?', (entity,)).fetchone()
                con.execute('INSERT INTO aliases VALUES(?,?,?,?,?,?,?)', (entity, name, item['alias'], item['code'],
                    item['family_id'], item['color'], json.dumps(item['refs'], ensure_ascii=False)))
        replay = (work / 'object-source-3d.html').relative_to(ROOT).as_posix()
        for r in results:
            ident = r['case_id']
            q = questions[ident]
            loc = field_location.get(ident)
            arm = r.get('intervention')
            con.execute('INSERT INTO questions VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (run, ident, 'flower:' + q['noun'], q['task'], q['mode'], q['frame'], q['card'], q['stage'],
                 q['prompt'], q['expected'], r.get('output'), r.get('eos'), r.get('missing'),
                 loc[0] if loc else None, loc[1] if loc else None, len(q['input_ids'])-1, q['input_ids'][-1],
                 replay, json.dumps(arm, ensure_ascii=False) if arm else None, r.get('missing_intervention')))
        assert not con.execute('PRAGMA foreign_key_check').fetchall()
        assert con.execute('PRAGMA quick_check').fetchone()[0] == 'ok'
        assert con.execute('SELECT count(*) FROM questions WHERE native_file IS NOT NULL').fetchone()[0] == len(field_location)
        assert con.execute('SELECT count(*) FROM questions WHERE missing IS NOT NULL AND native_file IS NOT NULL').fetchone()[0] == 0
        con.commit()
    target.replace(EXTENSION)
