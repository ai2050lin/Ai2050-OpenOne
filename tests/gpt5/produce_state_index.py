"""Read-only lookup from produce variety or accession to stage references and Qwen readings."""
from contextlib import closing
import gzip
import json
from pathlib import Path
import sqlite3
from produce_state_sources import OUT,ROOT
from deploy.storage_policy import checked_dir

DB=OUT/'produce-state.sqlite3'
def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(x) for x in p.read_bytes().splitlines()]

def build(w,external,locations):
    checked_dir(OUT,64*2**20,operation='按真实品种定位实测模型与跨年观测')
    p=DB.with_suffix('.building')
    if p.exists():raise ValueError('inspect incomplete index first')
    original=rows(OUT/'accessions.jsonl')+read(OUT/'ucr-reference.json')['items'];source=read(OUT/'cgn-sources.json')
    panel={r['id']:r for r in read(OUT/'panel.json')};allobj={r['id']:r for r in original}
    allobj.update({k:r for k,r in panel.items() if k not in allobj})
    model_run=read(w/'conclusion.json')['run'];physics_run=read(external/'conclusion.json')['run']
    with closing(sqlite3.connect(p)) as c:
        c.executescript("""
            PRAGMA foreign_keys=ON;
            CREATE TABLE objects(id TEXT PRIMARY KEY COLLATE NOCASE, name TEXT COLLATE NOCASE, crop TEXT, taxon TEXT,
                early TEXT, late TEXT, status TEXT, source TEXT, panel TEXT, stratum TEXT);
            CREATE INDEX by_name ON objects(name);
            CREATE TABLE trials(obj TEXT REFERENCES objects,experiment TEXT,source_fields TEXT,year INTEGER,
                PRIMARY KEY(obj,experiment));
            CREATE TABLE model_cases(run TEXT,case_id TEXT PRIMARY KEY,obj TEXT,task TEXT,frame INTEGER,stage INTEGER,
                prompt TEXT,expected TEXT,answer TEXT,generated TEXT,readout INTEGER,token INTEGER,object_positions TEXT,
                state_positions TEXT,native_file TEXT,native_row INTEGER,missing TEXT,edits TEXT,replay TEXT);
            CREATE INDEX model_by_obj ON model_cases(obj,task);
            CREATE TABLE external_predictions(run TEXT,case_id TEXT PRIMARY KEY,obj TEXT REFERENCES objects,
                experiment TEXT,year INTEGER,early TEXT,target TEXT,crop_only TEXT,crop_stage TEXT,identity TEXT,missing TEXT);
            CREATE INDEX forecasts_by_obj ON external_predictions(obj);
        """)
        for k,r in allobj.items():
            co=r.get('colors') or [None,None]
            url=r.get('source') or source[r['crop']]['page']
            c.execute('INSERT INTO objects VALUES(?,?,?,?,?,?,?,?,?,?)',(k,r['name'],r['crop'],' '.join(x for x in (r.get('genus'),r.get('species')) if x),*co,
                r.get('status') or ('paired reference' if all(co) else 'missing or ambiguous'),url,panel.get(k,{}).get('stage'),panel.get(k,{}).get('stratum')))
        years=read(OUT/'source-summary.json')['years']
        with gzip.open(OUT/'paired-source-cells.jsonl.gz','rt',encoding='utf8') as f:
            for line in f:
                q=json.loads(line);c.execute('INSERT INTO trials VALUES(?,?,?,?)',(q['id'],q['experiment'],json.dumps([q['early'],q['late']]),int(years[q['crop']][q['experiment']])))
        qs={q['case_id']:q for q in rows(w/'questions.jsonl')}
        for r in rows(w/'case_results.jsonl'):
            ident=r['case_id'];q=qs[ident];loc=locations.get(ident);trace='paired-state-3d.html' if q['task']=='paired' else 'all-prompts-reviewed.html'
            c.execute('INSERT INTO model_cases VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',(model_run,ident,q['obj'],q['task'],q['frame'],q['state'],q['prompt'],q['expected'],
                r.get('output'),json.dumps(r['generated_ids']) if 'generated_ids' in r else None,len(q['input_ids'])-1,q['input_ids'][-1],json.dumps(q['entity_tokens']),json.dumps(q['state_tokens']),
                (w/loc[0]).relative_to(ROOT).as_posix() if loc else None,loc[1] if loc else None,r.get('missing'),r.get('missing_intervention'),(w/trace).relative_to(ROOT).as_posix()))
        for r in rows(external/'case_results.jsonl'):
            c.execute('INSERT INTO external_predictions VALUES(?,?,?,?,?,?,?,?,?,?,?)',(physics_run,r['case_id'],r['id'],r['experiment'],r['year'],r['early'],r['target'],r.get('crop_only'),r.get('early_crop'),r.get('accession'),r.get('missing')))
        assert c.execute('PRAGMA quick_check').fetchone()[0]=='ok' and not c.execute('PRAGMA foreign_key_check').fetchall()
        assert c.execute('SELECT COUNT(*) FROM model_cases WHERE native_file IS NOT NULL').fetchone()[0]==len(locations)
        c.commit()
    p.replace(DB)

def lookup(name):
    if not DB.is_file():return
    with closing(sqlite3.connect(DB.resolve().as_uri()+'?mode=ro',uri=True)) as c:
        c.row_factory=sqlite3.Row
        for obj in c.execute('SELECT * FROM objects WHERE name=? OR id=? OR (name || " " || crop)=? COLLATE NOCASE',(name,name,name)):
            k=obj['id'];cases=[dict(r) for r in c.execute('SELECT * FROM model_cases WHERE obj=? ORDER BY task,frame,stage',(k,))]
            trials=[dict(v) for v in c.execute('SELECT * FROM trials WHERE obj=? ORDER BY year',(k,))]
            forecasts=[dict(v) for v in c.execute('SELECT * FROM external_predictions WHERE obj=? ORDER BY year',(k,))]
            print(json.dumps(dict(entity=dict(obj),source_observations=trials,historical_predictions=forecasts,questions=cases),ensure_ascii=False))
