"""Verify the probability frame, replay original values and link every frozen prompt to its result."""
from collections import Counter,defaultdict
from pathlib import Path
import base64
import gzip
import json
import shutil
import sqlite3
import sys
import zlib
import numpy as np
from scipy.special import softmax
from flower_population_panel import ROOT,OUT,BASE,COLORS,read,rows,file_sha,save,checked_dir

def lookup(term):
    db=OUT/'population-lookup.sqlite3'
    with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True) as c:
        c.row_factory=sqlite3.Row
        for r in c.execute('SELECT * FROM species WHERE scientific=? COLLATE NOCASE OR common=? COLLATE NOCASE',(term,term)):
            ans=[dict(q) for q in c.execute('SELECT id,display,expected,answer,missing,run,replay FROM questions WHERE name=?',(r['scientific'],))]
            print(json.dumps(dict(entity=dict(r),questions=ans),ensure_ascii=False))

def verify_frame(panel):
    mat=read(OUT/'material.json');assert file_sha(OUT/'frame.jsonl.gz')==mat['frame_sha']
    counts=Counter();cells=defaultdict(list);donors=set();selected={r['name']:r for r in panel};names=set();stages={}
    with gzip.open(OUT/'frame.jsonl.gz','rt',encoding='utf8') as src:
        for line in src:
            r=json.loads(line);n=r['name'];assert n not in names;names.add(n);counts[r['role']]+=1
            if r['role']=='reference donor':donors.add(n)
            if r['role']!='target':assert not r['chosen'];continue
            assert r['genus'] not in mat['old_genera'] and r['stage']==stages.setdefault(r['genus'],r['stage'])
            cells[r['cell']].append((n,r['inclusion'],r['representative']))
            assert bool(r['chosen'])==(n in selected)
    assert dict(counts)==mat['roles'] and not donors.intersection(selected) and len(names)==mat['population']
    for k,grp in cells.items():
        draw=sum(v[2] for v in grp);assert all(v[1]==draw/len(grp) for v in grp) and mat['cells'][k]==dict(n=len(grp),take=draw)
    for r in panel:assert set(r['spelling_neighbours'])<=donors and all(n.split()[0]!=r['genus'] for n in r['spelling_neighbours'])
    return mat

def variance(rs):
    groups=defaultdict(list)
    for r in rs:groups[r['cell']].append(r)
    total=sum(r['weight'] for r in rs);mean=sum(r['weight']*r['correct'] for r in rs)/total;var=0.
    for group in groups.values():
        n=len(group);N=n*group[0]['weight']
        if n==1:assert N==1;continue
        var+=(N/total)**2*(1-n/N)*np.var([int(r['correct']) for r in group],ddof=1)/n
    return [max(0.,mean-1.96*np.sqrt(var)),min(1.,mean+1.96*np.sqrt(var))]

def build(w):
    from flower_population_qwen import evaluate
    checked_dir(w,800*2**20,operation='复核调查权重、逐题生成、原生切片与三维')
    panel=read(OUT/'panel.json');m=verify_frame(panel);lookup_by={r['name']:r for r in panel}
    qs=rows(OUT/'questions.jsonl');rs=rows(w/'case_results.jsonl');out={r['case_id']:r for r in rs};rep=read(w/'conclusion.json')
    assert len(qs)==len(out)==len(rs) and {q['case_id'] for q in qs}==set(out)
    assert sum('output' in r for r in rs)==rep['measured']
    for stage,test in rep['gates'].items():assert evaluate([r for r in rs if r['stage']==stage and 'output' in r])==test
    limits={k:0. for k in 'gua'};pointers={};last={};files=[];checked=0
    for fp in sorted(w.glob('*-B39.npz')):
        name=fp.stem+'-values.js';pack={}
        with np.load(fp) as z:
            ids=z['ids'].tolist();arrays={k:z[k] for k in 'gua'}
            for k,a in arrays.items():
                assert a.shape==(len(ids),17408) and a.dtype==np.uint16
                vals=(a.astype(np.uint32)<<16).view('f4');assert np.isfinite(vals).all();limits[k]=max(limits[k],float(abs(vals).max()))
            for i,case in enumerate(ids):
                assert case not in pointers and 'output' in out[case];pointers[case]=name;pack[case]={};last[case]={}
                for k,a in arrays.items():
                    native=a[i].astype('<u2',copy=False).tobytes();wire=base64.b64encode(zlib.compress(native,level=4)).decode();pack[case][k]=wire
                    assert zlib.decompress(base64.b64decode(wire))==native;checked+=len(native)//2
                    last[case][k]=float((a[i,-1:].astype(np.uint32)<<16).view('f4')[0])
        (w/name).write_text('globalThis.flowerParts['+json.dumps(name)+']='+json.dumps(pack,separators=(',',':'))+';',encoding='utf8');files.append(name)
    assert len(pointers)==rep['measured']
    db=w/'population-lookup.sqlite3';data=[]
    with sqlite3.connect(db) as conn:
        conn.executescript('CREATE TABLE IF NOT EXISTS species(scientific TEXT PRIMARY KEY,common TEXT,genus TEXT,grade TEXT,refs TEXT,stage TEXT,panel TEXT,weight REAL); CREATE TABLE IF NOT EXISTS questions(id TEXT PRIMARY KEY,name TEXT,display TEXT,prompt TEXT,expected TEXT,answer TEXT,missing TEXT,run TEXT,replay TEXT);')
        for r in panel:
            alias=(r['alias'] or {}).get('text');conn.execute('INSERT OR REPLACE INTO species VALUES(?,?,?,?,?,?,?,?)',(r['name'],alias,r['genus'],r['grade'],json.dumps(r['refs']),r['stage'],r['panel'],1/r['inclusion'] if r['panel']=='representative' else None))
        for q in qs:
            key=q['case_id'];r=out[key];ref=lookup_by[q['noun']];a=(ref['alias'] or {}).get('text');dist=q['distribution'].copy()
            if 'output' in r:
                assert r['first_token_id']==r['generated_ids'][0] and q['expected']==r['expected']
                dist['model']=softmax(r['color_scores']).tolist()
            data.append(dict(id=key,alias=a,refs=q['refs'],grade=q['grade'],prompt=q['prompt'],ids=q['input_ids'],positions=q['entity_tokens'],expect=q['expected'],dist=dist,answer=r.get('output'),eos=r.get('eos'),tokens=r.get('generated_ids'),file=pointers.get(key),missing=r.get('missing')))
            conn.execute('INSERT OR REPLACE INTO questions VALUES(?,?,?,?,?,?,?,?,?)',(key,q['noun'],q['display'],q['prompt'],q['expected'],r.get('output'),r.get('missing'),rep['run'],'population-3d.html#'+key))
        assert conn.execute('pragma quick_check').fetchone()[0]=='ok'
        assert conn.execute('select count(*) from questions where answer is not null').fetchone()[0]==rep['measured']
    shutil.copyfile(db,OUT/db.name)
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js';template=ROOT/'tests/gpt5/flower_population_replay.html'
    html=template.read_text(encoding='utf8').replace('/*__PLOTLY__*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',lib.with_suffix('.js.LICENSE.txt').read_text(encoding='utf8'))
    (w/'population-3d.html').write_text(html.replace('__PAYLOAD__',json.dumps(dict(rows=data,limits=limits,colors=COLORS),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')),encoding='utf8')
    x=next(q for q in qs if q['case_id'] in pointers and not out[q['case_id']]['correct']);a=x['case_id']
    b=next(q['case_id'] for q in qs if q['case_id'] in pointers and q['noun']!=x['noun'] and pointers[q['case_id']]!=pointers[a]);held=next((q['case_id'] for q in qs if q['case_id'] not in pointers),None)
    cis={};counter=defaultdict(list)
    for stage in rep['gates']:
        for f in (0,1):
            rr=[r for r in rs if r['stage']==stage and r['frame']==f and r['panel']=='representative' and r['form']=='latin']
            for grade in ('all','one source','corroborated'):
                cis[f'{stage}/{f}/{grade}']=variance([r for r in rr if grade=='all' or r['grade']==grade])
            for r in rr:
                if r['grade']=='corroborated':
                    genus=COLORS[int(np.argmax(r['distribution']['genus']))];kind='model_only' if r['correct'] and genus!=r['expected'] else ('genus_only' if not r['correct'] and genus==r['expected'] else '')
                    if kind:counter[kind].append(dict(name=r['noun'],frame=f,ref=r['expected'],answer=r['output'],genus=genus))
    save(w/'validation.json',dict(frame_population=m['population'],eligible=m['roles']['target'],samples=len(panel),bytes_verified_as_values=checked,measured=len(pointers),parts=files,example=a,peer=b,held=held,end_unit=last[a],color0=softmax(out[a]['color_scores']).tolist()[0],accuracy_design_ci95=cis,examples={k:v[:5] for k,v in counter.items()}))
    save(OUT/'work.json',dict(path=str(w.relative_to(ROOT)),run=rep['run']))
if __name__=='__main__':build(Path(sys.argv[1]).resolve(strict=True))
