"""Verify the two-row stimulus, source trials, output tokens and native replay; index by accession."""
from collections import Counter,defaultdict
from contextlib import closing
from pathlib import Path
import json
import re
import sqlite3
import sys
import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'deploy/storage_policy.json').is_file())
sys.path[:0]=[str(ROOT/'tests/gpt5'),str(ROOT)]
from fruit_history_sources import PARENT,OUT,read
from fruit_history_match import OLD,DEST,rows
from deploy.storage_policy import checked_dir
from deploy.test_archive_client import save
from shared.dist_protocol.test_archive import digest,file_sha

DB=OUT/'history-lookup.sqlite3'

def verify_material():
    from transformers import AutoTokenizer
    import fruit_history_qwen as model
    tok=AutoTokenizer.from_pretrained(model.B.MODEL,local_files_only=True)
    inputs=rows(OUT/'questions.jsonl');pairs=read(DEST/'pairs-before-outcomes.json')
    src={r['case_id']:r for r in rows(PARENT/'questions.jsonl')}
    names={r['id']:r['name'] for r in rows(OLD/'accessions.jsonl')}
    assert len(src)==3037 and len(inputs)==len({q['case_id'] for q in inputs})==1728
    aliases={};split={};used=set();by_obj={}
    for pair in pairs:
        here=pair['members']
        assert len({v['crop'] for v in here})==len({v['experiment'] for v in here})==len({v['early'] for v in here})==1
        assert len({v['prior'] for v in here})==2
        for m in here:
            assert m['id'] not in used and m['alias'] not in aliases;aliases[m['alias']]=pair['stage'];used.add(m['id'])
            assert split.setdefault(m['experiment'],pair['stage'])==pair['stage']
            by_obj[m['id']]=m
            histories=[r for r in src.values() if r['id']==m['id'] and r['year']<m['year']]
            last=max(r['year'] for r in histories)
            assert {r['case_id'] for r in histories if r['year']==last}==set(m['prior_rows'])
            for k in m['prior_rows']:
                assert src[k]['late']['colour']==m['prior'] and src[k]['year']<min(v['year'] for v in here)
    group=defaultdict(list)
    for q in inputs:
        m=by_obj[q['id']]
        assert q['actual']==src[m['case_id']]['late']['colour'] and q['own']==m['prior'] and set(q['history_cases'])==set(m['prior_rows'])
        assert tok.encode(q['actual_input'],add_special_tokens=False)==q['input_ids']
        ids=q['input_ids']
        decode=lambda part:tok.decode([ids[i] for i in q['spans'][part]]).strip(' \n')
        assert decode('query')==q['id']
        if q['supplied']:
            decoded={}
            for j in (0,1):decoded[decode('id'+str(j))]=decode('value'+str(j))
            assert decoded[q['id']]==q['supplied'] and sorted(decoded.values())==sorted((q['own'],q['other']))
            group[q['family_id'],q['frame']].append(q)
    for batch in group.values():
        assert len(batch)==8 and len({len(q['input_ids']) for q in batch})==1
        assert len({tuple(sorted(q['input_ids'])) for q in batch if q['member']==0})==1
    save(OUT/'source-verification.json',dict(questions=len(inputs),pairs=len(pairs),unique_accessions=len(used),current_trials=len(split),unique_known_names=sum(bool(names[k]) for k in used),paired_permutations=len(group)*8,matched_sets=len(group),pair_sha=digest(pairs),verified_sources='Exact older source cells; no year overlap within pairs. Model-held field outcomes were previously public.'))

def review(w):
    from transformers import AutoTokenizer
    import fruit_history_qwen as model
    checked_dir(OUT,150*2**20,operation='真实品系颜色逐物审计和三维')
    tok=AutoTokenizer.from_pretrained(model.B.MODEL,local_files_only=True)
    end=read(Path(model.B.MODEL)/'generation_config.json')['eos_token_id'];end=set(end if isinstance(end,list) else [end])
    qs={q['case_id']:q for q in rows(w/'questions.jsonl')};rs={r['case_id']:r for r in rows(w/'case_results.jsonl')}
    assert qs.keys()==rs.keys();result=read(w/'conclusion.json')
    reserved='behavior' in result
    frozen=OUT/'native-reserve/questions.jsonl' if reserved else OUT/'questions.jsonl'
    assert result['state']=='completed' and file_sha(frozen)==file_sha(w/'questions.jsonl')
    db=w/'history-lookup.sqlite3' if reserved else DB
    html=(w/'object-source-3d.html').read_text(encoding='utf8')
    tag=re.search(r'<script type="application/json" id="data">(.*?)</script>',html,re.S);obj=json.loads(tag[1]);views={r['id']:r for r in obj['rows']};units=obj['units']
    assert views.keys()==qs.keys()
    loc={};count=0;examples=[];selected_unknown=False;case_index=[]
    for f in sorted(w.glob('*-B39.npz')):
        with np.load(f,allow_pickle=False) as a:
            ids=list(map(str,a['ids']))
            for name in ('post','y'):assert a[name].shape==(len(ids),5120)
            for name in 'gua':
                values=a[name];assert values.shape==(len(ids),17408) and values.dtype==np.uint16
                displayed=(values[:,units].astype('<u4')<<16).view('<f4')
                assert np.array_equal(displayed,np.array([views[i]['field'][name] for i in ids]))
                count+=displayed.size
            for i,k in enumerate(ids):
                assert k not in loc;loc[k]=(f.name,i)
    names={r['id']:r.get('name') for r in rows(OLD/'accessions.jsonl')}
    provenance={r['case_id']:r for r in rows(PARENT/'questions.jsonl')}
    for k,q in qs.items():
        r=rs[k];view=views[k];assert view['p']==len(q['input_ids'])-1 and view['token']==q['input_ids'][-1] and view['input']==q['prompt']
        if k in loc:
            ids=r['generated_ids'];assert r['eos']==(ids[-1] in end) and ids[0]==r['first_token_id']
            assert view['text']==r['output']==tok.decode(ids[:-1] if r['eos'] else ids,skip_special_tokens=False) and view['ids']==ids
            if q['arm']=='linked' and not q['order'] and not q['frame'] and len(examples)<10:
                if not examples or q['actual']!=q['own'] or r['output']!=q['own']:
                    examples.append(dict(case=k,accession=q['id'],crop=provenance[q['parent_case']]['crop'],year=q['year'],old=q['own'],other=q['other'],real=q['actual'],answer=r['output']))
        else:assert view['missing']==r['missing'] and r['missing'] and view['field'] is None
        original=provenance[q['parent_case']]
        detail=dict(earlier=[provenance[i] for i in q['history_cases']],later=original,spans=q['spans'],stage=q['stage'],member=q['member'],arm=q['arm'],order=q['order'],frame=q['frame'],prior=q['own'],alternative=q['other'],provided=q['supplied'],true_later=q['actual'],file=loc.get(k),question=q['prompt'],answer=r.get('output'),ids=r.get('generated_ids'),missing=r.get('missing'),position=view['p'],token=view['token'])
        detail['intervention']=r.get('intervention')
        detail['missing_intervention']=r.get('missing_intervention')
        detail['replay']=(w.resolve()/'verified-history-3d.html').relative_to(ROOT).as_posix()
        case_index.append((q['id'],names[q['id']],k,result['run'],json.dumps(detail,ensure_ascii=False)))
        view.update(provided=q['supplied'],prior=q['own'],actual=q['actual'],trial=q['trial'],older=q['history_cases'],source_tokens=q['spans'],native=loc.get(k))
    assert len(loc)==result['measured']
    gates={'reserve':result['behavior']} if reserved else result['gates']
    for stage,gate in gates.items():
        assert model.gate([r for r in rs.values() if r.get('stage')==stage and not r.get('missing')])==gate
    new=html[:tag.start(1)]+json.dumps(obj,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')+html[tag.end(1):]
    new=new.replace("'参考 '+r.expected+", "'表内目标 '+(r.provided??'无')+'　往年实测 '+r.prior+'　后年实测 '+r.actual+")
    new=new.replace('tokens:r.ids,intervention:', '本次试验:r.trial,历史观测:r.older,原生文件与行:r.native,来源与提问位置:r.source_tokens,tokens:r.ids,intervention:').replace('物体常识色与档案色','品种历史与后年果色').replace('真实物体与档案色','真实品种往年观测')
    (w/'verified-history-3d.html').write_text(new,encoding='utf8')
    path=db.with_suffix('.building')
    assert not path.exists()
    with closing(sqlite3.connect(path)) as c:
        c.executescript('CREATE TABLE cases(id TEXT COLLATE NOCASE,name TEXT COLLATE NOCASE,case_id TEXT PRIMARY KEY,run TEXT,detail TEXT);CREATE INDEX ix ON cases(id);CREATE INDEX ix_name ON cases(name);')
        c.executemany('INSERT INTO cases VALUES(?,?,?,?,?)',case_index);c.commit();assert c.execute('pragma quick_check').fetchone()[0]=='ok'
    path.replace(db)
    save((w if reserved else OUT)/'native-verification.json',dict(measured=len(loc),prepared=len(qs),raw_values_checked=count,width=17408,displayed_group=len(units),examples=examples,index_sha=file_sha(db)))
    if reserved:save(OUT/'reserved-replay.json',dict(database=db.resolve().relative_to(ROOT).as_posix(),run=result['run']))

def lookup(term):
    if not DB.is_file():return
    indexes=[DB]
    if (OUT/'reserved-replay.json').is_file():indexes.append(ROOT/read(OUT/'reserved-replay.json')['database'])
    for db in indexes:
      with closing(sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)) as c:
        byobj=defaultdict(list)
        for obj,name,key,run,j in c.execute('SELECT * FROM cases WHERE id=? OR name=? ORDER BY case_id',(term,term)):
            byobj[obj,name,run].append(dict(case_id=key,**json.loads(j)))
        for (obj,name,run),cases in byobj.items():
            print(json.dumps(dict(entity=dict(id=obj,name=name),run=run,questions=cases,study='real-cultivar-prior-trial-retrieval.v1'),ensure_ascii=False))

if __name__=='__main__':
    if sys.argv[1]=='material':verify_material()
    elif sys.argv[1]=='review':review(Path(sys.argv[2]))
    elif sys.argv[1]=='lookup':lookup(sys.argv[2])
