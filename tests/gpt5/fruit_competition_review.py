"""Independent NumPy forward checks; joins exact material, per-token fields and retrieval outcomes."""
import base64
from collections import defaultdict
import json
from pathlib import Path
import sqlite3
import sys
import re
import numpy as np
from fruit_competition_material import OUT,OLD,ROOT
from fruit_history_match import rows
from fruit_history_sources import read
from deploy.test_archive_client import save
from shared.dist_protocol.test_archive import file_sha

def unpack(x):return (x.astype('<u4')<<16).view('<f4')
def pack(x):return base64.b64encode(np.ascontiguousarray(x,dtype='<u2').tobytes()).decode('ascii')
def verify_seed():
    from cgn_produce_colours import sheets
    from seed_history_material import DEST,SCALES
    source=read(DEST/'sources.json');obs=rows(DEST/'source-cells.jsonl')
    by={r['case_id']:r for r in obs};groups=defaultdict(list)
    for crop in ('lettuce','flax'):
        ref=source[crop+'/seed color'];assert file_sha(DEST/ref['file'])==ref['sha']
        wb=sheets(DEST/ref['file']);data={str(i):cells for i,cells in wb['data']};head=wb['data'][:2]
        years={r['A']:r.get('B') for _,r in wb['experiments'][1:]}
        for r in (r for r in obs if r['crop']==crop):
            col,idx=re.fullmatch(r'([A-Z]+)([0-9]+)',r['cell']).groups()
            assert data[idx]['A']==r['id'] and data[idx][col]==r['code'] and head[0][1][col]==r['method'] and head[1][1][col]==r['experiment']
            assert int(years[r['experiment']])==r['year'] and SCALES[r['method']][r['code']]==r['color']
            groups[r['id']].append(r)
    panel=read(DEST/'pairs.json');used=set()
    for pair in panel:
        a,b=pair['members'];assert a['prior']!=b['prior'] and a['experiment']==b['experiment'] and a['crop']==b['crop']
        for m in (a,b):
            assert m['id'] not in used and m['alias'] not in used;used.update((m['id'],m['alias']))
            y=max(v['year'] for v in groups[m['id']] if v['year']<m['year'])
            smaller=[v for v in groups[m['id']] if v['year']==y]
            assert len(smaller)==len(m['prior_rows']) and set(m['prior_rows'])=={v['case_id'] for v in smaller} and all(v['color']==m['prior'] for v in smaller)
    count=0;different=[]
    for r in obs:
        hist=[e for e in groups[r['id']] if e['year']<r['year']]
        if not hist:continue
        earlier=[e for e in hist if e['year']==max(h['year'] for h in hist)]
        if len({e['color'] for e in earlier})!=1:continue
        count+=1
        if r['color']!=earlier[0]['color']:different.append(dict(later=r['case_id'],prior=[e['case_id'] for e in earlier],year=r['year'],color=r['color'],older=earlier[0]['color']))
    return dict(source_cells=len(by),ids=len(groups),trials=len({r['experiment'] for r in obs}),dated_repeat_unambiguous=count,observed_changes=len(different),all_changes=different)
def lookup(name):
    db=OUT/'query-components.sqlite3'
    if not db.is_file():return
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True) as conn:
        conn.row_factory=sqlite3.Row
        hits=[dict(x) for x in conn.execute('SELECT * FROM items WHERE accession=? COLLATE NOCASE OR name=? COLLATE NOCASE OR id=?',(name,name,name))]
        if hits:print(json.dumps(dict(query_components=hits),ensure_ascii=False))

def review(w):
    from transformers import AutoTokenizer
    from fruit_history_qwen import B
    from real_object_color_material import COLORS
    tok=AutoTokenizer.from_pretrained(B.MODEL,local_files_only=True)
    qs=rows(w/'questions.jsonl');by={r['case_id']:r for r in rows(w/'case_results.jsonl')}
    qm={q['case_id']:q for q in qs};report=read(w/'conclusion.json')
    assert report['state']=='completed' and set(qm)==set(by)
    from fruit_history_sources import PARENT
    from fruit_history_match import OLD as ORIGINAL_MATERIAL
    cells={r['case_id']:dict(year=r['year'],cell=r['cell'],code=r['code'],method=r['method'],color=r['color']) for r in rows(OUT/'seed-reference/source-cells.jsonl')}
    for r in rows(PARENT/'questions.jsonl'):
        late=r['late'];cells[r['case_id']]=dict(year=r['year'],cell=late['cell'],code=late['raw'],method=late['method'],color=late['colour'])
    seed_names={r['id']:r['name'] for r in rows(ORIGINAL_MATERIAL/'accessions.jsonl')}
    seed_names.update({r['id']:r['name'] for r in rows(OUT/'seed-reference/source-cells.jsonl')})
    units=read(w/'protocol.json')['analysis']['selection']['candidate']['units']
    all_details={};errs=defaultdict(float);max_ch=0.;underlying={}
    for fn in list(w.glob('seed-*-B39.npz'))+list(OLD.glob('reserve-*-B39.npz')):
        with np.load(fn,allow_pickle=False) as raw:
            data={key:raw[key] for key in ('a','post','y')}
            gu={key:raw[key][:,units].copy() for key in ('g','u')}
            for j,key in enumerate(raw['ids'].tolist()):
                if key in qm and qm[key]['arm']=='linked':underlying[key]=tuple(data[k][j] for k in ('a','post','y'))+tuple(gu[k][j] for k in ('g','u'))
    weight=unpack(np.load(w/'B28-H21-WO.npy',allow_pickle=False))
    for fn in sorted(w.glob('components-*.npz')):
        with np.load(fn,allow_pickle=False) as raw:vals={n:raw[n] for n in raw.files}
        masks=vals['zone'];valid=masks.any(1)
        assert (masks.sum(1)<=1).all()
        k=unpack(vals['k']);v=unpack(vals['v'])
        for j in (0,1):
            scores=(unpack(vals['q'+str(j)])[:,None,:]*k).sum(-1)/np.sqrt(np.float32(128));scores[~valid]=-np.inf
            exp=np.exp(scores-scores.max(-1,keepdims=True));p=exp/exp.sum(-1,keepdims=True)
            err=float(np.abs(p-vals['p'+str(j)]).max());assert err<1e-5;errs['softmax']=max(errs['softmax'],err)
        diff=vals['p1']-vals['p0']
        for i,area in enumerate(['own','rival','rest']):
            head=np.einsum('bt,btd->bd',diff*masks[:,i],v);project=head@weight.T
            for label,computed,saved in [('component',head,vals[area]),('VO',project,vals[area+'_write'])]:
                err=float(np.abs(computed-saved).max());assert err<=.001;errs[label]=max(errs[label],err)
        for i,key in enumerate(vals['ids'].tolist()):
            q=qm[key];r=by[key]['components'];n=len(q['input_ids']);mask=valid[i]
            assert mask.sum()==n and mask[-n:].all() and r['raw_file']==fn.name
            if key in underlying:
                assert all(np.array_equal(a,vals['native_'+k][i]) for a,k in zip(underlying[key],('A','post','end','G','U'),strict=True))
            for arm,scores in r['scores'].items():
                if scores is not None:assert scores[COLORS.index(q['own'])]-scores[COLORS.index(q['other'])]==r['margins'][arm]
            if 'B39' in r:
                for arm,ref in [('restore','native'),('query_replay','full')]:
                    result=r['B39']['arms'][arm]
                    assert result['scores']==r['scores'][ref] and result['top']==r['tops'][ref] and r['B39']['exact']
            n0=mask.size-n;zs=np.argmax(masks[i][:,mask],axis=0)
            for side in (0,1):
                idx=q['member'] if not side else 1-q['member']
                js=np.where(zs==side)[0]
                assert js[0]==min(q['spans']['id'+str(idx)]) and js[-1]==max(q['spans']['value'+str(idx)])+1
            data=vals['v'][i,n0:]
            probs=[vals[k][i,n0:].tolist() for k in ('p0','p1')]
            max_ch=max(max_ch,float(np.abs(diff[i,n0:,None]*unpack(data)).max()))
            gu={cond:{'G':unpack(vals[cond+'_G'][i]).tolist(),'U':unpack(vals[cond+'_U'][i]).tolist(),'A':unpack(vals[cond+'_A'][i])[units].tolist()} for cond in ('native','full')}
            all_details[key]=dict(z=zs.tolist(),values=pack(data),p=probs,gu=gu,units=units,arms=r['margins'],doses=r['doses'],norm=r['target'],passed=r['dose_ok'],tops={k:tok.decode([v]) if v is not None else None for k,v in r['tops'].items()},kl=r['kl'],rest=r.get('missing_rest'),file=fn.name,b39=r.get('B39'),missing_b39=report.get('missing_B39','旧题仅作来源复算。') if 'B39' not in r else None)
    assert all_details.keys()=={k for k,r in by.items() if 'components' in r}
    db=w/'query-components.sqlite3';table=[]
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE IF NOT EXISTS items (id TEXT PRIMARY KEY, accession TEXT, name TEXT, trial TEXT, stage TEXT, question TEXT, later TEXT, answer TEXT, missing TEXT, raw TEXT, replay TEXT, run TEXT)')
        conn.execute('DELETE FROM items')
        for q in qs:
            k=q['case_id'];r=by[k];name=seed_names.get(q['id'],'')
            assert tok.encode(q['actual_input'],add_special_tokens=False)==q['input_ids']
            origins=dict(prior={k:cells[k] for k in q['history_cases']},later={q['parent_case']:cells[q['parent_case']]})
            assert all(a['color']==q['own'] and a['year']<q['year'] for a in origins['prior'].values()) and cells[q['parent_case']]['color']==q['actual']
            answer=r.get('output');a=all_details.get(k)
            it=dict(id=k,acc=q['id'],name=name,stage=q['stage'],trial=q['trial'],frame=q['frame'],order=q['order'],arm=q['arm'],own=q['own'],rival=q['other'],actual=q['actual'],answer=answer,prompt=q['prompt'],missing=r.get('missing_components'),tokens=[tok.decode([v]) for v in q['input_ids']],ids=q['input_ids'],detail=a)
            it['observations']=origins;table.append(it)
            conn.execute('INSERT INTO items VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',(k,q['id'],name,q['trial'],q['stage'],q['prompt'],q['actual'],answer,it['missing'],a['file'] if a else None,str(w/'query-components-3d.html')+'#'+k,report['run']))
        conn.execute('CREATE INDEX IF NOT EXISTS by_accession ON items(accession)')
        assert conn.execute('PRAGMA quick_check').fetchone()[0]=='ok'
    from shutil import copyfile
    copyfile(db,OUT/db.name)
    data=dict(rows=table,channel_limit=max_ch,units=units)
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    html=(ROOT/'tests/gpt5/fruit_query_replay.html').read_text(encoding='utf8').replace('<!--PLOTLY-->','<script>'+lib.read_text(encoding='utf8')+'</script><script type="text/plain">'+(lib.parent/(lib.name+'.LICENSE.txt')).read_text(encoding='utf8')+'</script>')
    (w/'query-components-3d.html').write_text(html.replace('__PAYLOAD__',json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')),encoding='utf8')
    example=next((r for r in table if r['detail'] and r['detail']['tops']['full']!=r['detail']['tops']['native']),next(r for r in table if r['detail']))
    ix=int(np.argmax(np.abs(np.diff(example['detail']['p'],axis=0))))
    channel=np.frombuffer(base64.b64decode(example['detail']['values']),dtype='<u2').reshape(-1,128)
    v=example['detail'];missing=next((r['id'] for r in table if not r['detail']),None)
    check=dict(cases=len(table),measured=len(all_details),seed_behavior=sum(r['stage']=='seed' and r['answer'] is not None for r in table),direct_native_crosschecks=sum(k in underlying for k in all_details),max_errors=errs,example=example['id'],position=ix,token=example['ids'][ix],delta=v['p'][1][ix]-v['p'][0][ix],v127=float(unpack(channel)[ix,127]),missing=missing,html_sha=file_sha(w/'query-components-3d.html'),material=verify_seed())
    check['seed_native_crosschecks']=sum(qm[k]['stage']=='seed' and k in underlying for k in all_details)
    save(w/'component-validation.json',check);print({k:v for k,v in check.items() if k!='material'},flush=True)

if __name__=='__main__':review(Path(sys.argv[1]).resolve(strict=True))
