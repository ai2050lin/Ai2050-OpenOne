"""Read referenced original files, verify crossed scoring and build the cross-frame 3D index."""
from pathlib import Path
from collections import defaultdict
import json
import shutil
import sqlite3
import sys
import numpy as np
from scipy.special import softmax
from flower_genus_frame_cross import ROOT,BASE,D,MAT,FRAMES,STAGES,read,save,rows,file_sha,digest,checked_dir,COLORS
from flower_cross_statistics import forecast,analyze,SHAPES
from flower_name_screen_view import wire

def lookup(term):
    with sqlite3.connect((D/'cross-lookup.sqlite3').as_uri()+'?mode=ro',uri=True) as conn:
        conn.row_factory=sqlite3.Row
        for row in conn.execute('SELECT * FROM questions WHERE name=? COLLATE NOCASE OR family=?',(term,term)):print(json.dumps(dict(row),ensure_ascii=False))

def as_float(bits):
    assert bits.dtype==np.uint16
    return (bits.astype(np.uint32)<<16).view(np.float32)

def build(w):
    checked_dir(w,320*2**20,operation='逐件验证问法交叉原场、对照结果和数据库')
    qs=rows(w/'questions.jsonl');rs=rows(w/'case_results.jsonl');results={r['case_id']:r for r in rs};rep=read(w/'conclusion.json');panel=read(MAT/'panel.json')
    assert rep['state']=='completed' and {q['case_id'] for q in qs}==set(results) and len(qs)==len(results)==1728
    old=[r for r in rs if r['source_run']!=rep['run']];pred=read(w/'predictions.json')
    assert len(old)==576 and forecast(panel,old)==pred and file_sha(w/'predictions.json')==rep['frozen_forecasts']
    s,detail=analyze(panel,rs,pred)
    assert digest(s)==digest(read(w/'statistics.json')) and detail==read(w/'quartets.json')
    # Independently compute categorical edges, 3x6 cross table and physical success from the four free words.
    for x in detail:
        a,b,c,d=x['words'];assert x['shape']=='unformatted' or x['switch_g']==((a!=c)+(b!=d))/2 and x['switch_e']==((a!=b)+(c!=d))/2
        assert x['truth_hits']==sum(i==j for i,j in zip(x['words'],x['reference']))/4
    p=read(D/'parents.json');workdirs={a['run']:ROOT/a['work'] for a in p['parents']};workdirs[rep['run']]=w;parentrows={}
    for a in p['parents']:
        parentrows[a['run']]={v['case_id']:v for v in rows(workdirs[a['run']]/'case_results.jsonl') if 'output' in v}
    screen=ROOT/read(BASE/'source-screen/work.json')['path'];meta=read(screen/'conclusion.json');units=meta['candidate']['units'];assert (meta['candidate']['block'],meta['candidate']['head'])==(28,6)
    sf=screen/'source-values-B25-29.npz';assert file_sha(sf)==read(BASE/'source-screen/readback.json')[sf.name]
    with np.load(sf) as z:oldsrc={k:v for k,v in zip(z['ids'].tolist(),z['bits'][3,:,6,0])}
    headers={};index={};last={};raw=defaultdict(list);hraw=defaultdict(list);source={};head={};resolved={}
    for q in qs:
        k=q['case_id'];r=results[k];run=r['source_run'];name,j=r['raw'];actual=q['legacy']['case'] if q['legacy'] else k
        raw[run,name].append((j,k,actual))
        if q['legacy']:
            prior=parentrows[run][actual]
            assert q['legacy']['input_sha']==digest(q['input_ids']) and all(prior[h]==r[h] for h in ('output','generated_ids','first_token_id','color_scores','eos','word'))
            if actual in oldsrc:source[k]=oldsrc[actual].tolist()
        else:
            n,jh=r['head'];hraw[n].append((jh,k,q))
        assert r['first_token_id']==r['generated_ids'][0]
    for n,records in hraw.items():
        with np.load(w/n) as z:
            ids=z['ids'].tolist();src=z['source'];hv=as_float(z['head']);mass=z['p'];assert np.allclose(mass.sum(1),1,rtol=1e-5)
            for j,k,q in records:
                assert k==ids[j] and np.all(mass[j,:mass.shape[1]-len(q['input_ids'])]==0)
                source[k]=src[j,0].tolist();head[k]=hv[j].tolist()
    native_count=0;limits={key:0. for key in 'gua'}
    for (run,n),records in raw.items():
        fp=workdirs[run]/n;sha=file_sha(fp)
        assert n not in headers;headers[n]=dict(sha=sha,run=run)
        if run!=rep['run']:assert next(a['files'][n] for a in p['parents'] if a['run']==run)==sha
        with np.load(fp) as z:
            ids=z['ids'].tolist();bits={key:z[key] for key in 'gua'}
            for key,ar in bits.items():
                values=as_float(ar);assert ar.shape==(len(ids),17408) and np.isfinite(values).all();limits[key]=max(limits[key],float(np.max(np.abs(values))))
            for j,k,actual in records:
                assert ids[j]==actual;index[k]=[as_float(ar[j,units]).tolist() for ar in bits.values()];last[k]=float(as_float(bits['a'][j,-1:])[0]);native_count+=3*17408;resolved[k]=str(fp)
    shapes={(r['family'],r['frame']):r['shape'] for r in detail};fore={(r['family'],r['frame']):r['probs'] for r in pred};data=[];db=w/'cross-lookup.sqlite3'
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE IF NOT EXISTS questions(id TEXT PRIMARY KEY,name TEXT,family TEXT,frame INTEGER,reference TEXT,answer TEXT,shape TEXT,original_run TEXT,source_case TEXT,raw_file TEXT,row_num INTEGER,replay TEXT)')
        conn.execute('CREATE INDEX IF NOT EXISTS lookup_name ON questions(name COLLATE NOCASE)')
        for q in qs:
            k=q['case_id'];r=results[k];family=q['family_id'];f=q['frame'];o=q['legacy'];rawfile,j=r['raw'];sh=shapes[family,f]
            data.append(dict(id=k,name=q['noun'],family=family,stage=q['stage'],i=q['i'],j=q['j'],f=f,expected=q['expected'],grade=q['grade'],ref=q['refs'],word=r['word'],output=r['output'],ids=q['input_ids'],tokens=r['generated_ids'],eos=r['eos'],pos=[q['g_positions'],q['e_positions'],len(q['input_ids'])-1],shape=sh,prob=softmax(r['color_scores']).tolist(),prediction=fore.get((family,f)),legacy=bool(o),raw=r['raw'],run=r['source_run'],source_case=o['case'] if o else k,mlp=index[k],source=source.get(k),head=head.get(k),prompt=q['prompt']))
            conn.execute('INSERT OR REPLACE INTO questions VALUES(?,?,?,?,?,?,?,?,?,?,?,?)',(k,q['noun'],family,f+1,q['expected'],r['output'],sh,r['source_run'],o['case'] if o else k,rawfile,j,'cross-3d.html#'+k))
        assert conn.execute('pragma quick_check').fetchone()==('ok',) and conn.execute('select count(*) from questions').fetchone()==(1728,)
    shutil.copyfile(db,D/db.name)
    assert native_count==1728*17408*3 and len(source)==1344 and len(head)==1152
    payload=dict(rows=data,headers=headers,units=units,colors=COLORS,classes=SHAPES,fullLimits=limits)
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js';template=ROOT/'tests/gpt5/flower_cross_replay.html'
    html=template.read_text(encoding='utf8').replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',lib.with_suffix('.js.LICENSE.txt').read_text(encoding='utf8'))
    (w/'cross-3d.html').write_text(html.replace('__DATA__',json.dumps(payload,separators=(',',':'),ensure_ascii=False).replace('<','\\u003c')),encoding='utf8')
    demo=next(r for r in data if not r['legacy'] and r['word']!=r['expected']);o=next(r for r in data if r['legacy'] and r['source'] is None)
    save(w/'validation.json',dict(slots=len(qs),forecast_hash=rep['frozen_forecasts'],old=len(old),new=len(head),native_values=native_count,source_fields=len(source),original_heads=len(head),case=demo['id'],old_case=o['id'],file=resolved[demo['id']],end_unit=last[demo['id']],end_channel=demo['head'][-1],prediction=demo['prediction']['family_frame'][0]))
    save(D/'work.json',dict(path=w.relative_to(ROOT).as_posix(),run=rep['run']))
if __name__=='__main__':build(Path(sys.argv[1]).resolve(strict=True))
