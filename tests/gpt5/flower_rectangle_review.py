"""Build an offline quartet browser and verify it against each recorded BF16 array."""
from collections import defaultdict
from pathlib import Path
import base64
import json
import shutil
import sqlite3
import sys
import zlib

import numpy as np
from scipy.special import softmax
from flower_rectangle_material import ROOT,OUT,MAT,COLORS,read,rows,save,file_sha,checked_dir
from flower_rectangle_qwen import evaluate

def floats(bits):
    return (bits.astype(np.uint32)<<16).view(np.float32)

def lookup(term):
    with sqlite3.connect((OUT/'rectangle-lookup.sqlite3').as_uri()+'?mode=ro',uri=True) as conn:
        conn.row_factory=sqlite3.Row
        for r in conn.execute('select * from questions where name=? collate nocase or family=?',(term,term)):
            print(json.dumps(dict(r),ensure_ascii=False))

def build(w):
    checked_dir(w,500*2**20,operation='校验学名四格逐题回放与真实原场')
    qs=rows(OUT/'questions.jsonl');results=rows(w/'case_results.jsonl')
    byid={q['case_id']:q for q in qs};rs={r['case_id']:r for r in results}
    rep=read(w/'conclusion.json');assert set(rs)==set(byid) and len(qs)==len(rs)==len(results)==rep['prepared']
    measured={k for k,r in rs.items() if 'output' in r};assert len(measured)==rep['measured']
    outcomes=[]
    for stage in ('discovery','confirm'):
        if stage not in rep['gates']:continue
        gate=rep['gates'][stage]
        g,ds=evaluate([r for r in results if r['stage']==stage and 'output' in r]);assert g==gate;outcomes.extend(ds)
    assert outcomes==read(w/'quartet-data.json')
    save(w/'quartet-outcomes.json',outcomes)
    limits={k:0. for k in 'gua'};ptr={};last={};fields={};parts=[];checks=0;native_n=0;prefix_checks=0
    for fp in sorted(w.glob('*-B39.npz')):
        part=fp.stem+'-values.js';pack={};prefix=fp.name.removesuffix('-B39.npz')
        with np.load(fp,allow_pickle=False) as z:
            ids=z['ids'].tolist();n=len(ids);assert not(set(ptr)&set(ids)) and set(ids)<=measured
            for i,case in enumerate(ids):
                ptr[case]=dict(file=part,files=[],row=i,rms=[]);pack[case]={};last[case]={}
            for k in 'gua':
                a=z[k];assert a.dtype==np.uint16 and a.shape==(n,17408)
                vals=floats(a);assert np.isfinite(vals).all();limits[k]=max(limits[k],float(abs(vals).max()))
                for i,case in enumerate(ids):
                    buf=a[i].astype('<u2',copy=False).tobytes();wire=base64.b64encode(zlib.compress(buf,4)).decode('ascii')
                    assert zlib.decompress(base64.b64decode(wire))==buf
                    pack[case][k]=wire;last[case][k]=float(vals[i,-1]);checks+=17408
            for k in ('post','y'):assert z[k].shape==(n,5120)
        (w/part).write_text('globalThis.flowerParts['+json.dumps(part)+']='+json.dumps(pack,separators=(',',':'))+';',encoding='utf8');parts.append(part)
        for b in range(0,40,5):
            name=f'{prefix}-B{b:02d}-{b+4:02d}.npz';layers=list(range(b,b+5))
            with np.load(w/name,allow_pickle=False) as z:
                assert z['layers'].tolist()==layers and z['ids'].tolist()==ids and z['roles'].tolist()==['genus_last','epithet_last','last_prompt']
                a=z['bits'];assert a.shape==(5,n,3,5120) and a.dtype==np.uint16
                fields[name]=dict(sha=file_sha(w/name),rows=n,layers=layers)
                vec=floats(a);assert np.isfinite(vec).all();rms=np.sqrt(np.mean(vec**2,axis=-1,dtype=np.float64));native_n+=a.size
                same_prefix={};same_token={}
                for i,k in enumerate(ids):
                    q=byid[k];v=ptr[k];v['files'].append(name);v['rms'].extend(rms[:,i,:].tolist())
                    if b==0:
                        last[k]['coord']=vec[4,i,:,-1].tolist();last[k]['rms']=rms[-1,i,:].tolist()
                        for j,pos in enumerate(q['reads']):
                            tok=q['input_ids'][pos];assert np.array_equal(a[0,i,j],same_token.setdefault(tok,a[0,i,j]))
                    pre=tuple(q['input_ids'][:q['reads'][0]+1])
                    if pre in same_prefix:
                        assert np.array_equal(a[:,i,0],same_prefix[pre]);prefix_checks+=5
                    else:same_prefix[pre]=a[:,i,0]
    assert set(ptr)==measured and prefix_checks and all(len(v['rms'])==40 for v in ptr.values())
    db=w/'rectangle-lookup.sqlite3';data=[]
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE IF NOT EXISTS questions(id TEXT PRIMARY KEY,name TEXT,family TEXT,frame INTEGER,reference TEXT,grade TEXT,sources TEXT,answer TEXT,missing TEXT,run TEXT,replay TEXT)')
        conn.execute('CREATE INDEX IF NOT EXISTS by_name ON questions(name COLLATE NOCASE)')
        for q in qs:
            k=q['case_id'];r=rs[k];dist=q['distribution'].copy();meta=ptr.get(k,{})
            if k in measured:
                assert q['expected']==r['expected'] and r['generated_ids'][0]==r['first_token_id']
                dist['model']=softmax(r['color_scores']).tolist()
            data.append(dict(id=k,noun=q['noun'],family=q['family_id'],i=q['i'],frame=q['frame'],grade=q['grade'],refs=q['refs'],dist=dist,expect=q['expected'],answer=r.get('output'),missing=r.get('missing'),eos=r.get('eos'),tokens=r.get('generated_ids'),positions=q['reads'],ids=q['input_ids'],prompt=q['prompt'],**meta))
            conn.execute('INSERT OR REPLACE INTO questions VALUES(?,?,?,?,?,?,?,?,?,?,?)',(k,q['noun'],q['family_id'],q['frame'],q['expected'],q['grade'],json.dumps(q['refs']),r.get('output'),r.get('missing'),rep['run'],'rectangle-3d.html#'+k))
        assert conn.execute('pragma quick_check').fetchone()==('ok',) and conn.execute('select count(answer) from questions').fetchone()==(len(measured),)
    shutil.copyfile(db,OUT/db.name)
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js';template=ROOT/'tests/gpt5/flower_rectangle_replay.html'
    html=template.read_text(encoding='utf8').replace('/*__PLOTLY__*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',lib.with_suffix('.js.LICENSE.txt').read_text(encoding='utf8'))
    payload=json.dumps(dict(rows=data,fields=fields,limits=limits,colors=COLORS),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    (w/'rectangle-3d.html').write_text(html.replace('__PAYLOAD__',payload),encoding='utf8')
    example=next(k for k in rs if k in measured and not rs[k]['correct']);peer=next(k for k in ptr if ptr[k]['file']!=ptr[example]['file'])
    save(w/'validation.json',dict(measured=len(ptr),native_residual_values=int(native_n),mlp_values=checks,prefix_layer_checks=prefix_checks,parts=parts,example=example,peer=peer,held=next((k for k in rs if k not in measured),None),end_unit=last[example],field=ptr[example]['files'][0],color0=softmax(rs[example]['color_scores']).tolist()[0]))
    save(OUT/'work.json',dict(run=rep['run'],path=w.relative_to(ROOT).as_posix()))

if __name__=='__main__':build(Path(sys.argv[1]).resolve(strict=True))
