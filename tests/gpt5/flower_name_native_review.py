"""Verify the third panel, produce a per-question causal replay and link it to the identity index."""
from pathlib import Path
import json
import sqlite3
import shutil
import sys
import numpy as np
from scipy.special import softmax
from flower_name_native_transfer import ROOT,BASE,D,read,rows,save,checked_dir,evaluate,judge,COLORS
from flower_name_screen_view import wire

def lookup(term):
    db=D/'reserve-lookup.sqlite3'
    with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True) as conn:
        conn.row_factory=sqlite3.Row
        for r in conn.execute('select * from questions where name=? collate nocase or family=?',(term,term)):
            print(json.dumps(dict(r),ensure_ascii=False))

def build(w):
    checked_dir(w,250*2**20,operation='逐题核验独立植物属的干预和原生回放')
    rs=rows(w/'case_results.jsonl');qs=rows(w/'questions.jsonl');rep=read(w/'conclusion.json')
    assert len(rs)==len(qs)==rep['measured']==192 and [q['case_id'] for q in qs]==[r['case_id'] for r in rs] and evaluate(rs)[0]==rep['behavior']
    edits=rep['edits'];raw={};end={};limit=0.
    if edits:
        assert edits==192 and judge(rs)==rep['causal']
        for fp in w.glob('native-path-*.npz'):
            with np.load(fp) as z:
                ids=z['ids'].tolist();q=z['q'];k=z['k'];v=z['v'];regions=z['region'];mass=z['prob'];src=z['source'];head=z['full_head']
                ff=lambda a:(a.astype(np.uint32)<<16).view(np.float32)
                calc=np.einsum('bt,brt,btd->brd',mass,regions.astype(np.float32),ff(v),optimize=True)
                assert np.allclose(calc,src,rtol=1e-4,atol=3e-5) and q.shape==(len(ids),128) and k.shape==v.shape
                for i,key in enumerate(ids):raw[key]=dict(source=src[i].tolist(),head=ff(head[i]).tolist(),prob=mass[i].tolist(),regions=[np.flatnonzero(mask).tolist() for mask in regions[i]])
    for f in sorted(w.glob('reserve-*-B39.npz')):
        with np.load(f) as z:
            ids=z['ids'].tolist()
            for j,k in enumerate(ids):end[k]={}
            for ch in 'gua':
                a=(z[ch].astype(np.uint32)<<16).view('f4');assert a.shape==(len(ids),17408) and np.isfinite(a).all()
                for j,k in enumerate(ids):end[k][ch]=a[j]
                limit=max(limit,float(np.abs(a).max()))
    assert len(end)==192 and len(raw)==edits
    data=[];arr=[];db=w/'reserve-lookup.sqlite3';src=rep['candidate']
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE IF NOT EXISTS questions(id TEXT PRIMARY KEY,name TEXT,family TEXT,frame INTEGER,reference TEXT,output TEXT,donor TEXT,missing TEXT,run TEXT,replay TEXT)')
        conn.execute('CREATE INDEX IF NOT EXISTS by_name ON questions(name COLLATE NOCASE)')
        for q,r in zip(qs,rs):
            key=q['case_id'];e=r.get('edit');raw1=raw.get(key)
            if e:
                assert e['exact']==(e['tops']['restore']==e['tops']['native'] and e['kl']['restore']==0.) or not e['exact']
                assert e['tops']['native']==r['first_token_id'] and q['reads'][-1]==len(q['input_ids'])-1
            item=dict(id=key,prompt=q['prompt'],name=q['noun'],family=q['family_id'],frame=q['frame'],answer=r['output'],expected=q['expected'],grade=q['grade'],refs=q['refs'],ids=q['input_ids'],reads=q['reads'],tokens=r['generated_ids'],e=e,raw=raw1,missing=r.get('missing'))
            arr.append(np.stack([end[key][ch] for ch in 'gua']));data.append(item)
            conn.execute('INSERT OR REPLACE INTO questions VALUES(?,?,?,?,?,?,?,?,?,?)',(key,q['noun'],q['family_id'],q['frame'],q['expected'],r['output'],e['other'] if e else None,r.get('missing'),rep['run'],'reserve-3d.html#'+key))
        assert conn.execute('pragma quick_check').fetchone()==('ok',)
    shutil.copyfile(db,D/db.name)
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js';tpl=(ROOT/'tests/gpt5/flower_name_native_view.html').read_text(encoding='utf8')
    payload=dict(rows=data,gua=wire(np.stack(arr)),limit=limit,candidate=src,colors=COLORS)
    html=tpl.replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',lib.with_suffix('.js.LICENSE.txt').read_text(encoding='utf8'))
    (w/'reserve-3d.html').write_text(html.replace('__DATA__',json.dumps(payload,separators=(',',':'),ensure_ascii=False).replace('<','\\u003c')),encoding='utf8')
    ix=next((i for i,r in enumerate(rs) if r.get('edit',{}).get('contrast')),0);k=rs[ix]['case_id'];e=rs[ix].get('edit')
    save(w/'reserve-validation.json',dict(n=len(qs),edits=edits,head_channels=len(raw)*3*128,mlp_values=len(qs)*3*17408,case=k,channel=raw[k]['source'][0][-1] if e else None,unit=float(end[k]['a'][-1]),genus_margin=e['margins']['genus'] if e else None,no=next((r['case_id'] for r in rs if not r.get('edit',{}).get('contrast')),None),exact=sum(r.get('edit',{}).get('exact',False) for r in rs)))
    save(D/'work.json',dict(run=rep['run'],path=w.relative_to(ROOT).as_posix()))

if __name__=='__main__':build(Path(sys.argv[1]).resolve(strict=True))
