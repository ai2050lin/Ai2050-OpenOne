"""Audit and replay discovery-only natural source writes and signed unit attributions."""
from pathlib import Path
import base64
import gzip
import json
import sys
import numpy as np
from flower_name_source_screen import ROOT,BASE,D,read,rows,save,checked_dir

def wire(a):
    raw=np.ascontiguousarray(a,dtype='<f4').tobytes();z=gzip.compress(raw,4,mtime=0)
    assert gzip.decompress(z)==raw
    return base64.b64encode(z).decode('ascii')

def build(w):
    checked_dir(w,350*2**20,operation='核验 1600 个头、原生通道及末层归因排名')
    qs=rows(w/'questions.jsonl');rs=rows(w/'case_results.jsonl');rep=read(w/'conclusion.json')
    c=rep['candidate'];b,h=c['block'],c['head'];ids=[q['case_id'] for q in qs]
    with np.load(w/'discovery-summary.npz') as z:
        assert ids==z['ids'].tolist();mass,dist,attr=[z[k] for k in ('mass','distance','attr')]
    assert mass.shape==dist.shape[:-1]==(192,40,40,3) and attr.shape==(192,17408) and np.isfinite(dist).all() and mass.min()>=0 and mass.max()<=1.00001
    scores=[];attrib=[];famcount=[];bootstrap=0
    for frame in range(2):
        ix=[i for i,q in enumerate(qs) if q['frame']==frame];mean=dist[ix].mean(0)
        scores.append(mean[:,:,0,0]-np.maximum.reduce([mean[:,:,0,1],mean[:,:,1,0],mean[:,:,1,1]]))
        fam={}
        for i in ix:
            if rs[i]['contrast']:fam.setdefault(qs[i]['family_id'],[]).append(attr[i])
        famcount.append(len(fam));attrib.append(np.mean([np.mean(a,axis=0) for a in fam.values()],axis=0))
    assert list(map(int,np.unravel_index(np.min(scores,0).argmax(),(40,40))))==[b,h]
    assert np.argsort(-np.min(attrib,0),kind='stable')[:8].tolist()==c['units']
    assert c['contrast_families']==famcount and c['score']==[float(s[b,h]) for s in scores]
    cases=[];source=None;channels=0
    for f in sorted(w.glob('source-values-B*.npz')):
        with np.load(f) as z:
            assert z['ids'].tolist()==ids;a=z['bits'];ls=z['layers'].tolist();assert a.shape==(5,192,40,3,128) and a.dtype==np.float32 and np.isfinite(a).all();channels+=a.size
            if b in ls:source=a[ls.index(b),:,h].copy()
    assert source is not None and channels==192*40*40*3*128
    for i,(q,r) in enumerate(zip(qs,rs,strict=True)):
        assert q['case_id']==r['case_id'] and r['mass']==mass[i,b,h].tolist() and r['distance']==dist[i,b,h].tolist()
        assert np.isfinite(attr[i]).all() if r['contrast'] else np.isnan(attr[i]).all()
        cases.append(dict(id=q['case_id'],q=q['prompt'],pos=[q['g_positions'],q['e_positions'],[q['e_positions'][-1]+1]],last=[q['reads'][-1],q['input_ids'][-1]],expect=q['expected'],word=r['output'],donor=r['donor'],eligible=r['contrast']))
    payload=dict(rows=cases,candidate=c,mass=wire(mass),dg=wire(dist[...,0]),de=wire(dist[...,1]),source=wire(source),attr=wire(attr),limits=[float(mass.max()),float(dist[...,0].max()),float(dist[...,1].max()),float(np.max(np.abs(source))),float(np.nanmax(np.abs(attr)))])
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js';template=ROOT/'tests/gpt5/flower_name_screen_view.html'
    html=template.read_text(encoding='utf8').replace('/*LIB*/',lib.read_text(encoding='utf8')).replace('__LICENSE__',lib.with_suffix('.js.LICENSE.txt').read_text(encoding='utf8'))
    (w/'genus-source-3d.html').write_text(html.replace('__DATA__',json.dumps(payload,separators=(',',':'),ensure_ascii=False).replace('<','\\u003c')),encoding='utf8')
    i=next(i for i,r in enumerate(rs) if r['contrast']);no=next(i for i,r in enumerate(rs) if not r['contrast'])
    save(w/'screen-validation.json',dict(n=len(qs),channels=int(channels),mass_values=int(mass.size),attributions=int(np.isfinite(attr).sum()),case=ids[i],missing=ids[no],block=b,head=h,mass=float(mass[i,b,h,0]),channel=float(source[i,0,127]),last=float(attr[i,-1]),units=c['units'],reproduced=rep['exact']))
    save(D/'work.json',dict(path=w.relative_to(ROOT).as_posix(),run=rep['run']))

if __name__=='__main__':build(Path(sys.argv[1]).resolve(strict=True))
