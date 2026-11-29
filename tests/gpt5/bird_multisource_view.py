"""Connect original per-wavelength measurements and a photo-label lookup to one case."""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from bird_multisource_inventory import D,local,read,save,file_sha
from bird_part_material import ROOT
from bird_workbook_schema import workbooks
from bird_spectrum_rows import rows,sheets,strings
from bird_multisource_scans import WAVES

VIEW='馆藏标本与照片色名-3D.html'
def pull(arg):
    f,selection=arg;ans={}
    with_log=local(f)
    for bk,z in workbooks(with_log):
        ss=strings(z)
        for tab,entry in sheets(z).items():
            ids={r['row']:r for r in selection if r['sheet']==tab and bk==r['member']}
            if not ids:continue
            it=rows(z,entry,ss)
            for n,h in it:
                if '400' in h and '700' in h:break
            ws=[h.index(str(w)) for w in WAVES]
            for n,r in it:
                if n not in ids:continue
                a=ids.pop(n);raw=np.array([r[k] for k in ws],dtype='<f8');raw[raw==0]=0
                assert hashlib.sha256(raw.tobytes()).hexdigest()==a['spectral_sha']
                ans[a['key']]=raw.tolist()
                if not ids:break
            assert not ids
    return ans

def build():
    refs=read(D/'source-files.json');addresses={}
    for line in gzip.open(D/'matched-native-rows.jsonl.gz','rt',encoding='utf8'):
        q=json.loads(line);key=q['taxon'],q['part'],q['sex'],q['voucher']
        addresses.setdefault(key,q)
    cases=[];points={};byfile=defaultdict(list)
    for line in gzip.open(D/'case_results.jsonl.gz','rt',encoding='utf8'):
        q=json.loads(line)
        if q['mode']!='authority':continue
        s,p=q['taxon'],q['patch'];idx=len(cases);ls=[]
        for sex in ('male','female'):
            for ident in q[sex][:2]:
                rec=addresses[s,p,sex,ident];key=str(rec['file'])+'/'+str(rec['row']);ls.append(key)
                if key not in points:
                    points[key]=rec;rec['key']=key;byfile[rec['file']].append(rec)
        cases.append(dict(id=idx,name=q['name'],s=s,p=p,h=q['hue'],male=len(q['male']),female=len(q['female']),examples=ls,photos=q['source_photo_ids']['held'].get(q['hue'],[])[:3]))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for series in pool.map(pull,[(refs[i],v) for i,v in byfile.items()]):
            for k,v in series.items():points[k]['values']=v
    assert all(len(x['values'])==151 for x in points.values())
    first=next(x for x in cases if min(x['male'],x['female'])>=2 and x['h'])
    missing=next(x['id'] for x in cases if not x['examples'])
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    payload=dict(cases=cases,rows=points,first=first['id'],files=[x['path'] for x in refs],w=WAVES)
    src=Path(__file__).with_name('bird_multisource_view.html').read_text(encoding='utf8')
    html=src.replace('/*PLOT*/',lib.read_text(encoding='utf8')).replace('__DATA__',json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c'))
    (D/VIEW).write_text(html+'<template>'+lib.with_suffix('.js.LICENSE.txt').read_text(encoding='utf8').replace('<','&lt;')+'</template>',encoding='utf8')
    save(D/'replay-index.json',[dict(k=r['id'],name=r['name'],sp=r['s'],part=r['p'],vouchers=[points[k]['voucher'] for k in r['examples']]) for r in cases])
    pt=points[first['examples'][0]]
    save(D/'validation.json',dict(first=first['id'],missing=missing,case_count=len(cases),verified_original_curves=len(points),bins=len(WAVES),voucher=pt['voucher'],nm700=pt['values'][-1],file_sha256=file_sha(D/VIEW)))
def lookup(term):
    for r in read(D/'replay-index.json'):
        if term.lower() in (r['sp'].lower(),r['name'].lower(),*(x.lower() for x in r['vouchers'])):
            print(json.dumps(dict(**r,replay=str(D/VIEW)+'#'+str(r['k'])),ensure_ascii=False))
if __name__=='__main__':build()
