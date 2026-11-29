"""Prepare the same chip, observer votes and spectral coordinate for private local replay."""
from collections import Counter
import gzip
import json
from pathlib import Path
from scipy.io import loadmat
from chip_spectrum_predict import labellist
from chip_spectrum_prereg import D,ROOT,save,read,file_sha

VIEW='标准色样与人类命名-3D.html'
RAW='本机标准色样原值.json'
def build():
    cases=[json.loads(s) for s in (D/'paper-table/case_results.jsonl').read_text(encoding='utf8').splitlines()]
    strict=read(D/'source-consensus/conclusion.json')
    missing={x['chip'] for x in strict['missing']}
    spectrum=loadmat(gzip.open(D/'source/munsell380_780_1_glossy.mat.gz','rb'))['X']
    idx=labellist();native={}
    for c in cases:
        col=c['spectrum_column']-1;assert idx[c['munsell']]==col
        native[c['chip']]=spectrum[20:321,col].tolist();c['disputed']=c['chip'] in missing
        pr=c['predicted']['spectrum'];total=sum(c['observed'].values());q={k:v/total for k,v in c['observed'].items()}
        # This check is exact when each recorded observer offers just one response per chip.
        if c['held_people']==total:
            loss=1+sum(a*a for a in pr.values())-2*sum(p*q.get(k,0) for k,p in pr.items())
            assert abs(loss-c['loss']['spectrum'])<1e-12
    save(D/RAW,native);sha=file_sha(D/RAW)
    wrong=next(i for i,c in enumerate(cases) if c['loss']['spectrum']>c['loss']['global'] and not c['disputed'])
    first=next(i for i,c in enumerate(cases) if not c['disputed'] and c['top']['spectrum']==max(c['observed'],key=c['observed'].get))
    d=dict(cases=cases,first=first,counter=wrong,sha=sha)
    save(D/'replay-index.json',[dict(spec=c['munsell'],chip=c['chip'],fold=c['train_half'],row=i,disputed=c['disputed']) for i,c in enumerate(cases)])
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js';tpl=Path(__file__).with_name('chip_naming_view.html').read_text(encoding='utf8')
    body=tpl.replace('/*PLOT*/',lib.read_text(encoding='utf8')).replace('__DATA__',json.dumps(d,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c'))
    license='<template>'+lib.with_suffix('.js.LICENSE.txt').read_text(encoding='utf8').replace('<','&lt;')+'</template>'
    (D/VIEW).write_text(body.replace('__NATIVE__','null')+license,encoding='utf8')
    (D/('本机-'+VIEW)).write_text(body.replace('__NATIVE__',json.dumps(native,separators=(',',':')))+license,encoding='utf8')
    save(D/'validation.json',dict(first=first,bad=wrong,chip=cases[first]['chip'],cases=len(cases),nm700=native[cases[first]['chip']][-1],external_sha=sha))
def lookup(term):
    for r in read(D/'replay-index.json'):
        if term.strip().casefold() in (r['spec'].casefold(),r['chip'].casefold()):
            print(json.dumps(dict(**r,replay=str(D/('本机-'+VIEW))+'#'+str(r['row'])),ensure_ascii=False))
if __name__=='__main__':build()
