"""Check trial identities, colour coordinates, and original spectral values for replay."""
from collections import Counter
from pathlib import Path
import gzip
import json
import numpy as np
from scipy.io import loadmat
from chip_d50_transfer import D,P,ROOT,read,save,file_sha,get_csv,parse_author_subset
from chip_spectrum_predict import labellist

VIEW='标准观察者与未见色卡-3D.html'
RAW='本机互补色卡原值.json'
def build():
    p=read(P/'source-hashes.json')|read(P/'corrected-source-hashes.json')
    assert all(file_sha(P/'source'/n)==i['sha256'] for n,i in p.items())
    main=parse_author_subset()
    old=get_csv('USColorChipLabels nov6 2014.csv');new=[r for r in get_csv('color labeling tsimane english spanish oct 2015 v4.csv') if r['Language']=='English' and r['Task']=='Open']
    key=lambda r:(r['subject'],r['order'],r['location'],r['color'].strip().lower())
    a,b=map(lambda rows:Counter(map(key,rows)),(old,new));assert a==b
    orders=Counter((k[0],k[1]) for k in b);duplicates=Counter((k[0],k[2]) for k in b)
    audit=dict(both_files_agree=True,identical_trial_rows=sum(b.values()),same_subject_and_trial_order_collisions=sum(n-1 for n in orders.values()),repeated_subject_chip_pairs=sum(n>1 for n in duplicates.values()),main_observations=sum(n for k,n in b.items() if k[2] in main),complement_observations=sum(n for k,n in b.items() if k[2] not in main),task_scope='The published protocol designates 80 primary naming chips. Other locations have original ordered English-open records concordant in both files. These are secondary archived trials from the same cohort; no new participant cohort or independent laboratory replication. The sources do not explain the difference in reported and archived coverage.')
    save(D/'secondary-trial-audit.json',audit)
    sc=[json.loads(x) for x in (D/'case_results.jsonl').read_text().splitlines()]
    native=loadmat(gzip.open(P/'source/munsell380_780_1_glossy.mat.gz','rb'))['X'];idx=labellist()
    cie=np.loadtxt(D/'CIE_xyz_1931_2deg.csv',delimiter=',');illum=np.loadtxt(D/'CIE_std_illum_D50.csv',delimiter=',')
    w=np.arange(380,781);coef=illum[np.searchsorted(illum[:,0],w),1,None]*cie[np.searchsorted(cie[:,0],w),1:]
    full=read(D/'geometry.json');spectra={}
    for r in sc:
        col=r['spectrum_column']-1;assert idx[r['munsell']]==col
        arr=native[:,col];sx=arr@coef/coef.sum(0);t=[np.cbrt(x) if x>(6/29)**3 else (x/(3*(6/29)**2)+4/29) for x in sx]
        chk=(116*t[1]-16,500*(t[0]-t[1]),200*(t[1]-t[2]));assert np.allclose(chk,r['lab'],rtol=0,atol=5e-12)
        recompute=sorted([c for c in full['train'] if c in r['donors']['global']],key=lambda k:(np.linalg.norm(np.array(full['all_lab'][k])-r['lab']),k))
        assert recompute[:3]==r['donors']['lab']
        spectra[r['chip']]=arr.tolist()
    save(D/RAW,spectra);sha=file_sha(D/RAW)
    first=next(i for i,c in enumerate(sc) if c['chip']=='C9' and c['train_half']==0)
    counter=next(i for i,c in enumerate(sc) if c['chip']=='D2' and c['train_half']==1)
    lib=ROOT/'frontend/node_modules/plotly.js/dist/plotly-gl3d.min.js'
    body=Path(__file__).with_name('chip_d50_view.html').read_text(encoding='utf8').replace('/*PLOT*/',lib.read_text(encoding='utf8')).replace('__DATA__',json.dumps(dict(cases=sc,coords=full['all_lab'],train=full['train'],test=full['test'],first=first,counter=counter,sha=sha),ensure_ascii=False,separators=(',',':')).replace('<','\\u003c'))
    license='<template>'+lib.with_suffix('.js.LICENSE.txt').read_text(encoding='utf8').replace('<','&lt;')+'</template>'
    for prefix,data in [('',None),('本机-',spectra)]:
        (D/(prefix+VIEW)).write_text(body.replace('__NATIVE__',json.dumps(data,separators=(',',':')))+license,encoding='utf8')
    save(D/'replay-index.json',[dict(chip=c['chip'],spec=c['munsell'],fold=c['train_half'],id=i) for i,c in enumerate(sc)])
    save(D/'validation.json',dict(first=first,counter=counter,cases=len(sc),lab=sc[first]['lab'],wave780=spectra[sc[first]['chip']][-1],files=['original laboratory measurements','CIE nominal D50','CIE 2 degree observer']))
def lookup(term):
    for c in read(D/'replay-index.json'):
        if term.casefold() in (c['spec'].casefold(),c['chip'].casefold()):print(json.dumps(dict(**c,replay=str(D/('本机-'+VIEW))+'#'+str(c['id'])),ensure_ascii=False))
if __name__=='__main__':build()
