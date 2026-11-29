"""Predict naming distributions for unseen hue pages and disjoint speaker panels."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import csv
import gzip
import json
import math
import re
import struct
import sys

import numpy as np
from scipy.io import loadmat
from chip_spectrum_prereg import D,ENTRY,read,save,file_sha

SECTORS='R YR Y GY G BG B PB P RP'.split()
PAIRS=dict(zip('A B C D E F G H'.split(),(2.5,5,7.5,10,1.25,3.75,6.25,8.75)))
def get_csv(n):
    with (D/'source'/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def parse_author_subset():
    with gzip.open(D/'source/sparse_chips_to_use.rda','rb') as f:b=f.read()
    i=b.index(b'sparse_chips_to_use')+len(b'sparse_chips_to_use')
    ty,n=struct.unpack_from('>II',b,i);assert (ty,n)==(16,80);i+=8;keys=[]
    for _ in range(n):
        kind,length=struct.unpack_from('>II',b,i);i+=8
        assert kind & 255==9;keys.append(b[i:i+length].decode('ascii'));i+=length
    assert len(set(keys))==80 and b[i:]==b'\x00\x00\x00\xfe'
    return set(keys)
def labellist():
    doc=(D/'source/README.txt').read_text()
    lines=['ABB2002']+[x.strip() for x in doc.split('ABB2002',1)[1].splitlines() if x.strip()]
    assert len(lines)==len(set(lines))==1600
    specs={}
    for i,v in enumerate(lines):
        m=re.fullmatch(r'([A-H])(RR|YR|YY|GY|GG|BG|BB|PB|PP|RP)(\d\d)(\d\d)',v)
        if not m:
            assert v.lower().startswith('neut');continue
        h,s,val,ch=m.groups();s=s[0] if s[0]==s[1] else s
        k=f'{PAIRS[h]:g}{s}{int(val)/10:g}/{int(ch)}'
        assert k not in specs
        specs[k]=i
    return specs
def huevec(spec):
    m=re.fullmatch(r'([\d.]+)([RYGBP]+)([\d.]+)/(\d+)',spec)
    num,sector,val,ch=m.groups();a=(SECTORS.index(sector)*10+float(num))*2*math.pi/100
    return num+sector,np.array([math.cos(a),math.sin(a),float(val)/10,float(ch)/16])
def build(variant=None):
    out=D/variant if variant else D
    out.mkdir(exist_ok=True)
    assert file_sha(ENTRY)==read(D/'protocol.json')['entrypoint_sha256']
    for hashes in ('source-hashes.json','corrected-source-hashes.json'):
        for name,x in read(D/hashes).items():assert file_sha(D/'source'/name)==x['sha256']
    assert read(D/'source-selection.json')['scored'] is False
    cells=parse_author_subset()
    rawmap=get_csv('Munsell_WCS_codes.csv');mapping={r['Our code']:r['OtHer code'].strip() for r in rawmap}
    notes={}
    if variant:
        assert variant in ('source-consensus','paper-table')
        audit=read(D/'specification-audit.json')
        assert set(audit['verified_paper_material'])==cells
        for chip in cells:
            published=audit['verified_paper_material'][chip]
            if mapping[chip]!=published:
                if variant=='source-consensus':notes[chip]='Paper table and author repository disagree'
                else:mapping[chip]=published
    assert len(mapping)==len(rawmap) and len({mapping[n] for n in cells})==len(cells)
    with gzip.open(D/'source/munsell380_780_1_glossy.mat.gz','rb') as f:m=loadmat(f)
    wl=m['lambda'].ravel();assert np.array_equal(wl,np.arange(380,781))
    phys=m['X'].T;assert phys.shape==(1600,401)
    orig=labellist();rfile='color labeling tsimane english spanish oct 2015 v4.csv'
    data=[r for r in get_csv(rfile) if r['Language']=='English' and r['Task']=='Open' and r['location'] in cells]
    codes=(D/'source/allfigs.R').read_text(encoding='utf8')
    official=re.findall(r'"([^"]+)"',re.search(r'ENGLISH_COLORS = c\((.*?)\)',codes,re.S)[1])
    assert len(official)==12
    annotations=defaultdict(lambda:defaultdict(Counter));omits=Counter()
    for row in data:
        c=row['location'];term=row['color'].strip().casefold()
        if not term or term=='na' or not row['subject']:omits['missing response']+=1;continue
        if term.isdigit():
            code=int(term);term=official[code-1] if 0<code<=len(official) else 'code-'+term
        annotations[c][row['subject']][term]+=1
    people=sorted({u for v in annotations.values() for u in v},key=lambda u:sha256(('chip-naming-3159|'+u).encode()).digest())
    halves=(set(people[:len(people)//2]),set(people[len(people)//2:]));assert not halves[0]&halves[1]
    spec={};raws={};features={};groups={};authorized={}
    for c in sorted(cells):
        k=mapping[c]
        if c in notes:omits['conflicting source identity']+=1;continue
        if k not in orig:omits['unmatched hue/value/chroma']+=1;continue
        r=np.asarray(phys[orig[k],20:321],dtype='<f8')
        if not np.isfinite(r).all() or r.min()<0 or r.mean()<=0:omits['invalid measurement']+=1;continue
        h,unit=huevec(k);br=math.log(max(float(r.mean()),1e-8))
        groups[c]=h;spec[c]=k;raws[c]=r
        features[c]={'spectrum':np.r_[np.sqrt(r/r.mean())/math.sqrt(len(r)),br],'brightness':np.array([br]),'printed':unit}
    keys=sorted(spec)
    terms=sorted({t for c in keys for rr in annotations[c].values() for t in rr})
    ix={s:i for i,s in enumerate(terms)};case_results=[]
    for c in keys:
        for j,half in enumerate(halves):
            all_y=[];nc=Counter()
            for u,rr in annotations[c].items():
                if u not in half:continue
                v=np.zeros(len(terms))
                for s,n in rr.items():v[ix[s]]=n;nc[s]+=n
                all_y.append(v/v.sum())
            authorized[c,j]=dict(y=np.mean(all_y,axis=0) if all_y else None,counts=dict(nc),people=len(all_y))
    methods=['spectrum','global','brightness','printed']
    strata=defaultdict(list);acc=defaultdict(list);worse=Counter();ties=Counter()
    for c in keys:
        for j in range(2):
            obs=authorized[c,1-j];q=obs['y']
            pool=[b for b in keys if groups[b]!=groups[c] and authorized[b,j]['y'] is not None]
            if q is None or len(pool)<3:omits['no complete panel']+=1;continue
            donors={m:(pool if m=='global' else sorted(pool,key=lambda b:(np.square(features[c][m]-features[b][m]).sum(),b))[:3]) for m in methods}
            loss=[];top=[];predictions={};tops={}
            for meth in methods:
                pred=np.mean([authorized[b,j]['y'] for b in donors[meth]],axis=0)
                assert np.isclose(pred.sum(),1) and all(groups[c]!=groups[b] for b in donors[meth])
                winner=int(np.argmax(pred));tops[meth]=terms[winner];predictions[meth]={terms[n]:float(pred[n]) for n in np.flatnonzero(pred)}
                loss.append(float(1-2*pred@q+pred@pred));top.append(float(q[winner]))
            for i,method in enumerate(methods[1:],1):
                worse[method]+=loss[0]>loss[i]+1e-12;ties[method]+=abs(loss[0]-loss[i])<=1e-12
            strata[groups[c]].append(loss);acc[groups[c]].append(top)
            case_results.append(dict(chip=c,munsell=spec[c],hue=groups[c],spectrum_column=orig[spec[c]]+1,train_half=j,held_people=obs['people'],observed=obs['counts'],predicted=predictions,top=tops,donors=donors,loss=dict(zip(methods,loss)),top1=dict(zip(methods,top))))
    gs=sorted(strata);g=np.stack([np.mean(strata[h],axis=0) for h in gs]);gp=np.stack([np.mean(acc[h],axis=0) for h in gs])
    allmeans=g.mean(0);bs=np.random.default_rng(3159).integers(len(g),size=(10000,len(g)))
    effects={}
    for j,k in enumerate(methods[1:],1):
        v=g[:,j]-g[:,0];lo,hi=np.quantile(v[bs].mean(1),[.005,.995])
        effects[k]=dict(delta=float(v.mean()),ci99=[float(lo),float(hi)],positive=int((v>0).sum()),gate=bool(v.mean()>.05 and lo>0 and (v>0).mean()>.5),worse_chip_folds=int(worse[k]),tied_chip_folds=int(ties[k]))
    gate=len(gs)>=12 and min(map(len,halves))>=8 and len(terms)>=4 and all(effects[k]['gate'] for k in ('brightness','global'))
    with (out/'case_results.jsonl').open('w',encoding='utf8') as f:
        for r in case_results:print(json.dumps(r,separators=(',',':')),file=f)
    miss=[dict(chip=c,spec=mapping[c],reason=notes.get(c,'No exact unique UEF spectrum or no usable original')) for c in sorted(cells-set(keys))]
    save(out/'missing.json',miss)
    save(out/'split-and-source.json',dict(file=rfile,panel_sha=[sha256('|'.join(sorted(u)).encode()).hexdigest() for u in halves],hues=gs,raw_range=[float(np.min(phys)),float(np.max(phys))],glossy_index=orig,terms=official,code_sha=file_sha(Path(__file__))))
    rec=dict(run=read(D/'registration.json')['id'],condition='matched glossy Munsell specification / different physical copies',requested=len(cells),matched=len(keys),scored=len(case_results),hues=len(gs),speakers=[len(u) for u in halves],all_selected_trials=len(data),used_observations=sum(sum(z['observed'].values()) for z in case_results),observed_names=len(terms),loss=dict(zip(methods,allmeans.tolist())),top1=dict(zip(methods,gp.mean(0).tolist())),comparisons=effects,passed=bool(gate),missing=miss,exclusions=dict(omits),model_forwards=0)
    save(out/'conclusion.json',rec);print(json.dumps(rec,ensure_ascii=False),flush=True)
if __name__=='__main__':build(sys.argv[1] if len(sys.argv)>1 else None)
