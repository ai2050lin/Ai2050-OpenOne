"""Predict the complementary, unscored colour chips using the viewing illuminant."""
from collections import Counter,defaultdict
from hashlib import md5,sha256
from pathlib import Path
from urllib.parse import urlencode
import gzip
import json
import sys
import math
import re

import numpy as np
import requests
from scipy.io import loadmat
from chip_spectrum_predict import get_csv,huevec,labellist,parse_author_subset
from chip_spectrum_prereg import D as P,ROOT,Client,checked_dir,read,save,file_sha,digest,validate_plan
D=P/'d50-complement';ENTRY=Path(__file__).resolve()
METHOD='chip-complement-d50-standard-observer.v1'
CIE={'CIE_std_illum_D50.csv':'e72757c3078b58e78ba63051be4b27b0','CIE_xyz_1931_2deg.csv':'17cca777db64b17170f06f67ce9d3ab7'}
RULE=dict(split='Freeze before opening per-chip labels for the complementary locations. Train exclusively on the original English 80-chip panel; predict only the other locations of MIT’s 160-chip design, absent from previous estimates. Both sides must have exact agreement of Table S2 and repository H/V/C and original physical spectrum. Exclude training chips of the same complete Munsell hue as each held chip, and exclude the same speaker. Use the previous hashed halves; people and study are the same across the parent experiment, not a new population. Prior whole-file marginal counts were inspected, not held-chip paired outcomes. No parameter fitting on the complementary items.',
    measure='CIE 1931 2° standard observer and nominal D50 at 1 nm, using the physically available 380..780 nm range with no extrapolation. Tristimuli = sums of illuminant * reflectance * CIE xbar/ybar/zbar. Divide by corresponding unit-reflecting white; use CIELAB with 6/29 breakpoint. Fix exactly three nearest reference chips in Euclidean Lab, uniform donor weights. Physical cutoffs and original raw-spectrum (400..700nm) distance as in 3159. Compare global, previous raw spectra, L* alone and printed H/V/C. Test identical input to the standard transformation for all chips, no held labels or answer words.',
    gate='New primary: >=12 different held chromatic hue series and both halves have >=8 independent observer IDs with eligible actual responses and >=4 observed terms. Lab improves whole-hue-mean multinomial Brier over raw spectrum, global and L* each >0.05, 99% paired whole-hue bootstrap lower>0 and majority of hue series positive. Printed code is the calibrated external comparison; superiority only if separately supported. Report missing/conflict, individual-agreement top-1 and failures. Physical calibration alone does not authorize assertions of object knowledge or an LLM intervention.')
def prepare(token):
    checked_dir(D,30*2**20,operation='未见色样光源与观察者积分复核')
    client=Client(token_file=token);parent=read(P/'closeout.json')
    rec=client.request('/runs/'+parent['run']+'/receipt?verify=true')
    assert rec['readback_verified'] and rec['receipt_sha256']==parent['receipt']
    parents={i['name']:i['sha256'] for i in rec['artifacts']}
    for n in ['protocol.json','source-hashes.json','corrected-source-hashes.json','specification-audit.json','source-consensus/conclusion.json']:assert parents[n]==file_sha(P/n)
    hits=[]
    for k,v in [('method',METHOD),('q','CIELAB'),('q','D50'),('q','色样')]:
        q=client.request('/runs?'+urlencode({k:v,'limit':20}));hits.append([k,v,q['total'],[i['id'] for i in q['items']]])
    save(D/'history.json',hits);assert hits[0][2]==0
    save(D/'parents.json',dict(receipt=parent,objects=parents,cie=CIE))
    plan=read(P/'protocol.json')
    code=file_sha(ENTRY)
    plan.update(title='标准观察者在另一批真实色卡上能否预料英语答词',objective='实测谱按实验光源与标准观察者转换后，能否跨另一批色样、未用色相及另一组说话者改进预测？',hypothesis='预注册的三邻居 CIELAB 方法优于原始谱距离、只看感知明度与总体三种对照。',principle=RULE['measure'],criteria=RULE['gate'],entrypoint_sha256=code)
    plan['analysis'].update(method_version=METHOD,selection=RULE|dict(cie=CIE,parent=parent['run']),code_sha256=code,scoring_sha256=digest(RULE))
    validate_plan(plan);pf=client.preflight(plan);save(D/'protocol.json',plan);save(D/'preflight.json',pf)
    assert any(i['run_id']==parent['run'] and i['suggestion']=='reuse_acquisition' for i in pf['matches'])
    run=client.start(pf,'cie-complement-'+digest(plan)[:18],'analysis_only','复用原测量；首次使用标准光源和观察者，固定上一批作供体，以仅在作者完整档案中出现的互补实物检验。',parent['run'])
    save(D/'registration.json',run)
    for n,k in CIE.items():
        p=D/n;data=requests.get('https://files.cie.co.at/'+n,timeout=(12,25))
        data.raise_for_status();assert md5(data.content).hexdigest()==k;p.write_bytes(data.content)
    print(run['id'],flush=True)
def score():
    assert read(D/'protocol.json')['entrypoint_sha256']==file_sha(ENTRY) and read(D/'registration.json')['state']=='running'
    repo={q['Our code']:q['OtHer code'].strip() for q in get_csv('Munsell_WCS_codes.csv')}
    subset=parse_author_subset();archive=read(P/'specification-audit.json')
    paper={c:archive['differences'].get(c,{}).get('paper',k) for c,k in repo.items() if re.fullmatch(r'[A-H](?:[1-9]|1[0-9]|20)',c)}
    assert len(paper)==archive['all_designations']==160 and {c:paper[c] for c in subset}==archive['verified_paper_material']
    assert dict((c,repo[c]) for c in paper if paper[c]!=repo[c])=={c:r['repository'] for c,r in archive['differences'].items()}
    m=loadmat(gzip.open(P/'source/munsell380_780_1_glossy.mat.gz','rb'));raw=m['X'].T;wave=m['lambda'].ravel();assert np.array_equal(wave,np.arange(380,781))
    for n,k in CIE.items():assert md5((D/n).read_bytes()).hexdigest()==k
    sp,cm=[np.loadtxt(D/n,delimiter=',') for n in CIE]
    take=lambda a:a[np.searchsorted(a[:,0],wave)]
    s,cm=take(sp),take(cm);assert np.array_equal(s[:,0],wave) and np.array_equal(cm[:,0],wave)
    weights=cm[:,1:]*s[:,1,None];white=weights.sum(0)
    xyz=(raw@weights)/white;delta=6/29
    transformed=np.where(xyz>delta**3,np.cbrt(xyz),xyz/(3*delta**2)+4/29)
    x,y,z=transformed.T;lab=np.asarray([116*y-16,500*(x-y),200*(y-z)]).T
    specs=labellist();info={};miss={}
    for c,k in paper.items():
        if k!=repo[c] or k not in specs:
            miss[c]='source identity conflict' if k!=repo[c] else 'missing measured original';continue
        idx=specs[k];a=raw[idx,20:321];h,pr=huevec(k);b=a.mean()
        info[c]=dict(hue=h,lab=lab[idx],brightness=lab[idx,:1],printed=pr,raw=np.r_[np.sqrt(a/b)/np.sqrt(301),math.log(b)])
    auth=read(P/'paper-table/split-and-source.json');official=auth['terms'];ann=defaultdict(lambda:defaultdict(Counter))
    rows=get_csv('color labeling tsimane english spanish oct 2015 v4.csv')
    for r in rows:
        if (r['Language'],r['Task'])!=('English','Open') or r['location'] not in paper:continue
        term=r['color'].lower().strip()
        if not term or term=='na':continue
        if term.isdigit():term=official[int(term)-1] if 0<int(term)<=len(official) else 'code-'+term
        ann[r['location']][r['subject']][term]+=1
    people=sorted({u for c in subset for u in ann[c]},key=lambda u:sha256(('chip-naming-3159|'+u).encode()).digest())
    halves=[set(people[:len(people)//2]),set(people[len(people)//2:])]
    assert [sha256('|'.join(sorted(h)).encode()).hexdigest() for h in halves]==auth['panel_sha']
    terms=sorted({t for c in info for rr in ann[c].values() for t in rr});index={t:i for i,t in enumerate(terms)};hist={}
    for c in info:
        for j,h in enumerate(halves):
            ys=[];counts=Counter();owners=set()
            for u,rs in ann[c].items():
                if u not in h:continue
                v=np.zeros(len(terms));counts.update(rs)
                for t,n in rs.items():v[index[t]]=n
                owners.add(u);ys.append(v/v.sum())
            if ys:hist[c,j]=np.mean(ys,axis=0),counts,owners
    methods=['lab','raw','brightness','global','printed'];cases=[];qrows=[];heldpeople=[set(),set()]
    train=sorted(subset&set(info));test=sorted(set(info)-subset)
    for c in test:
        for j in range(2):
            donor=[k for k in train if info[k]['hue']!=info[c]['hue'] and (k,j) in hist]
            if (c,1-j) not in hist or len(donor)<3:continue
            q,counts,owners=hist[c,1-j];heldpeople[1-j]|=owners
            losses={};tops={};best={};ds={};predictions={}
            for meth in methods:
                dd=donor if meth=='global' else sorted(donor,key=lambda a:(np.square(info[a][meth]-info[c][meth]).sum(),a))[:3]
                p=np.mean([hist[k,j][0] for k in dd],axis=0);assert all(not (owners&hist[k,j][2]) for k in dd)
                losses[meth]=float(1+p@p-2*p@q);tops[meth]=float(q[p.argmax()]);best[meth]=terms[p.argmax()];ds[meth]=dd
                predictions[meth]={terms[i]:float(p[i]) for i in np.flatnonzero(p)}
            cases.append(dict(chip=c,train_half=j,munsell=paper[c],hue=info[c]['hue'],lab=info[c]['lab'].tolist(),held_people=len(owners),observed=dict(counts),predicted=predictions,top=best,loss=losses,top1=tops,donors=ds,spectrum_column=specs[paper[c]]+1))
    gs=sorted({c['hue'] for c in cases})
    def avg(metric):return np.stack([np.mean([[r[metric][m] for m in methods] for r in cases if r['hue']==h],axis=0) for h in gs])
    loss=avg('loss');acc=avg('top1');bs=np.random.default_rng(3160).integers(len(gs),size=(10000,len(gs)));eff={}
    for i,meth in enumerate(methods[1:],1):
        d=loss[:,i]-loss[:,0];ci=np.quantile(d[bs].mean(1),[.005,.995]);eff[meth]=dict(delta=float(d.mean()),ci99=ci.tolist(),positive=int((d>0).sum()),worse=sum(r['loss']['lab']>r['loss'][meth]+1e-12 for r in cases),passed=bool(d.mean()>.05 and ci[0]>0 and (d>0).mean()>.5))
    labels={t for c in cases for t in c['observed']};gate=bool(len(gs)>=12 and min(map(len,heldpeople))>=8 and len(labels)>=4 and all(eff[k]['passed'] for k in ('raw','global','brightness')))
    for c in sorted(set(paper)-subset):qrows.append(dict(chip=c,munsell=paper[c],eligible=c in test,missing=miss.get(c),question='Predict English naming votes in withheld hue and different speakers from D50/2 degree spectral integration.'))
    for n,recs in [('case_results.jsonl',cases),('actual-questions.jsonl',qrows)]:
        with (D/n).open('w',encoding='utf8') as f:
            for r in recs:print(json.dumps(r,separators=(',',':')),file=f)
    save(D/'geometry.json',dict(xyz_white_unnormalized=white.tolist(),wavelength=[380,780,1],train=train,test=test,excluded=miss,all_lab={c:v['lab'].tolist() for c,v in info.items()}))
    s=dict(run=read(D/'registration.json')['id'],training=len(train),test=len(test),matched_scored=len({r['chip'] for r in cases}),hues=len(gs),speakers=list(map(len,heldpeople)),trials=sum(sum(r['observed'].values()) for r in cases),folds_scored=len(cases),response_terms=len(labels),gate=gate,comparisons=eff,mean_brier=dict(zip(methods,loss.mean(0).tolist())),individual_top1=dict(zip(methods,acc.mean(0).tolist())),model_forwards=0)
    save(D/'conclusion.json',s);print(json.dumps(s,ensure_ascii=False),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare(sys.argv[2])
    elif sys.argv[1]=='score':score()
