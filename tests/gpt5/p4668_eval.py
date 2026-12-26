"""Paired interventions; resample the highest grouping unit within each panel."""
from p4668_base import *
import itertools
import sys
import csv
panel=read(B/'panel.json')
kinds=['food','plant','latin','common','season']
labels=['skin','flesh','flower','leaf','order','season']
def rms(x):
    return float(np.sqrt(np.mean(x*x)))
def center(x):
    return x-x.mean(-1,keepdims=True)
def axis(x,key):
    if key=='red':
        return x[...,8:9]-x[...,4:5]
    if key=='order':
        return x[...,12:13]-x[...,11:12]
    if key=='season':
        return center(x[...,13:17])
    return center(x[...,:11])
def readout(role):
    if role==4:return slice(11,13)
    if role==5:return slice(13,17)
    return slice(0,11)
def extract(tag):
    path=B/tag[0]
    for k,h in read(path/'done.json').items():
        assert sha(path/k)==h
    rows=read(B/(tag+'.json'))['rows']
    role=np.array([v['role']for v in rows])
    obj=np.array([v['i']for v in rows])
    family=np.array([panel[i]['family']for i in obj])
    kind=np.array([panel[i]['kind']for i in obj])
    gold=np.array([v['gold'] if v['gold'] is not None else -1 for v in rows])
    raw=dict(np.load(path/'effects.npz'))
    return raw,role,obj,family,kind,gold
def summary(x):
    return [float(x[0]),*np.quantile(x[1:],[.025/6,1-.025/6]).tolist()]
def counts(family):
    names,idx=np.unique(family,return_inverse=True)
    n=len(names)
    draws=np.random.default_rng(4668).multinomial(n,np.ones(n)/n,5000)
    return np.vstack([np.ones(n),draws])[:,idx]
def partition(a,b,c,d,weights=None):
    effect=a-d
    write=(a-b+c-d)/2
    downstream=(a+b-c-d)/2
    cross=a-b-c+d
    assert np.max(abs(effect-write-downstream))<1e-10
    num=(effect*write).sum(-1)
    den=(effect*effect).sum(-1)
    share=float(num.sum()/den.sum())
    detail=[share,rms(write),rms(downstream),rms(cross),rms(effect),rms(a),rms(d)]
    if weights is None:return detail,None
    return detail,(weights@num)/(weights@den)

def run(tag):
    raw,r,obj,fam,kind,gold=extract(tag)
    keys=list(raw['names'])
    result=dict(audit=read(B/tag[0]/'audit.json'),behavior={},atlas={},effects={},primary={})
    endpoints=raw['natural'].astype(float)
    damage=raw['damaged'].astype(float)
    source=raw['source']
    valid=fam!='null'
    for part in kinds:
        for j in range(6):
            h=(kind==part)&(r==j)&(gold>=0)&valid
            if not h.any():continue
            null='plant' if part in ['common','latin']else part
            un=(kind==null)&(r==j)&~valid
            cut=readout(j)
            good=endpoints[h,cut].argmax(1)==gold[h]
            bad=damage[h,cut].argmax(1)==gold[h]
            prior=endpoints[un,cut][0].argmax()
            result['behavior'][part+'_'+labels[j]]=[int(h.sum()),int(good.sum()),int((gold[h]==prior).sum()),int((good&~bad).sum()),int((~good&bad).sum())]
    full={}
    signatures={}
    for k in layers:
        for steps in sorted(set([0,2,5,39-k])):
            key=f'b{k}d{steps}'
            vals=raw[key].astype(float)
            effect={name:values-vals[0] for name,values in zip(keys,vals)}
            ed=result['effects'][key]={}
            atlas=result['atlas'][key]={}
            if steps==39-k:
                full[k]=np.stack([effect[x] for x in ['one0','one1','one2','one3','one4','group5_0','group6_0']],axis=1)
            for part in kinds:
                here=valid&(kind==part)
                levels=np.unique(r[here])
                names=['one'+str(j)for j in range(5)]+['group5_0','group6_0']
                maps={}
                for j in levels:
                    h=here&(r==j)
                    maps[labels[j]]={}
                    for measure in ['red','color','order','season']:
                        maps[labels[j]][measure]=[rms(axis(effect[name][h],measure))for name in names]
                atlas[part]=maps
                for j,m in itertools.combinations(levels,2):
                    h=np.where(here&(r==j))[0]
                    q=np.where(here&(r==m))[0]
                    assert np.array_equal(obj[h],obj[q])
                    pair=part+'_'+labels[j]+'_'+labels[m]
                    main=pair=='plant_flower_leaf'
                    record=ed[pair]={}
                    shifts=len(levels)
                    p=(m-j)%shifts
                    assert np.array_equal(source[p,h],q)
                    ws=counts(fam[h]) if main else None
                    for measure in ['red','color','order','season']:
                        out=record[measure]={}
                        matrix={}
                        for group in ['from20_','from28_','from34_','group5_','group6_','rot0_','rot1_','rot2_']:
                            arm=effect[group+'0']
                            data=[arm[h],effect[group+str(p)][h],effect[group+str(shifts-p)][q],arm[q]]
                            detail,rat=partition(*[axis(a,measure)for a in data],ws if measure=='red' else None)
                            out[group]=detail
                            if rat is not None:matrix[group]=rat
                        if main and measure=='red':
                            signatures[key]=matrix
                        fixed=[]
                        for z in range(4):
                            pos=axis(effect[f'fixed{z}+'],measure)
                            neg=axis(effect[f'fixed{z}-'],measure)
                            grad=(pos-neg)*.5
                            fixed.append([rms(grad[h]-grad[q]),rms(grad[np.r_[h,q]]),rms((pos+neg)[np.r_[h,q]]*.5)])
                        out['fixed']=fixed
    def cell(k,d,group='native'):
        use=signatures[f'b{k}d{d}']
        if group=='random':return np.mean([use[f'rot{j}_'] for j in range(3)],axis=0)
        if group=='native':group=f'from{k}_'
        return use[group]
    for g in ['native','random','from20_','from28_','from34_','group5_','group6_']:
        change=cell(34,5,g)-cell(20,19,g)
        equal=cell(34,5,g)-cell(20,5,g)
        result['primary'][g]=dict(full=summary(change),equal=summary(equal),tail=summary(change-equal))
    for end in [5,19]:
        gap=cell(34,5)-cell(20,end)-cell(34,5,'random')+cell(20,end,'random')
        result['primary'][f'net{end}']=summary(gap)
    for k in layers:
        result['primary'][f'source{k}']=summary(cell(k,5,'from34_')-cell(k,5,'from20_'))
    result['aliases']={}
    for k,arr in full.items():
        sig=[]
        for typ in ['latin','common']:
            x=arr[kind==typ].reshape(80,4,7,17)
            sig.append(center(x[...,:11]))
        a,b=[(x-x.mean(axis=1,keepdims=True)).reshape(80,-1) for x in sig]
        a,b=[v/np.linalg.norm(v,axis=1,keepdims=True)for v in (a,b)]
        ids=np.arange(80)
        names=[o for o in panel if o['kind']=='latin']
        peers=[o for o in panel if o['kind']=='common']
        assert all(names[i]['identity']==peers[i]['identity'] and names[i]['family']==peers[i^1]['family']for i in ids)
        diff=(a*(b-b[ids^1])).sum(1).reshape(40,2).mean(1)
        w=counts(np.arange(40))
        result['aliases'][k]=[float((a*b).sum(1).mean()),float((a*b[ids^1]).sum(1).mean()),*summary(w@diff/40)]
    with open(B/(tag+'_items.csv'),'w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f)
        w.writerow(['name','panel','role','gold','native','damaged']+[f'B{k}_{z}_red_green' for k in layers for z in labels[:5]+['broad','active']])
        for i,idx in enumerate(obj):
            cut=readout(r[i])
            w.writerow([panel[idx]['name'],kind[i],labels[r[i]],gold[i] if gold[i]>=0 else '',endpoints[i,cut].argmax(),damage[i,cut].argmax(),*[v for k in layers for v in axis(full[k][i],'red').ravel()]])
    write(B/(tag+'_summary.json'),result)
if __name__=='__main__':
    check_write(B,1<<27)
    for tag in sys.argv[1:]:run(tag)
