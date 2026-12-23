"""Analyze frozen factorial and mutually isolated branches. No choice labels used for interventions."""
from p4566_material import *
from functools import lru_cache
import math
@lru_cache(None)
def draws(labels):
    uniq,inv=np.unique(labels,return_inverse=True)
    den=len(uniq)
    return np.random.default_rng(4566).multinomial(den,np.full(den,1/den),4000).astype('f8'),inv
def estimate(labels,x,den=None):
    if not len(x):return [None]*3
    mult,inv=draws(tuple(labels))
    d=np.ones(len(x)) if den is None else den
    a=np.bincount(inv,weights=x);b=np.bincount(inv,weights=d)
    if b.sum()<1e-12:return [None]*3
    vals=[a.sum()/b.sum(),None,None]
    if len(a)>=5:
        div=mult@b
        if np.all(div>0):vals[1:]=np.quantile((mult@a)/div,[.025,.975]).tolist()
    return vals
def write(dest,rows):
    with dest.open('x',encoding='utf-8',newline='')as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def sq(x):return (x*x).sum(-1)
def analyze(tag):
    check_write(DIR,512*2**20)
    path=DIR/tag;d=path/'local'
    ix=jsonread(d/'index.json');need(ix['state']=='completed','capture')
    check(path/'offline_plan.json',ix['plan'])
    check(d/'field.npz',ix['files']['field.npz'])
    p=jsonread(path/'offline_plan.json');arms=p['design']['arms']
    check(DIR/'material.json',p['dependencies']['material'])
    r=jsonread(DIR/'material.json')['rows'];n=len(r)
    dest=DIR/'measure';dest.mkdir()
    f=np.load(d/'field.npz')
    v=f['score'].astype(float);q=f['route'][:,12,1].astype(float)
    head=f['heads'].view('<u2').astype('<u4');head=(head<<16).view('<f4')
    trace=f['trace'].astype(float)
    delta=v-v[:,:1];delta-=delta.mean(-1,keepdims=True)
    s=sq(delta)
    need(np.max(s[:,[0,22,30]])==0 and np.array_equal(v[:,[19,20,21]],v[:,[6,5,3]]),'restores')
    select=np.where((v==v.max(-1,keepdims=True)).sum(-1)==1,v.argmax(-1),-1)
    gold=np.array([x['gold']for x in r]);labeled=gold>=0;correct=(gold[:,None]==select)&labeled[:,None]
    loss=correct[:,:1]&~correct;gain=~correct[:,:1]&correct
    margin=np.take_along_axis(v,gold.clip(0)[:,None,None],-1)[...,0]-np.where(np.arange(11)==gold[:,None,None],-np.inf,v).max(-1)
    idx=np.arange(n)
    lab=np.array([x['family'] if x['panel']=='flower'else x['obj'] for x in r])
    name=np.array([x['group']for x in r])
    clean=np.array([not x['padded']for x in r])
    labeledPart=labeled&(idx<2624);plant=idx>=2624
    match=np.array([x.get('eligible',False)for x in r])
    strict=np.array([x.get('strict',False)for x in r])
    tax=idx%4<2
    scopes=dict(parts=labeledPart,fruit=labeledPart&(name=='fruit'),bird=labeledPart&(name=='bird'),veg=labeledPart&(name=='food'),open=~labeled,
        unpadded=labeledPart&clean,flower=plant,matched=match,taxon=match&tax,alternate=match&~tax,strict= strict,strictTaxon=strict&tax,strictAlt=strict&~tax)
    Pwr=f['power'].astype(float)
    eligible=(Pwr[:,36]>0)&(np.max(abs(Pwr[:,26:29]/Pwr[:,36,None].clip(1e-12)-1),1)<=.03)
    donor=(Pwr[:,32]>0)&(np.max(abs(Pwr[:,33:36]/Pwr[:,32,None].clip(1e-12)-1),1)<=.03)
    additive=delta[:,[1,2,4]].sum(1)
    nonlinear=delta[:,7]-additive
    cubic=nonlinear-delta[:,[3,5,6]].sum(1)+2*additive
    need(np.allclose(cubic,delta[:,7]-delta[:,[3,5,6]].sum(1)+additive),'inclusion')
    pooled=[];effects=[];links=[]
    for group,mask in scopes.items():
        g=lab[mask];total=int(mask.sum());observable=bool(labeled[mask].all())
        for j,arm in enumerate(arms):
            use=mask&eligible if 26<=j<=28 else mask&donor if 23<=j<=25 else mask
            a=s[use,j]
            result=estimate(lab[use],a)
            recover=estimate(lab[use],s[use,7]-a,s[use,7])
            effects.append(dict(group=group,arm=arm,n=int(use.sum()),clusters=len(np.unique(lab[use])),score=result[0],lo=result[1],hi=result[2],
                recovery=recover[0],recLo=recover[1],recHi=recover[2],changed=int((select[use,j]!=select[use,0]).sum()),
                correct=int(correct[use,j].sum())if observable else None,loss=int(loss[use,j].sum())if observable else None,gain=int(gain[use,j].sum())if observable else None,
                marginLoss=(margin[use,0]-margin[use,j]).mean()if observable and use.any()else None))
        def row(key,arr,keep=mask,den=None):
            ans=estimate(lab[keep],arr[keep],den[keep] if den is not None else None)
            pooled.append(dict(group=group,metric=key,n=int(keep.sum()),clusters=len(set(lab[keep])),avg=ans[0],lo=ans[1],hi=ans[2]))
        if observable:row('natural',correct[:,0].astype(float))
        row('jointMinusControl',s[:,7]-s[:,14])
        row('doseMinusActive',s[:,26]-s[:,27],mask&eligible)
        row('doseMinusRandom',s[:,26]-s[:,28],mask&eligible)
        row('jointMinusControlMargin',margin[:,14]-margin[:,7],mask&labeled)
        row('doseMinusActiveMargin',margin[:,27]-margin[:,26],mask&eligible&labeled)
        row('donorVsWrong',s[:,24]-s[:,23],mask&donor,s[:,7])
        row('donorVsOtherPart',s[:,25]-s[:,23],mask&donor,s[:,7])
        row('nonaddRatio',sq(nonlinear),mask,s[:,7])
        row('threeWayRatio',sq(cubic),mask,s[:,7])
        for j in (1,2,4):row('singleMinusCtrl'+str(j),s[:,j]-s[:,j+7])
        for j in [1,2,4,7,14,18,23,24,26,27,28,29,31]:
            for u,layer in enumerate([12,13,16,19,28,34,39]):
                vals=trace[mask,u,j].mean(0)
                links.append(dict(group=group,arm=arms[j],layer=layer,n=total,gateL2=vals[0],productL2=vals[1],hiddenL2=vals[2]))
    write(dest/'effects.csv',effects);write(dest/'tests.csv',pooled);write(dest/'propagation.csv',links)
    # Order and distance are paired within the very same item, part, and form.
    factors=[]
    raw=np.array([x['pos'][7]-x['pos'][5] for x in r])
    metric=dict(distance=raw,correct=correct[:,0].astype(float),joint=s[:,7],control=s[:,14],headZero=s[:,18],phaseFar=s[:,29],phaseNear=s[:,31])
    for u,h in enumerate([3,17,6]):
        metric.update({f'{k}{h}':z for k,z in [
            ('mass',q[:,h,0]),('V',q[:,h,1]),('sdpa',q[:,h,2]),('cut',s[:,1<<u]),('zero',s[:,15+u]),
            ('Kfar',f['phase'][:,0,u]-q[:,h,0]),('Knear',f['phase'][:,1,u]-q[:,h,0]),
            ('headChange',np.linalg.norm(head[:,0,u]-head[:,1,u],axis=-1))]})
    for group,mask in list(scopes.items())[:6]:
        for title,x in metric.items():
            if title=='correct'and group=='open':continue
            a=x[:2624].astype(float).reshape(164,2,2,2,2).transpose(0,1,4,2,3).reshape(164,4,4)
            take=mask[:2624].reshape(164,2,2,2,2).transpose(0,1,4,2,3).reshape(164,4,4)
            need((take==take[:,:,:1]).all(),'paired')
            for form in ['all','0','1']:
                keep=take[:,:,0].copy()
                if form=='0':keep[:,2:]=False
                if form=='1':keep[:,:2]=False
                valid=keep.any(1)
                u=(a*keep[:,:,None]).sum(1)[valid]/keep.sum(1)[valid,None]
                if not len(u):continue
                x0,x1,x2,x3=u.T
                def add(key,arr):
                    v=estimate(lab[:2624:16][valid],arr)
                    factors.append(dict(group=group,metric=title,form=form,contrast=key,n=len(u),avg=v[0],lo=v[1],hi=v[2]))
                for key,arr in zip(['NPnear','NPfar','PNnear','PNfar','order','distance','interaction'],
                    [x0,x1,x2,x3,(x0+x1-x2-x3)*.5,(x0+x2-x1-x3)*.5,x0-x2-x1+x3]):add(key,arr)
    write(dest/'factorial.csv',factors)
    # Compare like parts for native head shares and product responses within the 2 by 2 design.
    overlaps=[]
    for mode,data in [('route',q[:2624,:,0]),('gate',None),('z',None)]:
        if data is None:
            rawfield=np.load(d/(mode+'12.npy'),mmap_mode='r')[:,1]
            data=(rawfield.view('<u2').astype('<u4')<<16).view('<f4')
        den=sq(data.astype('f8'))
        need((den>0).all(),'zero')
        share=(data**2/den[:,None]).reshape(164,2,2,2,2,-1)
        overlap=np.minimum(share[:,:,:,:,0],share[:,:,:,:,1])
        for group,mask in list(scopes.items())[:6]:
            take=mask[:2624].reshape(164,2,2,2,2).all((2,3,4))
            valid=take.any(1)
            obj=(overlap*take[:,:,None,None,None]).sum(1)[valid]/take.sum(1)[valid,None,None,None]
            for h in (['all',3,17,6] if mode=='route'else ['all']):
                if not len(obj):continue
                y=obj.sum(-1) if h=='all'else obj[:,:,:,h]
                for key,arr in [('order',y[:,0].mean(1)-y[:,1].mean(1)),('distance',y[:,:,0].mean(1)-y[:,:,1].mean(1)),('confounded',y[:,0,1]-y[:,1,0])]:
                    v=estimate(lab[:2624:16][valid],arr)
                    overlaps.append(dict(group=group,mode=mode,head=h,contrast=key,n=len(y),avg=v[0],lo=v[1],hi=v[2]))
        del data,share
    write(dest/'overlap.csv',overlaps)
    save(dest/'index.json',dict(phase=4566,run=tag,source=sha(d/'index.json'),script=sha(Path(__file__)),end=clock(),files={v.name:sha(v) for v in dest.iterdir()}))
    print('analysis complete',eligible.sum(),donor.sum())
if __name__=='__main__':analyze(sys.argv[-1])
