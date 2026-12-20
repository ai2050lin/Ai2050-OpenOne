"""Absolute donor A-to-B responses with independent receiver and donor names."""
from p4511_base import *
S11=BASE11/'effects';SD=S11/'local'
METHODS=['both','otherFrame','B28','B30','otherPart','center','roll','adj']
def tensors(y):
    # [frame,genus,part,recipient species,recipient name,donor name,color]
    y=y.reshape(2,85,2,2,2,32,-1)
    for j,key in enumerate(METHODS):
        w=y[...,j*4:j*4+4,:]
        d=w[...,1::2,:]-w[...,::2,:]
        d=d.copy()
        d[:,:,:,1]*=-1
        d[:,:,:,:,1]=d[:,:,:,:,1,::-1].copy()
        yield key,d
def norm(x):return (x*x).reshape(len(x),-1).sum(1)
def energy(x):return float(np.sqrt(norm(x).mean()))
def contrasts(q,a,ok):
    f=fam(q)[ok];a=a[ok]
    def cc(x):
        den=norm(x)
        r=den-.5*norm(x-x[:,:,::-1])
        d=den-.5*norm(x-x[:,:,:,::-1])
        return den,r,d
    den,r,d=cc(a)
    def stats(u):return ratio(u,den,f)
    groups,ids=np.unique(f,return_inverse=True)
    families=np.bincount(ids,weights=den);cut=np.argmax(families)
    keep=ids!=cut
    zn,rz,dz=cc(a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-15))
    # Paired 2 x 2 factorial terms, before averaging over recipient species.
    avg=a.mean((2,3),keepdims=True)
    ra=a.mean(3,keepdims=True)-avg;da=a.mean(2,keepdims=True)-avg
    pieces=[norm(avg)*4,norm(ra)*2,norm(da)*2,norm(a-avg-ra-da)]
    eq(sum(pieces),den)
    R=stats(r);D0=stats(d);diff=stats(r-d)
    return dict(n=len(a),families=len(groups),receiver=R,donor=D0,gap=diff,
        normalized=[float(rz.sum()/zn.sum()),float(dz.sum()/zn.sum())],largest=str(groups[cut]),
        withoutLargest=float((r[keep]-d[keep]).sum()/den[keep].sum()),
        perGenus=float(np.mean((r-d)/np.maximum(den,1e-15))),rms=energy(a),
        components={k:stats(p) for k,p in zip(['shared','receiver','donor','interaction'],pieces)},
        passed=bool(R[0]>.5 and D0[0]<.30 and diff[0]>.30 and diff[1]>0),
        reverse=bool(R[0]<.30 and D0[0]>.5 and diff[0]<-.30 and diff[2]<0))
def dosecheck(data,mode,frame,organ):
    scores={}
    for l in [28,30]:
        a=data[mode+str(l)].reshape(2,85,2,4,6)[frame,:,organ].astype(float)
        rms=np.sqrt((a*a).mean((0,1)))
        ratios=rms[2:]/rms[2]
        good=(a[...,2:]>0).all(-1)
        scores[str(l)]=dict(rms=rms.tolist(),matched=ratios.tolist(),nonzero=float(good.mean()),
           passed=bool(good.mean()>=.99 and ratios.min()>=.95 and ratios.max()<=1.05))
    return scores
def concord(q,a,b0):
    return ratio(norm(a)+norm(b0)-norm(a-b0),norm(a)+norm(b0),fam(q))
def behavior(q):
    raw=np.load(D11/'scores.npz');m=['native','tail32'];c=q['design']['colors']
    y=np.stack([raw[k][:,:,:11].argmax(-1) for k in m])
    stable=jt.rowsets(q)[np.arange(N)%680//8]&(np.arange(N)%8<4)
    agree=(y[0]==y[1]);base=agree[:,28]&agree[:,1]
    orig=base&(y[0,:,28]!=y[0,:,1]);keep=base&~orig
    need(stable.sum()==168 and orig.sum()==88 and keep.sum()==1237,'cohort')
    rep=dict(consistent=int(base.sum()),switches=int(orig.sum()),stable=int(stable.sum()),arms={})
    for j,name in enumerate(NAMES11):
        hit=(y[:,:,j]==y[:,:,1]).all(0)
        changed=(y[:,:,j]!=y[:,:,28]).any(0)
        rep['arms'][name]=dict(hits=int((orig&hit).sum()),extra=int((keep&changed).sum()),
            extraConsistent=int((keep&changed&agree[:,j]).sum()),stableEither=int((stable&changed).sum()),
            stableBoth=int((stable&changed&agree[:,j]).sum()),topBoth=int((agree[:,28]&agree[:,j]&changed).sum()))
    rep['paired']={}
    for j,k in enumerate(METHODS):
        a,b0=4*j,4*j+2
        hit=(y[:,:,a]==y[:,:,b0]).all(0)&(y[:,:,a+1]==y[:,:,b0+1]).all(0)
        rep['paired'][k]=dict(replicate88=int((hit&orig).sum()),stableEither=int((stable&~hit).sum()))
    rows=[]
    for i,v in enumerate(testrows(q)):
        rows.append(dict(case=v['case_id'],noun=v['noun'],stable=bool(stable[i]),event=bool(orig[i]),
            reference='' if v['gold'] is None else c[v['gold']],
            **{k+str(j):c[int(y[h,i,j])] for h,k in enumerate(m) for j in range(32)}))
    return rep,rows
def evaluate(q,log):
    u=np.load(D11/'units.npz');summary={};tab=[];doses={};checks={}
    top,cases=behavior(q)
    for h,(mode,v) in enumerate(data07(D11)):
        panels=dict(ten=v['ten'],eleven=v['eleven'],trio=u[mode][...,:3].astype(float),unit9998=u[mode][...,3:].astype(float))
        for j,frame in enumerate(FRAMES):
            for p,organ in enumerate(['flower','fruit']):
                tag=mode+'_'+frame+'_'+organ;ds=doses[tag]=dosecheck(u,mode,j,p)
                need(all(z['passed'] for z in ds.values()),'dose '+tag)
                for key,data in panels.items():
                    t=dict(tensors(data))
                    for k,Y in t.items():
                        a=Y[j,:,p]
                        for part,ok in [('all',np.ones(85,bool)),('known',jt.rowsets(q))]:
                            if part=='known' and (key!='ten' or k not in ('both','center')):continue
                            r=contrasts(q,a,ok)
                            if part=='all':
                                r.update(versusBoth=concord(q,a,t['both'][j,:,p]),rmsRelative=energy(a)/energy(t['both'][j,:,p]))
                                if k=='both':
                                    r['donorFrame']=concord(q,a,t['otherFrame'][j,:,p])
                                    r['receiverFrame']=concord(q,a,t['otherFrame'][1-j,:,p])
                                    r['receiverPart']=concord(q,a,t['otherPart'][j,:,1-p])
                            code='_'.join([tag,key,k,part]);summary[code]=r
                            tab.append(dict(panel=tag,space=key,intervention=k,group=part,
                                receiver=r['receiver'][0],donor=r['donor'][0],gap=r['gap'][0],lower=r['gap'][1],upper=r['gap'][2],
                                interaction=r['components']['interaction'][0],perGenus=r['perGenus'],withoutLargest=r['withoutLargest'],
                                normalizedReceiver=r['normalized'][0],normalizedDonor=r['normalized'][1],rms=r['rms'],passed=r['passed'],reverse=r['reverse']))
                checks[tag]=all(summary[tag+'_ten_'+k+'_all']['passed'] for k in ('both','center'))
            log(mode+' '+frame,h*2+j+1,4)
    return dict(panels=summary,doses=doses,main=checks,top=top),cases,tab
if __name__=='__main__':stage11(S11,evaluate,'As cross design. Negative controls and ancillary summaries descriptive. Alias top hits require both original endpoints with both precisions.')
