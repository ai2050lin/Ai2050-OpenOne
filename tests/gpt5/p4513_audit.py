"""Same-node validation by direct indexing, unbatched family reduction, and file inventory."""
from p4513_test import *
from p4513_gate import GR13
from p4513_names import NR13
from p4513_effects import EF13
from p4513_common import COMMON,common_spec
def inspect13(q):
    valid13(q);fixture13();verify_new(q)
    need(anchors13()==read(D13/'index.json')['anchors'],'controls')
    checks={};delays={}
    for r in [R13,EF13,NR13,GR13,FR13,WR13,COMMON,BASE13/'failed_query',BASE13/'failed_rejoin']:
        d=r/'local';ix=read(d/'index.json');p=read(r/'offline_plan.json')
        need(file_sha(r/'offline_plan.json')==ix['plan']==digest(p) and ix['files']==src.inventory(d),'integrity '+r.name)
        checks[r.name]=file_sha(d/'index.json')
        failed=r.name.startswith('failed')
        need(ix['state']==('failed' if failed else 'completed'),'status')
        if failed:
            delays[r.name]=ix['error'].strip().splitlines()[-1]
            need(not (d/'scores.npz').exists(),'failure')
        if r in [EF13,GR13,NR13,WR13,COMMON]:
            need(p['source']==checks['attention'] and p['code']==file_sha(HERE/('p4513_'+r.name+'.py')),'source')
            if r==WR13:need(p['spec']['source']==checks['wording'],'wording')
            if r==COMMON:need(p['spec']['new']==checks['wording'] and p['spec']['spec']==common_spec()==read(BASE13/'common_spec.json'),'common')
    return checks,delays
def audit_scores(q,d,r,frames):
    report=read(r/'local'/'conclusion.json')
    shared=read(COMMON/'local'/'conclusion.json')['panels']
    name=read(NR13/'local'/'conclusion.json') if d==D13 else None
    raw=np.load(d/'scores.npz');unit=np.load(d/'units.npz')
    ids=np.load(d/'donors.npy')
    need(np.array_equal(ids,np.arange(len(ids))[:,None,None]^np.array([[0,2,4,6],[1,3,5,7]])),'names')
    checks=0;draws=0;forms=0
    for m in ['native','tail32']:
        for space,z in [('ten',color(raw[m])),('eleven',center(raw[m])),('trio',unit[m][...,:3].astype(float)),('unit9998',unit[m][...,3:].astype(float))]:
            for j,fr in enumerate(frames):
                for p,organ in enumerate(['flower','fruit']):
                    for k,a in enumerate(['first','last']):
                        key='_'.join([m,fr,organ,a,space])
                        results=report['panels'][key]
                        i=680*j+8*np.arange(85)[:,None]+4*k+np.arange(4)
                        pin=2*(p^k)
                        w=z[i,:,pin+1]-z[i,:,pin]
                        t=w[:,:,5]-w[:,:,4]
                        if space in ['ten','eleven']:
                            aa=z[i,5,pin]-z[i,4,pin]
                            bb=z[i,5,pin+1]-z[i,4,pin+1]
                            eq(bb-aa,t)
                            rr=shared['_'.join([m,fr,str(k),str(p),space])]
                            eq(ratio(.5*norm(aa+bb),norm(aa)+norm(bb),fam(q)),rr['share'])
                            eq(rr['gap']['R'][0],results['focus']['R'][0]);draws+=1
                        for h,c in PAIRS13:
                            for best,other in [(h,c),(c,h)]:
                                x=w[:,:,ARM.index(best)]-w[:,:,4]
                                y=w[:,:,ARM.index(other)]-w[:,:,4]
                                v=results[best]
                                eq(score0(t,x),v['R'][0]);eq(score0(t,y),v['simple'][0])
                                eq((t*x).sum()/(t*t).sum(),v['signed'][0]);checks+=1
                                if space=='ten' and best in ('focus','competition','K25','K26'):
                                    ref=fit01(q,t,x,y)
                                    for j0 in ('R','simple','gain','signed'):eq(v[j0],ref[j0])
                                    draws+=1
                        # Absolute donor species stored at relative pin 0/1, name at group 0/24.
                        def direct(sr,rn,dn,b):
                            row=680*j+8*np.arange(85)+4*k+2*sr+rn
                            arm=b+(24 if rn!=dn else 0)
                            return z[row,arm,pin+1-sr]-z[row,arm,pin+sr]
                        for kind,lo,hi in [('T',1,3),('K',4,5)]:
                            def effect(s,r,n):return direct(s,r,n,hi)-direct(s,r,n,lo)
                            for what in ['U','S']:
                                def get(r,n):
                                    a=effect(0,r,n);b=effect(1,r,n)
                                    return b-a if what=='U' else (a+b)/2
                                v=name['panels'][key+'_'+kind+'_'+what] if name else results[kind+what]
                                a0,b0,c0,d0=[get(rr,nn) for rr in [0,1] for nn in [0,1]]
                                for tag,x,y in [('receiver',np.hstack([a0,b0]),np.hstack([c0,d0])),('donor',np.hstack([a0,c0]),np.hstack([b0,d0])),('both',a0,d0)]:
                                    co=2*(x*y).sum()/((x*x).sum()+(y*y).sum())
                                    eq(co,v[tag][0]);forms+=1
                                    if space=='ten':eq(concord(q,x,y),v[tag]);draws+=1
    top=[]
    for m in ['native','tail32']:
        z=raw[m][...,:11];a=np.sort(z,axis=-1)
        top.append(np.where(a[...,-1]>a[...,-2],np.argmax(z,axis=-1),-1))
    common=np.where(top[0]==top[1],top[0],-1)
    valid=(common[:,1]>=0)&(common[:,3]>=0)
    change=valid&(common[:,1]!=common[:,3]);same=valid&~change
    for j,h in enumerate(ARM[:24]):
        v=report['top'][h];hit=(common[:,j]==common[:,3])
        need((change&hit).sum()==(v['changed']['hit'] if name else v['restore']) and
             (same&hit).sum()==(v['same']['hit'] if name else v['keep']),'top '+h)
    return dict(metrics=checks,names=forms,draws=draws,top=24)
def gatecheck():
    metrics=read(GR13/'local'/'conclusion.json')['metrics']
    stat={}
    for l in [25,26]:
        data=np.load(D13/f'b{l}.npz')
        k=f64(data['partK']);v=f64(data['partV'])
        alt=np.arange(N)^4
        for h,path in enumerate(['PV','PKV']):
            q=f64(data['q'][:,h]);s=data['logother'][:,h].astype(float)
            def p(idx):
                a=np.einsum('nhd,nhd->nh',q,k[idx][:,np.arange(40)//5])/np.sqrt(128.)
                return np.exp(a-np.logaddexp(a,s))
            dp=p(alt)-p(np.arange(N))
            delta=dp[:,:,None]*(v[alt][:,np.arange(40)//5]-data['meanOther'][:,h])
            truth=(f64(data['H1'][:,h])-f64(data['H0'][:,h])).reshape(delta.shape)
            error=float(np.sqrt(norm(truth-delta).sum()/norm(truth).sum()))
            eq(error,metrics[str(l)][path]['relative']);stat[str(l)+path]=error
    return stat
def main():
    q=check13();checks,failed=inspect13(q)
    stats={}
    for d,r,frames in [(D13,EF13,FRAMES),(FD13,WR13,['botany'])]:
        stats[r.name]=audit_scores(q,d,r,frames)
    out=dict(phase=4513,receipt=None,scope=SCOPE13,prior=REF13,stages=checks,snapshot=q['snapshot'],
         code={p.name:file_sha(p) for p in HERE.glob('p4513_*.py')},failures=failed,gate=gatecheck(),checks=stats,
         status='Same-node independent formulas. One held frame. No unseen species, no persistent edit.')
    p=BASE13/'audit.json'
    if not p.exists():save(p,out)
    need(read(p)==out,'audit')
    print(parent.now(),stats,file_sha(p))
if __name__=='__main__':main()
