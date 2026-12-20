"""Post hoc checks restricted to the same P4508 color questions. No GPU."""
from p4508_local import *
from p4496_verify import eq,score0
TARGET=OUT/'guard'
METHODS=['read','all','embedding','spelling','E27']
def proposal():
    return dict(code=file_sha(Path(__file__)),parent=file_sha(OUT/'audit.json'),direct=file_sha(OUT/'direct/local/index.json'),
        scope=SCOPE,offline=True,receipt=None,
        question='Are the continuous 9998 changes still white-selective on the 21 consistently answered flower pairs? Does high background similarity explain the gap between joint and independent name recognition?',
        method='Same endpoints in the natural terminal, both frames, both precisions. Stable flower only. Retain both equally sized negative controls and cluster by family. Report top perturbations. Alias correction via 2 cosine minus two mean similarities to nearest 10 opposite-name vectors of other families. No donor labels, no paired assignment.',
        criteria='Exploratory and selected. Reuse point and interval criteria of P4507 for single U contrasts. For read, apply P4507 identity criteria vs the three equally corrected baselines plus require positive family lower vs unadjusted read. Analyze flower and part difference in both frames. No tuning. CPU 300 s, 16 MiB.',
        controls='Same-frame reference distribution, unseen family excluded for reference vectors and centering. Freeze K=10. Row and column correction cannot affect the paired contrast.')
def stable_tests(q):
    result={};cases=[];i=np.arange(N);g=jt.rowsets(q)
    n=int(g.sum());fam0=fam(q)[g];need(n==21,'subset')
    z=np.load(probe.D/'swap.npz')
    raw=np.load(probe.D/'scores.npz')
    for j,fr in enumerate(FRAMES):
        ids=i[(i//680==j)&(i%8<4)&g[i%680//8]]
        need(len(ids)==4*n,'panel')
        for mode,views in data07(probe.D):
            a=raw[mode][ids,:,:11].argmax(-1)
            for k,label in enumerate(['copy','restore']):
                arm=4+k
                tc=a[:,0]!=a[:,1]
                extra=(~tc)&(a[:,arm]!=a[:,0])
                energy=z[mode][ids,:,0].mean(0)
                norm=[float(np.sqrt(energy[k]/energy[x+k])) for x in [2,4]]
                for key,u in views.items():
                    y=u[ids].astype(float)
                    t=(y[:,1]-y[:,0]).reshape(n,-1)
                    def effect(h):return ((y[:,h+k]-y[:,k])*(1-2*k)).reshape(n,-1)
                    p=effect(4)
                    r=ratio((t*t).sum(1)-((t-p)**2).sum(1),(t*t).sum(1),fam0)
                    eq(score0(t,p),r[0])
                    gain=[ratio(((t-effect(h))**2).sum(1)-((t-p)**2).sum(1),(t*t).sum(1),fam0) for h in [6,8]]
                    name='_'.join([mode,key,fr,label])
                    result[name]=dict(R=r,gain=gain,dose=norm,changes=int(tc.sum()),extra=int(extra.sum()),families=len(set(fam0)),
                        passU=bool(r[0]>.10 and all(x[0]>=.05 and x[1]>0 for x in gain) and all(.95<=x<=1.05 for x in norm)))
                    for p0,row in enumerate(ids):
                        v=y[p0]
                        cases.append(dict(target=name,case=testrows(q)[row]['case_id'],noun=testrows(q)[row]['noun'],
                            total=float(np.linalg.norm(v[1]-v[0])),unit=float(np.linalg.norm(v[arm]-v[k])),extra=bool(extra[p0])))
    return result,cases
def scale(q,C):
    # C is the uncentered Gram on 85 genera x 2 species x 2 registers.
    fams=fam(q).repeat(4);reg=np.arange(340)%2
    out=np.zeros(340);m=np.zeros(340)
    for h in np.unique(fams):
        hold=np.where(fams==h)[0];bg=np.where(fams!=h)[0]
        means=np.stack([C[:,bg[reg[bg]==j]].mean(1) for j in (0,1)],axis=1)
        grand=np.stack([means[bg[reg[bg]==j]].mean(0) for j in (0,1)])
        norm=np.sqrt(np.maximum(np.diag(C)-2*means[np.arange(340),reg]+grand[reg,reg],1.e-12))
        def sim(a,b0):
            x=reg[a];y=reg[b0]
            z=C[a,b0]-means[a,y]-means[b0,x]+grand[x,y]
            return z/(norm[a]*norm[b0])
        m[hold]=sim(hold,hold^1)-sim(hold,hold^3)
        other=sim(hold[:,None],bg[None,:])
        other[reg[hold,None]==reg[None,bg]]=-np.inf
        out[hold]=np.partition(other,-10,axis=1)[:,-10:].mean(1)
    need(np.isfinite(out).all(),'background')
    j=np.arange(340)
    adjusted=m-.5*(out[j^1]-out[j^3])
    eq(m.reshape(85,4).sum(1),adjusted.reshape(85,4).sum(1))
    return m,adjusted
def aliases(q,d,first):
    log=cpu_log(d) if first else lambda *args:None
    data=lines(identity.D);r={};actual={};summary=[]
    for k,K in predict.kernels(q,log):
        if k not in METHODS:continue
        for j,fr in enumerate(FRAMES):
            a=np.where(np.arange(680)%8<4)[0]+j*680;b0=a^4
            flower=K[np.ix_(a,a)]
            delta=flower+K[np.ix_(b0,b0)]-K[np.ix_(a,b0)]-K[np.ix_(b0,a)]
            if k in ('spelling','embedding'):delta=np.zeros_like(flower)
            for label,C in [('flower',flower),('difference',delta)]:
                g=fr+'_'+label;m,c=scale(q,C)
                saved=np.array([v[k] for v in data if v['case'].startswith(g+'_')])
                eq(m,saved)
                for mode,y in [('before',m),('after',c)]:
                    actual.setdefault(g,{}).setdefault(mode,{})[k]=(np.where(abs(y)<=1e-9,0,np.sign(y))*.5+.5).reshape(85,4)
                actual[g].setdefault('margins',{})[k]=c.tolist()
    for g,v in actual.items():
        b0={k:v['after'][k] for k in ['spelling','embedding','E27']}
        for k in METHODS:
            raw=v['before'][k];new=v['after'][k]
            z=identity.summary(q,new,b0,jt.rowsets(q))
            z['gainVsOld']=ratio((new-raw).mean(1),np.ones(85),fam(q))
            z['passed']=bool(z['qualified'] and z['gainVsOld'][1]>0)
            z['margins']=v['margins'][k]
            r.setdefault(g,{})[k]=z
            summary.append(dict(label=g,method=k,strictOld=int((raw.min(1)==1).sum()),strictNew=z['strict'],stable=z['known'],
                gain=z['gainVsOld'][0],low=z['gainVsOld'][1],high=z['gainVsOld'][2],passed=z['passed']))
    return r,summary
@threadpool_limits.wrap(limits=3)
def main():
    arg=argparse.ArgumentParser();arg.add_argument('action',choices=['freeze','run','verify'])
    action=arg.parse_args().action;bind();budget07(TARGET);start=parent.now()
    plan=proposal()
    if action=='freeze':
        TARGET.mkdir(exist_ok=True);b.host.freeze(TARGET/'offline_plan.json',plan)
        print(start,'frozen',digest(plan));return
    need(plan==read(TARGET/'offline_plan.json'),'plan')
    for m in STAGES:check07(m,read(OUT/'audit.json')['stages'][m.ROOT.name]['index'])
    _,q,_,_=protocol(probe)
    d=TARGET/'local';first=action=='run'
    if first:d.mkdir()
    r,cases=stable_tests(q);res,summary=aliases(q,d,first)
    b.host.write(d,dict(stable=r,aliases=res),cases,summary,first=first)
    if first:save(d/'index.json',dict(start=start,end=parent.now(),state='completed',plan=digest(plan),files=src.inventory(d)))
    ix=read(d/'index.json');need(ix['files']==src.inventory(d) and ix['plan']==digest(plan),'manifest')
    print(parent.now(),'verified',len(r),len(summary),file_sha(d/'index.json'))
if __name__=='__main__':main()
