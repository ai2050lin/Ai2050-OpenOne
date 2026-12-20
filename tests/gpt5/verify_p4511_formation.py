"""Separate follow-up to P4511. Observe how the hs27 displacement arises, without another forward."""
from p4511_transfer import *
from p4511_effects import norm
FF=BASE11/'formation';FD=FF/'local'
HASH='3e56ec81af99a4de651f222197d3789a0904d15a8ceb1f5e7fead5531cf70154'
def plan():
    return dict(phase=4511,scope=SCOPE11,receipt=None,script=file_sha(Path(__file__)),audit=HASH,
      hypothesis='Post hoc. The actual switched part direction at hs27 may differ between card and profile. Track its signed projection backward and compare frame-general vs specific components without retesting on GPU.',
      rule='Contrast fruit vs flower at natural final token before each block 0..27, fixed four recipient names per genus. v=unit mean card difference at hs27 trained on other families as in terminal. Also w fitted on profile of other families, diagnostic only. Signed projection share relative to observed scalar at hs27, increments telescope. No de novo layer selection. Require B23-26 share lower>.5 in both frames before calling that band a major source. Individual peaks descriptive. Fraction squared energy captured by projection onto v, w, span(v,w), random orthogonal extension and sparse 16/128 by v magnitude. Decompose errors attributed to the profile template only operationally. n=4000 family resamples. No causal or durability claim.')
def basis(q):
    f=fam(q);v=np.load(T11/'direction.npy')[0:680:8].astype(float)
    v/=np.linalg.norm(v,axis=1,keepdims=True)
    x=change(27)
    w=np.empty_like(v)
    for h in set(f):
        mu=x[:,f!=h].mean((1,2))
        mu/=np.linalg.norm(mu,axis=1,keepdims=True)
        eq(v[f==h],mu[0]);w[f==h]=mu[1]
    def unit(x):return x/np.linalg.norm(x,axis=1,keepdims=True)
    def orth(x):return unit(x-(x*v).sum(1,keepdims=True)*v)
    ext=orth(w)
    rnd=orth(np.random.default_rng(4511).normal(size=v.shape))
    B={'original':v,'rewrite':w,'extra':ext,'random':rnd}
    for k in [16,128]:
        ids=np.argsort(-abs(v),axis=1,kind='stable')[:,:k]
        s=np.zeros_like(v)
        np.put_along_axis(s,ids,np.take_along_axis(v,ids,1),axis=1)
        B['k'+str(k)]=unit(s)
    return B
def change(l):
    a=f64(load_trace(l)['end']).astype(float).reshape(2,85,2,4,-1)
    return a[:,:,1]-a[:,:,0]
def observe(q,log):
    f=fam(q);B=basis(q)
    dot=lambda x,v:np.einsum('jgnd,gd->jgn',x,v)
    raw=[];report={};rows=[];cases=[]
    for l in range(28):
        x=change(l)
        raw.append(dot(x,B['original']))
        if l%4==0 or l==27:log('hs'+str(l),l+1,28)
    raw=np.asarray(raw)
    for j,label in enumerate(FRAMES):
        y=x[j];den=norm(y)
        total=raw[-1,j];m=norm(total)
        fit={};vals={}
        for name,v in B.items():
            vals[name]=norm(dot(x,v)[j])
            fit[name]=ratio(vals[name],den,f)
        for k,l in [('two','extra'),('placebo','random')]:
            fit[k]=ratio(vals['original']+vals[l],den,f)
        fit['twoOverRandom']=ratio(vals['extra']-vals['random'],den,f)
        fit['rewriteOverOriginal']=ratio(vals['rewrite']-vals['original'],den,f)
        steps={}
        for l in range(28):
            proj=raw[l,j]
            p=(proj*total).sum(1)
            increment=p if l==0 else p-last
            last=p
            a=ratio(p,m,f);b0=ratio(increment,m,f)
            steps[str(l)]=dict(level=a,step=b0)
            rows.append(dict(frame=label,state=l,projection=a[0],lower=a[1],upper=a[2],increment=b0[0],stepLow=b0[1],stepHigh=b0[2]))
            for idx in range(85):
                cases.append(dict(case=label+'_'+str(l)+'_'+str(idx),family=f[idx],total=m[idx],value=p[idx],delta=increment[idx]))
        band=ratio(((total-raw[23,j])*total).sum(1),m,f)
        eq(sum(s['step'][0] for s in steps.values()),1.0)
        eq(1-steps['23']['level'][0],band[0])
        report[label]=dict(capture=fit,steps=steps,band=band,major=bool(band[1]>.5))
    cosines=(B['original']*B['rewrite']).sum(1)
    report['directions']=[float(np.min(cosines)),float(np.mean(cosines)),float(np.max(cosines))]
    return report,cases,rows
def main():
    arg=argparse.ArgumentParser();arg.add_argument('action',choices=['local','verify']);a=arg.parse_args().action
    q=check11();check_t();need(file_sha(BASE11/'audit.json')==HASH,'prior')
    spec=plan();first=a=='local'
    if first:
        FF.mkdir(exist_ok=True);b.host.freeze(FF/'offline_plan.json',spec);FD.mkdir()
    need(read(FF/'offline_plan.json')==spec,'plan')
    start=parent.now();log=cpu_log(FD) if first else lambda *args:None
    with threadpool_limits(limits=3):
        result=observe(q,log)
        b.host.write(FD,*result,first=first)
    if first:save(FD/'index.json',dict(start=start,end=parent.now(),plan=digest(spec),state='completed',files=src.inventory(FD)))
    need(read(FD/'index.json')['files']==src.inventory(FD) and read(FD/'index.json')['plan']==digest(spec),'index')
    receipt=dict(phase=4511,scope=SCOPE11,receipt=None,prior=HASH,formation=file_sha(FD/'index.json'),plan=file_sha(FF/'offline_plan.json'),script=spec['script'])
    output=BASE11/'complete.json'
    if first:save(output,receipt)
    need(read(output)==receipt,'receipt')
    print(parent.now(),file_sha(output))
if __name__=='__main__':main()
