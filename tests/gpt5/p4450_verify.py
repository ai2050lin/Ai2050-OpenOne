"""Read-only arithmetic audit of the 960 existing P4450 certificates.
Never invokes an optimizer. Verifies the saved dyadic coefficients, baseline
inequalities and the special triad interval using Python integers.
"""
from fractions import Fraction as F
from time import monotonic
import numpy as np
import p4450_guard_local as job
from p4450_guard_local import core, read, file_sha, check_write, need, BASE, DEST, PARENT, PLAN


def integers(x):
    pairs=[float(y).as_integer_ratio() for y in x.flat]
    d=max(b for a,b in pairs)
    return np.array([a*(d//b) for a,b in pairs],dtype=object).reshape(x.shape),d


def verify_case(c, raw, t, tmin, tmax, p, dx):
    # Work with integers scaled by a single power of two within each set of variables.
    v,dv=integers(raw['v'])
    both,dd=integers(np.concatenate([raw['alpha'],raw['beta']]))
    a,b=both[:len(t)],both[len(t):]
    need(v.shape==(t.shape[1],) and raw['alpha'].shape==(len(t),) and raw['beta'].shape==(len(p),)
         and min(a)>=0 and sum(a)>0,'proof shape or dual sign')
    norm=F(sum(abs(i) for i in v),dv)
    protection=F(max(map(abs,p@v)),dx*dv)
    weakest=F(min(t@v),dx*dv)
    factor=F(0) if weakest<=0 else 1/max(F(1),norm/16,10*protection)
    # Alpha and beta have identical dyadic scaling, which cancels.
    residual=max(map(abs,a@t-b@p))
    upper=F(160*residual+dx*sum(map(abs,b)),10*dx*sum(a))
    lower=weakest*factor
    g=c['joint']
    need((lower,upper,factor,protection*factor,norm*factor)==tuple(
         F(g[k]) for k in ('lower','upper','scale','guarded','norm')),'exact certificate mismatch')
    need(lower<=upper and protection*factor<=F(1,10) and norm*factor<=16,'not feasible')
    # The maximum at each column is reached at an endpoint or at zero.
    limits=np.maximum(p.max(axis=0),-p.min(axis=0))
    one=c['single']
    gain,weight,j=F(one['gain']),F(one['weight']),one['index']
    need(0<=j<len(v) and abs(weight)<=16 and abs(weight)*limits[j]*10<=dx
         and min(weight*tmin[j],weight*tmax[j])==gain*dx,'single witness')
    for i,(u,vv,q) in enumerate(zip(tmin,tmax,limits,strict=True)):
        # max gain = max(0,u,-vv) * 16 / max(dx,160*q)
        left=16*max(0,u,-vv)*gain.denominator
        right=gain.numerator*max(dx,160*q)
        need(left<=right and not(i<j and left==right),'single upper or tie')


def triad(x,d,rec):
    t,p,w=x[rec['indices']]
    z=rec['result']
    if z is not None:
        lam=F(z['mixing'])
        i,j=lam.numerator,lam.denominator
        errs=abs((w-p)*j-(t-p)*i)
        err=F(max(errs),d*j)
        need(0<lam<=1 and err==F(z['residual']) and errs.argmax()==z['index']
             and ((2-lam)/10+16*err)/lam==F(z['upper'])<1,'triad proof')
        return 1
    # Test strict interval emptiness rather than treating a missing proof as feasible.
    lo,hi=F(2,11),F(1)
    for dt,dw in zip(t-p,w-p,strict=True):
        for sign in (160,-160):
            left=11*d+sign*dt
            right=2*d+sign*dw
            if left==0 and right>=0:return 0
            if left>0:lo=max(lo,F(right,left))
            if left<0:hi=min(hi,F(right,left))
            if hi<=lo:return 0
    raise ValueError('missed triad proof')


def verify():
    check_write(BASE,64*2**20)
    start=monotonic()
    meta=read(DEST/'local-index.json')
    need(meta['state']=='completed' and job.inventory(DEST)==meta['files'],'changed directory')
    need(job.plan()==read(PLAN) and job.verify_inputs(read(PLAN))==read(DEST/'reproducibility.json')['source'],
         'parent or protocol mismatch')
    result=read(BASE/'summary.json')
    need(file_sha(DEST/'local-index.json')==result['index_sha256'],'summary source')
    rows=read(DEST/'questions.json')['cases']
    prior={r['case_id']:r for r in job.review.read_gzip(DEST/'case_results.jsonl.gz')}
    triads=list(job.review.read_gzip(DEST/'triads.jsonl.gz'))
    n=count=hit=reused=0
    log=BASE/'verification.log'
    with log.open('w',encoding='utf8') as out:
        def tick():
            sec=monotonic()-start
            msg=f'{job.now()} certificates {n}/960, triads {count}/800 elapsed={sec:.1f}s ETA={sec*(960-n)/max(n,1):.1f}s'
            print(msg,file=out,flush=True)
            print(msg,flush=True)
            check_write(BASE,8*2**20)
        tick()
        with np.load(PARENT/'witnesses.npz',allow_pickle=False) as old:
            for site,mat in core.parent.native(core.SOURCE,read(PARENT/'analysis.plan.json')):
                z,scale=core.core.normalize(mat)
                X,dx=integers(z)
                for q in triads:
                    if q['site']==site:
                        need(q['denominator']==scale,'wrong triad scale')
                        hit+=triad(X,dx,q)
                        count+=1
                for tag,r in prior.items():
                    if r['site']!=site:continue
                    code=np.array(r['code'])
                    need(r['denominator']==scale and file_sha(DEST/r['proof_file'])==r['sha256'],'solution identity')
                    t=X[code==0]
                    small,large=t.min(0),t.max(0)
                    with np.load(DEST/r['proof_file'],allow_pickle=False) as proofs:
                        need(len(proofs.files)==48,'incomplete proof array')
                        for c in r['cases']:
                            m=c['mask']
                            p=X[(code&m)!=0] if m else np.zeros((1,X.shape[1]),dtype=object)
                            raw={k:proofs[f'm{m}_{k}'] for k in ('alpha','beta','v')}
                            if m==15:
                                need(all(np.array_equal(v,old[tag+'_'+k]) for k,v in raw.items()),'parent coefficients')
                                reused+=1
                            verify_case(c,raw,t,small,large,p,dx)
                            n+=1
                tick()
    need((n,count,reused)==(960,800,60) and hit==sum(result['triad_exclusions_by_site'].values()),'coverage')
    doc=dict(scope='Same-machine exact arithmetic audit of existing results. Unregistered and pending review.',
        index_sha256=result['index_sha256'],summary_sha256=file_sha(BASE/'summary.json'),code_sha256=file_sha(job.Path(__file__)),
        verified_joint=n,verified_single=n,p4441_identical=reused,triad_positive=hit,triad_inconclusive=count-hit,
        log_sha256=file_sha(log),verified=job.now())
    job.save(BASE/'verification.json',doc)
    print(doc)

if __name__=='__main__':
    verify()
