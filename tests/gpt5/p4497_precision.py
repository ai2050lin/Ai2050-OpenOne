"""Do not confuse terminal rounding with upstream errors in the four-cell differences."""
from p4497_base import *
ROOT=BASE/'precision';D=ROOT/'local';PF=ROOT/'preflight.json'
FIELDS=['quadratic','nominal','pinned','tail32','score32','native']
def prior():prior97()
def design():
    return plan97(__file__,'precision','注意力权重与内容的四格交互失准在哪一段',
       '固定同一上游干预与四格，末段精度比二阶截断更能解释注意力权重与内容交互的颜色预报失败。',
       '复用 P4495 双头及三口径读出，连同 P4496 二阶预报依次作差并沿总残差投影。实际传入只作诊断。',
       'Primary QK x V, secondary gate x up. Use two known forms, 4000 family draws seed4475. '
       'I=both-first-second+neither. Six endpoints for ten centered scores from J times predicted '
       'nominal, real nominal, real rounded, observed tail32, score32, native. Decompose native minus '
       'forecast exactly, signed projections along total error (sum=1). Dominant tail precision '
       'if lower>.50 on tail32->native share and >.10 lower>0 R gain for same forecast on tail32 '
       'vs native for crossed contrasts on both forms. Track individual stages, singles and V. '
       'Tail32 changes arithmetic and precision only after pinned heads at B28/30, not the whole model. '
       'CPU 900s 72MiB. Exposed only, no edits.',
       dict(fields=FIELDS,factors=['weight_value','gate_up']))
def run(q,s):save(D/'source.json',dict(grid=digest(q),parent=REF97))
def source():
    _,v,col=pp.observations()
    pred=np.load(pr.D/'estimate.npy').astype(float)
    u=pred[:,[pr.idx('quadratic' if k=='all' else k) for k in pp.BR[:7]]]
    h=np.concatenate([np.load(cc.D/f'H{l}.npy') for l in HEAD],-1)[:,None]
    applied=route.bf(h+v[:,:7].astype('f'))-h
    t=dict(native=col)
    with np.load(pp.D/'precision.npz') as z:
        for key in ['score32','tail32']:
            a=ten(center(z[key]))
            t[key]=a[:,2:]-a[:,1:2]
    return u,v[:,:7],applied.astype(float),t
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    a,bv,c,t=source();f=fam(q);J=ft.fixedJ()
    out={};tab=[];summary=[]
    for j,k in enumerate(['weight_value','gate_up']):
        def ix(a):return fc.interact(a,k)[1]
        vals=[J(ix(x)) for x in (a,bv,c)]+[ix(t[key]) for key in FIELDS[3:]]
        step=np.diff(np.stack(vals),axis=0)
        need(np.max(abs(step.sum(0)-(vals[-1]-vals[0])))<1e-9,'additivity')
        z=out[k]={}
        for i,fr in enumerate(FRAMES):
            z[fr]={}
            for metric,fn in [('single',lambda x:x),('interaction',cross)]:
                def take(x):return fn(x[rowslice(i)])
                def stat(y,p):return fitstat(y,p,0*p,f)['R']
                p,m,h,r,g,y=map(take,vals)
                e=flat(y-p)
                def share(x):return ratio((flat(x)*e).sum(1),(e*e).sum(1),f)
                pieces={name:share(take(d)) for name,d in zip(FIELDS[1:],step)}
                need(abs(sum(z0[0] for z0 in pieces.values())-1)<1e-6,'projection')
                gain=upstream.improvement((y,p),(r,p),f)
                sh=share(y-r)
                rr=z[fr][metric]=dict(stages=pieces,precision=sh,gain=gain,
                   dominates=bool(sh[1]>.50 and gain[0]>.10 and gain[1]>0),
                   V=stat(take(ix(bv)),take(ix(a))),native=stat(y,p),score32=stat(g,p),tail32=stat(r,p),
                   oracleNative=stat(y,h),oracleTail=stat(r,h))
                summary.append(dict(factor=k,frame=fr,metric=metric,dominates=rr['dominates'],
                    **{key:val[0] for key,val in rr.items() if isinstance(val,(list,tuple))},
                    **{'part_'+key:v[0] for key,v in pieces.items()}))
        for i,row in enumerate(crosscheck(q)):
            tab.append(dict(case=row['case_id'],factor=k,**{n:float(v[i,4]) for n,v in zip(FIELDS,vals)},
                **{'norm_'+n:float(np.linalg.norm(v[i])) for n,v in zip(FIELDS,vals)}))
        log('parts',j+1,2)
    return out,tab,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
