"""Fixed-direction dose curve on real BF16 upstream, native and FP32 terminal dynamics."""
from p4495_base import *
import p4495_stream as trace95,p4495_paths as cl
ROOT=BASE/'dose';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='45970da553891f182650e205d5eb816f815a738c8a0be2ad53c0160d51b6c609'
LEVELS=[.125,.25,.5,1.]
BR=[m*sign for m in LEVELS for sign in (1,-1)]
L=2+len(BR)
ORDER=[cl.BR.index('all' if j==6 else 'step'+str(j)) for j in range(8)]
def prior():cl.prior();checkmod(cl,PAR)
def design():
    return plan95(__file__,'dose','固定同一物名写入方向，分离剂量、正反取差与读出精度',
       '即使用同一种逐词片剂量规则，在 B5–12 一阶预报也只在小范围内可靠，原生读出的小信号还受精度限制。',
       '固定减半中心化 MLP 写入为一档，按同一量乘八分之一、四分之一、二分之一、一逐档正反施加，分别测单向与奇部。',
       'Qwen3-14B old P4489 B5..12 only. Nominal (before head addition) and applied (pinned BF16) V, '
       'native and FP32 terminal B28..39 with identical pins, nominal first-order d from stream. '
       'Endpoint full subtraction: reproduce V and first 15 scores exactly vs P4489 upstream. Require aggregate '
       'realized/requested RMS ratios .95..1.05 each sign and dose for mechanistic comparison. '
       'Primary smaller 1/4 vs full dose: judge earlier tangent improvement in V using R gain>=.2 lower>0, '
       'R>.50 on 1/4, one-sided and odd, single and species-part both frames. Precision effect at '
       '1/4 if tail32 vs native R gain>=.2 lower>0 and R>.50 for species-part on both forms. '
       'Uniform direct linear accumulation and rotated controls R gain>=.05 lower>0. Other doses '
       'descriptive. Report each. Family bootstrap4000 seed4475. 72 MiB CPU 900s. Joint acquisition paths only. Use predeclared dose arms without further forwards. Illustrate green score (centered among ten) on P4494 profile 304/305 common names, flower and fruit, no selection.',
       dict(parent_clamp=PAR,levels=LEVELS,multipliers=BR),['p4495_trace.py','p4495_stream.py','p4495_clamp.py','p4495_paths.py'],False)
def run(q,s):save(D/'source.json',dict(grid=digest(q),parent=PAR))
def data(q):
    doses=np.load(cl.D/'doses.npy').astype(float).sum((0,1))[[1,2,3,4,5,6,0,7]]
    scales=np.sqrt(doses[:,0]/doses[:,1])
    need(np.isfinite(scales).all(),'finite')
    active=bool(np.all((scales>.95)&(scales<1.05)))
    ids=[0,1]+[i+2 for i in ORDER]
    z={k:v[:,ids] for k,v in np.load(cl.D/'precision.npz').items()}
    z['native']=np.load(cl.D/'scores.npy')[:,ids]
    orig=np.load(upstream.D/'scores.npy')
    j=BR.index(1.)
    need(np.array_equal(orig[:,[0,1,upstream.idx('live5')],:15],z['native'][:,[0,1,2+j],:15]),'full dose')
    v=np.concatenate([np.load(cl.D/f'd{l}.npy')[:,ORDER] for l in HEAD],-1)
    old0=np.concatenate([-np.load(upstream.D/f'd{l}.npy')[upstream.idx('live5')-3] for l in HEAD],-1)
    need(np.array_equal(old0,v[:,j]),'V endpoint')
    h=np.concatenate([np.load(cc.D/f'H{l}.npy') for l in HEAD],-1)[:,None]
    result=dict(V=v.astype(float),applied=(route.bf(h+v)-h).astype(float))
    for mode in ['native','score32','tail32']:
        a=ten(center(z[mode]))
        result[mode]=a[:,2:]-a[:,1:2]
    return result,scales.tolist(),active
def effect(x,l,method):
    j=BR.index(l)
    if method=='minus':return x[:,j]
    if method=='plus':return -x[:,j+1]
    return .5*(x[:,j]-x[:,j+1])
@threadpool_limits.wrap(limits=3)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *a:None
    modes,scales,active=data(q)
    p=np.load(trace95.D/'trace.npy').astype(float)
    r=dict(rms=scales,active=active);f=fam(q);rows=crosscheck(q)
    tab=[];out=[]
    example=[1281,1283,1285,1287]
    need([rows[i]['noun'] for i in example]==['seaside amaranth','sandhill amaranth']*2 and q['design']['colors'][4]=='green','example')
    y=np.load(cl.D/'scores.npy');pred0=deriv(p[:,trace95.idx('large5')])
    r['example']={}
    for level in LEVELS:
        u={}
        for name,x in [('prediction',pred0*level)]+[(k,effect(modes[k],level,'minus')) for k in ('native','score32','tail32')]:
            a=x[example,4];u[name]=a.tolist()+[float(a[0]-a[1]-a[2]+a[3])]
        def top(j):return [q['design']['colors'][i] for i in y[example,j,:11].argmax(1)]
        u['before']=top(1);u['after']=top(ORDER[BR.index(level)]+2)
        r['example'][str(level)]=u
    for m,(mode,z) in enumerate(modes.items()):
        rr=r[mode]={}
        vmode=mode in ('V','applied')
        pred,simple,rot=[p[:,trace95.idx(k)] if vmode else deriv(p[:,trace95.idx(k)]) for k in ['large5','direct5','spin']]
        for method in ['minus','plus','odd']:
            g=rr[method]={}
            for level in LEVELS:
                h0=g[str(level)]={}
                y0=effect(z,level,method);observed=effect(modes['applied'],level,method)
                oracle=observed if vmode else deriv(observed)
                for i,fr in enumerate(FRAMES):
                    sl=rowslice(i);a=h0[fr]={}
                    for name,fn in [('single',lambda v:v),('interaction',cross)]:
                        def take(v):return fn(v[sl])
                        w=take(pred)*level;y=take(y0)
                        v=a[name]=armscore(y,w,take(simple)*level,take(rot)*level,f)
                        v['given']=fitstat(y,take(oracle),w,f) if not vmode else None
                        if level==.25:
                            high=take(effect(z,1.,method))
                            gain=upstream.improvement((high,take(pred)),(y,w),f)
                            v['dose_gain']=gain
                            v['dose_pass']=bool(active and gain[0]>=.20 and gain[1]>0 and v['R'][0]>.5 and v['joint'])
                            if mode=='tail32':
                                low=take(effect(modes['native'],level,method))
                                coef=upstream.improvement((low,w),(y,w),f)
                                v['precision_gain']=coef
                                v['precision_pass']=bool(active and coef[0]>=.2 and coef[1]>0 and v['R'][0]>.5 and v['joint'])
                        out.append(dict(mode=mode,method=method,level=level,frame=fr,metric=name,
                           R=v['R'][0],lower=v['R'][1],upper=v['R'][2],direct=v['simple'][0],spin=v['roll']['simple'][0],
                           given=v['given']['R'][0] if v['given'] else '',joint=v['joint'],dose=v.get('dose_pass',''),
                           precision=v.get('precision_pass','')))
                if method=='minus' and mode=='native':
                    for t0,row in enumerate(rows):
                        tab.append(dict(case=row['case_id'],multiplier=level,
                           norm=float(np.linalg.norm(y0[t0])),error=float(np.linalg.norm(y0[t0]-level*pred[t0]))))
        log('curve',m+1,len(modes))
    return r,tab,out
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
