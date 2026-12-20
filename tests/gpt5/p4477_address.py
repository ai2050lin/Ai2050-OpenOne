"""B34 input geometry at fixed state. This is not a model edit or an output guarantee."""
import p4477_predict as p
from p4477_predict import (n,r,BASE,need,read,save,check_write,file_sha,HUES,src,execute,logger,
    parent,HERE,lines,b,np,threadpool_limits,floats,Counter,make,ci,f64)
ROOT=BASE/'address';D=ROOT/'local';PF=ROOT/'preflight.json'
RULE=('Development diagnostic only. Fresh B34 normalized input X taken before gate/up. On each of four separate '
 'source views (Latin/common by NP/PN), no label or other view used to form keys. Solve minimum-norm dual '
 'dictionary for 340 natural vectors, exact self and zero others only IN the given view; no actual weight '
 'changes. Up-row sensitivity on new x is linear response times SiLU(g_new)/SiLU(g_anchor). FP64 continuous '
 'ignores parameter rounding, other positions, downstream and global effects. Compare raw inner product, dual '
 'without gates and fixed hs32 proxy. Require Gram solve error <=1e-6, nonzero activations and recover gate/up '
 'to relative RMS <.01. Evaluate same-name swapped order, other-name same order or both. Desired sensitivity '
 '>=.50 at own, max absolute other <=.10 on source scale, additionally report max same-reference neighbors, '
 'sibling, first by abs with positive sign, median and joint dyads in same-flower group (>=.25 all eight on '
 'both changed for local-only sufficiency). Is hs32WD nearest wrong (oracle excludes true item only in error '
 'audit) a predictor for peak absolute spillover on wrong names vs raw cosine? No address claim; CPU 1GiB 900s.')
def design():
    return make(__file__,'address','P4477 单问内可精确区分的 9998 上投影方向换名称后还能否分离',
      '一个名称和顺序内能分离全部 340 个输入的对偶方向，可以在未用于计算的另一名称上保留选择性。',
      '只用同视图求最小范数对偶，比较原始内积、去门控及第 32 层。评估其他视图的局部串扰。',RULE,p.data(),
      dict(source=file_sha(n.D/'index.json'),seed=4475),['p4477_natural.py','p4477_predict.py'],False,
      [32,34],'Saved actual terminal B34 gate and normalized x. FP64 local linear sensitivities, never an edit.')
def prior():
    b.prior(n);need(read(n.D/'main_gate.json')['passed'],'main')
def raw():
    d=np.load(n.D/'main_address.npz')
    x=f64(d['x']);g=f64(d['gate']);u=f64(d['up'])
    z=f64(np.load(n.D/'main_B34.npz')['product'][:,9998])
    a=g/(1+np.exp(-g))
    def rel(m,y):return float(np.linalg.norm(m-y)/np.linalg.norm(y))
    errors=[rel(x@f64(d['gate_row']),g),rel(x@f64(d['up_row']),u),rel(a*u,z)]
    need(max(errors)<.01 and np.min(abs(a))>1e-10,'native')
    return p.pool(x),p.pool(a[:,None])[:,:,0],p.pool(f64(np.load(n.D/'main_hs32.npy',mmap_mode='r')[:,3])),errors
@threadpool_limits.wrap(limits=3)
def run(q,s):
    log=logger(D,900);log('start',0,4)
    X,G,Y,err=raw();metrics=[];stored={}
    def dual(x):
        gram=x@x.T
        k=np.linalg.solve(gram,x)
        residual=float(np.max(abs(k@x.T-np.eye(len(x)))))
        need(residual<1.e-6,'dual')
        return k,residual,float(np.linalg.cond(gram))
    for i in range(4):
        x=X[i];y=Y[i];a=G[i];k,e,c=dual(x);j,f,h=dual(y)
        full=k@x.T*a[None,:]/a[:,None]
        need(np.max(abs(full-np.eye(len(x))))<1.e-6,'exact')
        metrics.append(dict(view=i,rel=err,abs_error=e,condition=c,proxy_error=f,proxy_condition=h,
            gated_error=float(abs(full-np.eye(len(x))).max()),min_gate=float(abs(a).min())))
        for shift,label in [(1,'order'),(2,'name'),(3,'both')]:
            to=i^shift;ratio=G[to][None,:]/a[:,None]
            ungated=k@X[to].T
            for key,mat in [('dual',ungated*ratio),('raw',x@X[to].T/(x*x).sum(1)[:,None]*ratio),
                             ('plain',ungated),('hs32',j@Y[to].T)]:
                stored.setdefault(key+'_'+label,[]).append(mat)
        log('basis',i+1,4)
    np.savez(D/'transfer.npz',**stored)
    save(D/'audit.json',metrics)
def score(q,s,first):
    rows=q['cases'];t=np.load(D/'transfer.npz')
    same=np.array([v['panel']=='same' for v in rows[::8]])
    corr=np.array([v['gold'] for v in rows]).reshape(-1,4,2)[:,0].reshape(-1)
    count=len(corr);ii=np.arange(count)
    labels=np.array([v['noun'] for v in rows]).reshape(-1,4,2).transpose(1,0,2).reshape(4,count)
    colors=corr[:,None]==corr[None,:];colors[ii,ii]=False
    need(colors.any(1).all(),'neighbors')
    table=[];stats=[];rep={}
    def near(key):
        m=r.runs(np.load(n.D/'retrieval.npz')[key])[[0,1,3,2]]
        m[:,ii,ii]=-np.inf;return m.argmax(2)
    WD=near('hs32WD');base=near('hs32')
    for key in t.files:
        data=t[key];diag=data[:,ii,ii];v=np.abs(data);v[:,ii,ii]=0
        furthest=v.argmax(2);peak=v.max(2);sib=v[:,ii,ii^1]
        local=(v*colors[None]).max(2)
        ok=(diag>=.50)&(peak<=.10)
        for label,j in [('all',np.ones_like(same)),('same',same),('diff',~same)]:
            m=np.repeat(j,2)
            def span(x):return x[:,m]
            def num(x):return int(span(x).sum())
            report=dict(method=key,group=label,n=4*int(m.sum()),med=float(np.median(span(diag))),
                peak=float(np.median(span(peak))),same_peak=float(np.median(span(local))),sib=float(np.median(span(sib))),
                own=num(diag>=.5),protected=num(peak<=.1),first=num(diag>peak),joint=num(ok),
                joint_same=num((diag>=.5)&(local<=.1)),all8=int(span(ok).reshape(4,-1,2).all((0,2)).sum()),
                same_worst=num(np.broadcast_to(colors[ii[None,:],furthest],peak.shape)),
                wd=num(WD==furthest) if key.endswith('_both') else None,cos=num(base==furthest) if key.endswith('_both') else None)
            stats.append(report);rep[label+'_'+key]=report
        if key.startswith('dual_'):
            shift={'dual_order':1,'dual_name':2,'dual_both':3}[key]
            for k in range(4):
                for h in range(count):
                    row=rows[8*(h//2)+k*2+h%2]
                    table.append(dict(case=row['case_id'],panel=row['panel'],method=key,source=row['noun'],
                        expected=labels[k^shift,h],worst=labels[k^shift,furthest[k,h]],own=float(diag[k,h]),
                        peak=float(peak[k,h]),peak_same=float(local[k,h]),sibling=float(sib[k,h]),joint=bool(ok[k,h])))
    rep['pass']=bool(rep['same_dual_both']['all8']>=.25*same.sum())
    return rep,table,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,1)
