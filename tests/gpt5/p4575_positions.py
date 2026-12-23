"""Open-loop token recurrence, trained on old names only. No fitted data from P4572."""
from p4575_gpu import *
import scipy.linalg as la
from threadpoolctl import threadpool_limits
NATIVE=ROOT75/'native1/local'
AN=ROOT75/'analysis'
sub,rows,cases,donors,matched=material()
spans=[r['ids'][r['pos'][4]:r['pos'][6]]for r in rows]
lens=np.array(list(map(len,spans)))
start=np.r_[0,lens.cumsum()[:-1]]
owner=np.repeat(np.arange(len(rows)),lens)
loc=np.arange(len(owner))-start[owner]
old=np.arange(1336);test=np.arange(1336,1620)
gen=np.array([v['genus']for v in cases[::2]])
family=np.array([v['family']for v in cases[::2]])
valid=b.kernel()['fold']>=3
def field(label,l,j):
    v=np.load(NATIVE/(label+str(l)+'.npy'),mmap_mode='r')[:,j]
    return (v.astype('u4')<<16).view('f4')
def pool(v):return np.add.reduceat(v,start,axis=0)
def boot75(x,group):
    v=x.reshape(len(group),-1)
    gs=np.unique(group)
    draw=np.random.default_rng(4575).multinomial(len(gs),np.full(len(gs),1/len(gs)),4000)
    y=(draw@np.stack([v[group==g].sum(0)for g in gs]))/(draw@np.array([sum(group==g)for g in gs]))[:,None]
    return np.column_stack([v.mean(0),*np.quantile(y,[.025,.975],axis=0)]).tolist()
def regress(K,c):
    return la.solve(K+np.eye(len(K),dtype=K.dtype),c.T,assume_a='pos',check_finite=False).T
def norm(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-9)
def predictor():
    check_write(ROOT75,512*2**20)
    AN.mkdir(exist_ok=True)
    protocol=dict(script=sha(Path(__file__)),time=clock(),label='Post P4574 exploratory. Average old 2 focus targets by exact piece. Train 668, test 284 new names. Suffix never used. h0 raw, no teacher on test except oracle. Isolated base predicted from own normalized embedding and ordinal, no earlier name edge. Train joint increment relative to isolation, zero when no incoming edges. Same fixed 384 inputs per channel sampled from 5120. Normalized local, previous and interaction features with prefix decay .65, uniform, fixed embedding and local-only controls. Unit ridge, no hyperparameter search. Predict masked effects without partial-cut fitting. Whole-family bootstrap. Partial predictions use same fitted map with corresponding edges removed.')
    save(AN/'position_plan.json',protocol)
    tm=time.monotonic()
    def log(i):
        sec=time.monotonic()-tm
        with (AN/'progress.log').open('a',encoding='utf8')as f:
            line=f'{clock()} position {i}/10 elapsed={sec:.1f}s ETA={sec*(10-i)/max(i,1):.1f}s'
            print(line,file=f,flush=True);print(line,flush=True)
    log(0)
    n=start[1336];ix=np.flatnonzero((owner<1336)&(owner%2==0));jx=ix+lens[owner[ix]]
    need(np.array_equal(loc[ix],loc[jx]),'pairing')
    def train(v):return .5*(v[ix]+v[jx])
    x=field('state',0,0)
    need(np.array_equal(x[ix],x[jx]),'embedding')
    pos=loc[ix];tpos=loc[n:]
    def prefix(p,decay,cut):
        index=np.arange(len(p))[:,None]-np.arange(1,11)
        active=index>=np.arange(len(p))[:,None]-p[:,None]
        if cut==0:active[:,0]=False
        if cut==1:active&=index!=np.arange(len(p))[:,None]-p[:,None]
        v=active*decay**np.arange(10)
        return index,v.astype('f4'),active.any(1)[:,None]
    def features(h,pre,p,local=False):
        ids,w,ok=pre;own=norm(h)
        hist=norm(sum(w[:,i,None]*own[ids[:,i]]for i in range(10)))
        if local:hist=own
        vals=np.column_stack([own,hist,norm(own*hist),.5*np.eye(11,dtype='f4')[p]])
        return vals*ok
    E=x[ix];Q=x[n:]
    def base(v,p):
        return np.column_stack([norm(v),.25*np.eye(11,dtype='f4')[p],np.ones(len(p),dtype='f4')])
    bt=base(E,pos);bq=base(Q,tpos)
    gram=bt@bt.T
    w=regress(gram,bq@bt.T)
    # Direct per-piece predictor and isolated trajectories share the same kernel.
    H=field('state',7,-1)
    Htest=H[n:]
    B=field('cut',7,2)
    y=Htest-Q
    direct=w@(train(H)-E)
    bp=w@(train(B)-E)
    truth=Htest-B[n:]
    need(np.array_equal(H[loc==0],B[loc==0]),'first unaffected')
    need(np.allclose(pool(H)[:1336],np.load(U/'clock2/local/steps7.npy',mmap_mode='r')[:,1,0],atol=1e-5),'name alignment')
    log(1)
    sel=np.random.default_rng(4575).permutation(5120)[:384]
    aliases=['local','fixed','uniform','ordered','teacher']
    state={key:Q[:,sel] for key in aliases+['prev','first']}
    diff={key:np.zeros_like(Q[:,sel])for key in state}
    diagnostics=[]
    current=x;iso=x
    for l in range(8):
        h=field('state',l,-1);cut=field('cut',l,2)
        tgt=train(h)-train(cut)
        if l<7:tgt=(tgt-train(current)+train(iso))[:,sel]
        next_base=Q[:,sel]+(bp[:,sel] if l==7 else w@(train(cut[:,sel])-E[:,sel]))
        response={}
        for key in aliases:
            decay=1. if key=='uniform' else .65
            local=key=='local'
            a=E[:,sel] if key=='fixed' else train(current[:,sel])
            q=Q[:,sel] if key=='fixed' else current[n:,sel] if key=='teacher' else state[key]
            phi=features(a,prefix(pos,decay,-1),pos,local)
            R=la.solve(phi.T@phi+np.eye(phi.shape[1],dtype='f4'),phi.T@tgt,assume_a='pos',check_finite=False)
            for nm,mask in ([(key,-1),('prev',0),('first',1)] if key=='ordered'else [(key,-1)]):
                f=features(q if mask<0 else state[nm],prefix(tpos,decay,mask),tpos,local)
                if l==7:
                    # Full-vector cumulative readout at final layer. Earlier states track 384 coordinates.
                    response[nm]=f@R
                else:
                    diff[nm]+=f@R
                    state[nm]=next_base+diff[nm]
        if l<7:response=diff
        actual=h[n:]-cut[n:]
        actual=actual if l==7 else actual[:,sel]
        diagnostics.append({k:float(1-((v-actual)**2).sum()/(actual**2).sum()) for k,v in response.items()if k in aliases})
        current=h;iso=cut
        log(l+2)
    tr=start[test]-n
    zero=np.zeros_like(truth)
    def sums(v):return np.add.reduceat(v,tr,axis=0)
    def score(x):return float(np.square(x).mean())
    pred={k:sums(bp+response[k])for k in aliases}
    pred.update(piece=sums(direct),isolated=sums(bp))
    a=pool(x)[:1336:2].astype(float);t=pool(x)[1336:].astype(float)
    K,c=kernel(a,t)
    T=pool(H-x)[:1336].reshape(668,2,-1).mean(1)
    pred['pooled']=la.solve(K+5120*np.eye(len(K)),c.T,assume_a='pos').T@(T-T.mean(0))+T.mean(0)
    pred['spelling']=np.load(D74/'predictions.npz')['increment_spelling']
    yp=sums(y)
    def demean(a):
        a=a.reshape(142,2,-1).copy()
        for g in np.unique(gen):
            m=gen==g;a[m]-=a[m].mean(0)
        return a.reshape(284,-1)
    def table(err):
        return dict(mse={k:float(v.mean()) for k,v in err.items()},
                    versus={k:boot75((v-err['ordered']).reshape(142,2),family)for k,v in err.items()})
    report=dict(layer=diagnostics,rows=len(x),testPieces=len(Q),
        summed=table({k:((v-yp)**2).mean(1)for k,v in pred.items()}),
        within=table({k:((demean(v)-demean(yp))**2).mean(1)for k,v in pred.items()}),
        pieces=dict(piece=score(direct-y),isolated=score(bp-y),**{k:score(bp+response[k]-y)for k in aliases}),
        jointShare=float(score(truth)/score(y)),cuts={},relativeDrift=float(np.linalg.norm(pool(H)[test]-np.load(GL/'p4572/main/field.npz')['name_hs8'].reshape(284,-1))/np.linalg.norm(pool(H)[test])))
    for i,k in enumerate(['prev','first','all']):
        actual=Htest-field('cut',7,i)[n:]
        predicted=response['ordered']-(response[k] if i<2 else zero)
        report['cuts'][k]=dict(energy=score(actual),error=score(actual-predicted),gain=1-score(actual-predicted)/score(actual),
            dot=float((predicted*actual).sum()/np.linalg.norm(predicted)/np.linalg.norm(actual)))
    need(np.isfinite(pred['ordered']).all(),'finite')
    np.savez(AN/'forecast.npz',truth=yp,**pred)
    save(AN/'position.json',report);log(10)
    print(report['summed']['mse'],report['cuts'])
if __name__=='__main__':
    with threadpool_limits(limits=4):predictor()
