"""Low-rank updates in full hidden coordinates. All regressions fit on the old panel only."""
from p4582_dev import *
import scipy.linalg as la
from threadpoolctl import threadpool_limits
FIT=R82/'fit'
M=['current','add','self','conditional']
def un(x):return (x.astype('u4')<<16).view('f4')
def safe(x):return np.maximum(x,1e-7)
def center(x):return x-x.mean(-1,keepdims=True)
def unit(x):return x/safe(np.linalg.norm(x,axis=1,keepdims=True))
def norm2(x):return np.einsum('ij,ij->i',x,x,dtype='f8')
def rows82(rows):
    owner,j=np.nonzero(valid(rows))
    tokens=np.concatenate([r['ids'][r['pos'][4]:r['pos'][6]]for r in rows])
    return owner,j,tokens
def previous(x,j):
    c=np.zeros_like(x)
    for i in range(1,11):
        ix=np.where(j==i)[0];c[ix]=x[ix-1]+.65*c[ix-1]
    return c
def model_features(h,j,mu,P,mode):
    # Current, causal exponentially weighted past and the first name piece as a contextual cue.
    x=unit((h-mu)@P)
    if mode==0:return x
    c=unit(previous(x,j))
    q=x[np.arange(len(j))-j]
    a=x[:,::-1]
    b0=np.roll(c+.5*q,17,axis=1)
    extra=q if mode==1 else unit(a*(np.roll(x,17,axis=1) if mode==2 else b0))
    return np.concatenate([x,c,extra],1)
def solve(x,y):
    k=x.T@x
    # Ridge scaled to feature energy. Same trace per variable across ranks.
    k.flat[::len(k)+1]+=.1*np.trace(k)/len(k)
    return la.solve(k,x.T@y,assume_a='pos')
def project(h,seed):
    # A different rank-128 subspace per substep, training data only.
    r=np.random.default_rng(seed)
    sampled=h[r.choice(len(h),1024,replace=False)]
    omega=r.standard_normal((1024,160),dtype=np.float32)
    Q=la.qr(sampled.T@omega,mode='economic',check_finite=False)[0]
    u=sampled@Q
    return np.ascontiguousarray(Q@la.eigh(u.T@u,check_finite=False)[1][:,-128:])
def ts(msg):
    elapsed=time.monotonic()-started
    line=f'{time.strftime("%Y-%m-%d %H:%M:%S")} {msg} elapsed={elapsed:.1f}s'
    print(line,flush=True)
    with (FIT/'log.txt').open('a')as z:print(line,file=z)
def train():
    check_write(R82,2**30)
    FIT.mkdir(exist_ok=False)
    src=jsonread(DEV/'index.json')
    need(src['state']=='completed','dev')
    rows=oldrows()
    owner,j,tok=rows82(rows)
    h=un(references('h8'))
    V=un(references('v'))
    y=np.concatenate([V[:,0],V[:,0]-V[:,1]],1)
    # Exclude all deviations from the first piece due to the edge cut.
    need(not np.any(y[j==0,1024:]),'first')
    bias=np.stack([y[j==i].mean(0)for i in range(11)])
    np.save(FIT/'bias.npy',bias)
    errs=[]
    ts('train 0/24')
    for step in range(25):
        mu=h.mean(0)
        P0=project(h-mu,45820+step)
        if step in (0,24):
            # Same readout family on real hs8 and real hs20. Test on rolled hs20.
            P1=np.concatenate([P0,project(h-mu,75820+step)],axis=1)
            feat=model_features(h,j,mu,P1,3)
            np.savez(FIT/f'read{step}.npz',P=P1,mu=mu,coef=solve(feat,y-bias[j]),simple=solve(feat[:,:256],y-bias[j]))
        if step==24:break
        f=DEV/f's{step+1}.npy'
        check(f,src['files'][f.name])
        target=un(np.load(f))
        change=target-h
        intercept=change.mean(0)
        parts={};row=[]
        for m in range(4):
            feat=model_features(h,j,mu,P0,m)
            co=solve(feat,change-intercept)
            parts[M[m]]=co
            row.append(float(1-norm2(feat@co+intercept-change).sum()/norm2(change).sum()))
        errs.append(row)
        np.savez(FIT/f'block{step}.npz',P=P0,mu=mu,bias=intercept,**parts)
        h=target
        if step%3==2:ts(f'train {step+1}/24 eta={(time.monotonic()-started)*(23-step)/(step+1):.1f}s')
    # Direct native-coordinate readout, fixed random Fourier-free embedding and hs8 controls.
    from p4574_forecast import rowtable
    emb=rowtable('model.embed_tokens.weight',tok.tolist())
    e=np.stack([emb[k] for k in tok]).astype('f4')
    for lab,u in [('emb',e),('h8',un(references('h8')))]:
        mu=u.mean(0);P0=project(u-mu,202612)
        ft=model_features(u,j,mu,P0,3)
        np.savez(FIT/f'{lab}.npz',P=P0,mu=mu,coef=solve(ft,y-bias[j]),simple=solve(ft[:,:128],y-bias[j]))
    ts('fit complete')
    save(FIT/'index.json',dict(code=sha(Path(__file__)),parent=sha(DEV/'index.json'),trainR=errs,files={v.name:sha(v)for v in FIT.iterdir()}))
started=time.monotonic()
if __name__=='__main__':
    with threadpool_limits(limits=5):train()
