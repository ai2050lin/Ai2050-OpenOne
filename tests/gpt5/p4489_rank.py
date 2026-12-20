"""Partition and rank natural terminal head differences in native V/O coordinates."""
from p4489_small import *
from scipy.sparse import csr_matrix
ROOT=BASE/'rank';D=ROOT/'local';PF=ROOT/'preflight.json'
PAR='49ee3f57a447940042e6c4db14bd3930cfd316a8d77b2343e9c19ad5c0320693'
GROUPS=['full','end','rest','pre','late','att','mlp','a5','m5','embed','b0','b5','b13','b20','b28',
        'row','strong','random','one','coord','energy','noise','scalar','magnitude','random_weight','first_weight']
def prior():parent_check();checkmod(span,PAR)
def design():
    return protocol(__file__,'rank','用原生 V 行、输入坐标与标量复算末位置写入',
      '按开发属交互在 O 投影中的贡献固定少量行列，可以优于按强度或随机选择。',
      '将同一词片映射复用于直接值、残差增量和每一原生列。开发属排序后同时检验单题与同属双差。',
      'P4488 receiver name contributions minus development reference. Position bins and probabilities frozen. '
      'Use exact dev interaction dot full down write per native row, input coordinate, scalar. Compare 16/128 '
      'V rows per head, 128/5120 inputs, 128/655360 scalars, versus strength and seeded random. Require '
      'both panels R>.10 and gain>=.05 family lower>0 over both controls and zero on single and interaction '
      'joint O output. Remaining windows and token groups descriptive. Group disjoint paths add to full with '
      'rounding retained as residual. Check developer interpolation vs stored material <1e-6 and projected '
      'RMS error <.02. Fix signed vectors before model interventions. 4000 family draws seed4475. CPU 900s 72MiB.',
      dict(span=PAR,groups=GROUPS,ranking_seed=4489))
def operator(q,a,last=None):
    # Sparse natural token aggregation minus a rank-200 interpolated developer mean.
    p,n=al.parts(q);keep,ix,si,pos=slots(q)
    W,_,_,_,m,_,_=a
    w=W[:,0]*m[:,0,None]
    if last is not None:w=w*((np.arange(10)==(n-1)[:,None])==last)
    slot=np.full((len(keep),10),-1);slot[si,pos]=np.arange(len(si))
    ii,jj=np.where(np.arange(10)<n[:,None])
    S=csr_matrix((w[ii,jj],(ii,slot[ix[ii],jj])),shape=(TOTAL,len(si)))
    mapping=np.zeros((200,len(si)));src=np.zeros((TOTAL,200))
    for pp in range(2):
        d=np.flatnonzero(p[:DEV]==pp)
        for L in range(1,11):
            rows=np.flatnonzero((n==L)&(p==pp));idx=pp*100+(L-1)*10
            if not len(rows):continue
            src[rows,idx:idx+L]=w[rows,:L]
            lower=np.arange(L)[None,:,None]/L
            l0=np.arange(10)[None,None,:]/n[d,None,None]
            overlap=np.maximum(0,np.minimum(lower+1/L,l0+1/n[d,None,None])-np.maximum(lower,l0))
            dt,token=np.where(np.arange(10)<n[d,None])
            mapping[idx:idx+L,slot[ix[d[dt]],token]]=overlap[dt,:,token].T*L/len(d)
    M=csr_matrix(mapping);R=csr_matrix(src)
    return lambda z:S@z-R@(M@z)
def native(q,l):
    z=np.load(span.D/f'b{l}.npz')
    a=packet(l,q);J=operator(q,a)
    V,O=f64(z['V']),f64(z['O'])
    raw=f64(z['raw']);H=J(raw)
    need(np.max(np.abs(H-source(a[2],a)))<1e-6,'token operator')
    X=J(f64(z['x']));proj=J(z['pieces'].astype(float).transpose(1,0,2).reshape(len(raw),-1)).reshape(TOTAL,-1,128)
    first=operator(q,a,True)(raw)
    v={'full':H,'end':first,'rest':H-first,'pre':proj[:,:5].sum(1),'late':proj[:,5:].sum(1),
       'att':proj[:,1::2].sum(1),'mlp':proj[:,2::2].sum(1),'embed':proj[:,0],
       'a5':proj[:,3],'m5':proj[:,4]}
    for i,(left,right) in enumerate(span.BANDS):v['b'+str(left)]=proj[:,1+i*2:3+i*2].sum(1)
    need(span.err(v['pre']+v['late'],H)<.02 and span.err(X@V.T,H)<.02,'replay')
    # Use the actual cross-head O sum when assigning signed contribution.
    return H,X,V,O,v,z['start'].item(),z['output_start'].item(),a
def select(q,l,info,total):
    H,X,V,O,v,sv,so,packet0=info
    rng=np.random.default_rng(4489+l)
    e=cross(H[:DEV]).reshape(-1,128)
    t=cross(X[:DEV]).reshape(-1,5120)
    y=cross(total[:DEV]).reshape(-1,5120)
    G=y@O
    scores=V*(G.T@t)
    def top(x,n):return np.argsort(-x.ravel(),kind='stable')[:n]
    r=(G*e).sum(0);c=scores.sum(0)
    o=np.linalg.norm(O,axis=0)
    w,_,value,_,mass,_,_=packet0
    h0=(w[:DEV,0,:,None]*value[:DEV]).sum(1)*mass[:DEV,:1]
    rows=top(r,16);coord=top(c,128);scalar=top(scores,128)
    ids=dict(row=rows,strong=top(np.linalg.norm(h0,axis=0)*o,16),random=rng.permutation(128)[:16],one=rows[:1],
             coord=coord,energy=top(np.linalg.norm(X[:DEV],axis=0)*np.sqrt(np.maximum((V*(O.T@O@V)).sum(0),0)),128),
             noise=rng.permutation(5120)[:128],scalar=scalar,magnitude=top(abs(V),128),
             random_weight=rng.choice(V.size,128,replace=False),first_weight=scalar[:1])
    tab=[]
    for k,col in ids.items():
        a=np.zeros_like(H)
        if k in ('row','strong','random','one'):
            a[:,col]=H[:,col];units=[(j,-1,r[j],0.) for j in col]
        elif k in ('coord','energy','noise'):
            a=X[:,col]@V[:,col].T;units=[(-1,j,c[j],0.) for j in col]
        else:
            units=[]
            for i,j in zip(*np.unravel_index(col,V.shape)):
                a[:,i]+=X[:,j]*V[i,j]
                units.append((i,j,scores[i,j],V[i,j]))
        v[k]=a
        for rank,(i,j,d,par) in enumerate(units):
            tab.append(dict(block=l,head=HEAD[l],method=k,rank=rank+1,local=int(i),
                vrow=int(sv+i) if i>=0 else -1,ocol=int(so+i) if i>=0 else -1,input=int(j),
                contribution=float(d/(y*y).sum()),weight=float(par) if i>=0 and j>=0 else None))
    return tab
def run(q,s):save(D/'source.json',dict(grid=digest(q),span=PAR))
def assess(Y,method,f):
    ref=Y['full']
    out={}
    for k in method:
        y=Y[k]
        out[k]=dict(projection=projection(ref,y,f),score=stats(ref,y,y*0,f))
    for key,ctl in [('row',['strong','random']),('coord',['energy','noise']),('scalar',['magnitude','random_weight'])]:
        d=out[key]
        d['controls']={k:stats(ref,Y[key],Y[k],f) for k in ctl}
        d['passed']=all(z['passed'] for a in [d['score'],*d['controls'].values()] for z in a.values())
    return out
@threadpool_limits.wrap(limits=4)
def score(q,s,first):
    log=cpu_log(D) if first else lambda *args:None
    log('start',0,6);tab=[];rep={};summary=[]
    data={}
    for i,l in enumerate(HEAD):
        data[l]=native(q,l);log(str(l),i+1,6)
    total=sum(d[0]@d[3].T for d in data.values())
    for l,info in data.items():tab.extend(select(q,l,info,total))
    log('locked',3,6)
    path=D/'locked.npy'
    if first:dest=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(GROUPS),2,2*HOLD,128))
    else:dest=np.load(path,mmap_mode='r')
    for i,k in enumerate(GROUPS):
        val=np.stack([info[4][k][DEV:] for info in data.values()]).astype(np.float32)
        if first:dest[i]=val
        else:need(np.array_equal(dest[i],val),'lock')
    if first:dest.flush()
    del dest
    # Thin QR is an exact norm and dot-product isometry for the combined O columns.
    R=np.linalg.qr(np.concatenate([d[3] for d in data.values()],1),mode='r')
    for j,(key,ix) in enumerate(panels()):
        Y={k:np.concatenate([d[4][k][ix] for d in data.values()],1)@R.T for k in GROUPS}
        need(np.allclose(np.sum(Y['full']**2,1),np.sum(total[ix]**2,1)),'O')
        panel=assess(Y,GROUPS,fam(q))
        rep[key]=panel
        for k,v in panel.items():
            summary.append(dict(frame=key,method=k,record=v['score']['record']['R'][0],interaction=v['score']['interaction']['R'][0],
               projection=v['projection']['record'][0],paired=v['projection']['interaction'][0]))
        log(key,j+4,6)
    rep['locked']=file_sha(path);log('done',6,6)
    return rep,tab,summary
if __name__=='__main__':launch(ROOT,design,run,score,prior,False)
