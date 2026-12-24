"""Freeze LOFO forecasts first. Use gradient diagnostics only in a separate array."""
from p4602_grad import *
arms=['raw','one','multi','half','negative','norm','strongRaw','strongOne','strongMulti']
perm=np.array([list(range(16)),[*range(6,12),*range(6),14,15,12,13]])
keep=[0,1,2,6,7,8]
def dirs(K):
    H=K[np.ix_(keep,keep)].astype(float);s=np.sqrt(H.diagonal())
    out=[];norm=[]
    for i in (0,3):
        m=3-i;u=[];v=[]
        for ii in ([],[m],[m,m+1,2,5]):
            r=np.eye(6)[i]
            if ii:
                X=H[np.ix_(ii,ii)]/np.outer(s[ii],s[ii])
                r[ii]=-np.linalg.solve(X+1e-6*np.eye(len(ii)),H[ii,i]/s[ii])/s[ii]
            need(H[i]@r>0,'step')
            r*=.5/(H[i]@r)
            u.append(r);v.append(np.sqrt(r@H@r))
        out.append(u);norm.append(v)
    return np.array(out),np.array(norm)
def pred(K,c):
    return np.stack([c[j]@K[perm[j,:len(K)]][:,keep].T for j in range(2)])
def features(doc,dr):
    names=[]
    for pair in doc['pairs']:
        for j in range(2):
            ab=pair['ab'][::1-2*j]
            seq=[s for z in ab for s in z['token']]
            tri=[set(zip(*[s.lower()[i:]for i in range(3)]))for z in ab for s in z['names']]
            y=list(map(len,seq))
            for u,v in itertools.combinations(range(4),2):
                for A,B in [(set(seq[u]),set(seq[v])),(tri[u],tri[v])]:
                    y.append(len(A&B)/max(len(A|B),1))
                y.extend([int(seq[u][k]==seq[v][k]) for k in (0,-1)])
            names.append(y)
    def cos(l):
        a=np.load(dr/f'name{l}.npy').astype(float).reshape(-1,4,5120)
        a/=np.linalg.norm(a,axis=-1,keepdims=True)
        a=np.stack([a,a[:,[2,3,0,1]]],1).reshape(-1,4,5120)
        return (a@a.transpose(0,2,1))[:,*np.triu_indices(4,1)]
    return dict(role=np.ones((len(names),1)),form=np.array(names),emb=cos(0),hs8=cos(8))
def fit():
    guard();doc=material62();dr=valid62('grad1');pairs=doc['pairs'];n=len(pairs)
    need(not (D/'forecast.json').exists(),'already sealed')
    old=np.load(R85/'grad2/local/kernel.npz')['B19D'].astype(float)
    Y=np.full((n,2,3,12),np.nan)
    for i,q in enumerate(pairs):
        if q['group']==85:
            K=old[q['old']];Y[i]=pred(K,dirs(K)[0])
    Y=Y.reshape(n*2,36)
    fam=np.repeat([q['family']if q['group']==85 else 'external' for q in pairs],2)
    out={}
    for method,X in features(doc,dr).items():
        pr=np.zeros_like(Y)
        for f in sorted(set(fam)):
            tr=(fam!=f)&(fam!='external');te=fam==f
            Z=(X-X[tr].mean(0))/np.maximum(X[tr].std(0),1e-8)
            mu=Y[tr].mean(0)
            w=np.linalg.solve(Z[tr].T@Z[tr]+10*np.eye(Z.shape[1]),Z[tr].T@(Y[tr]-mu))
            pr[te]=mu+Z[te]@w
        need(np.isfinite(pr).all(),'prediction')
        out[method]=pr.reshape(n,2,3,12).transpose(2,0,1,3)
    np.savez(D/'forecast.npz',**out)
    now=lambda:time.strftime('%Y-%m-%d %H:%M:%S')
    save(D/'forecast.json',dict(time=now(),hash=sha(D/'forecast.npz'),code=sha(Path(__file__)),source=sha(R85/'grad2/local/kernel.npz'),grad=sha(dr/'index.json'),fold=fam.tolist()))
    K=np.load(dr/'kernel.npy').astype(float);base=np.load(dr/'base.npy').reshape(n,16,11)
    coef=[];oracle=[];norms=[]
    for i,q in enumerate(pairs):
        c,s=dirs(K[i])
        train=base[i,[0,6]]
        dose=np.clip(train.max(-1)-train[:,q['new']]+1.5,2,10)
        m=c[:,2:3]
        r=np.concatenate([c,m*.5,-m,m*(s[:,0]/s[:,2])[:,None,None],c*dose[:,None,None]*2],1)
        coef.append(r);oracle.append(pred(K[i],r))
        norms.append(np.linalg.norm(r@np.linalg.cholesky(K[i][np.ix_(keep,keep)]),axis=-1))
    coef,oracle,norms=[np.swapaxes(np.array(a),0,2).swapaxes(1,2) for a in (coef,oracle,norms)]
    need(abs(oracle[:3,:,:,0]-.5).max()<1e-6 and abs(oracle[2,:,:,[2,6,7,8]]).max()<.001,'step')
    print('coef',coef.shape,'oracle',oracle.shape,'max protection',abs(oracle[2,:,:,[2,6,7,8]]).max())
    np.savez(D/'plan.npz',coef=coef,oracle=oracle,norms=norms)
    save(D/'plan.json',dict(time=now(),hash=sha(D/'plan.npz'),forecast=sha(D/'forecast.json'),arms=arms))
def sealed():
    dr=valid62('grad1');p=jsonread(D/'plan.json')
    check(D/'plan.npz',p['hash']);check(D/'forecast.json',p['forecast'])
    f=jsonread(D/'forecast.json');check(dr/'index.json',f['grad']);check(Path(__file__),f['code']);check(D/'forecast.npz',f['hash'])
    return dr
if __name__=='__main__':fit()
