from p4593_base import *
def cut(x,r=2):
    u,s,v=np.linalg.svd(dc(x).transpose(0,3,1,2),full_matrices=False)
    return ((u[...,:r]*s[...,None,:r])@v[...,:r,:]).transpose(0,2,3,1)
def obtain(a,b):
    return np.einsum('qiht,qjhtc->qijc',a,b,optimize=True)
def train():
    y=cent(tables('dev')[0])
    z=y-y[:,:1,:1]
    grid=np.indices((6,6));seen=(grid<3).any(0)
    def fit(z):
        flat=lambda m:z[:,m].transpose(0,2,1).reshape(528,-1)
        x,t=flat(seen),flat(~seen)
        return np.linalg.solve(x.T@x/528+.01*np.eye(27),x.T@t/528)
    wk=[0,1,3,2,4,5];wv=[0,1,5,4,3,2]
    W=fit(z);other=fit(z[:,wk][:,:,wv])
    return W,other
def weights(k):
    return np.linalg.solve(k[:len(k[0])]+.03*np.eye(k.shape[1]),k[len(k[0]):].T).T
def make(d):
    doc=jsonread(D/'panel.json')
    b0=np.load(d/'lex.npz');E=b0['E'];ids=b0['ids']
    names=[np.searchsorted(ids,r['ids'][5:-7])for r in doc['rows']]
    need(all(np.array_equal(ids[a],r['ids'][5:-7])for a,r in zip(names,doc['rows'])),'token')
    counts=np.array(list(map(len,names)))
    form=np.array([v['form']for v in doc['rows']])
    c=np.array(doc['cases']);R=np.repeat(c[:,0],6);S=c.ravel()
    def normalize(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-12)
    formkernel=((form[:,None]==form).astype(float))
    length=np.exp(-abs(counts[:,None]-counts)*.5)
    matched=np.zeros((len(names),len(E)),np.float32)
    word=[];hist=[]
    for i,a in enumerate(names):
        matched[i,a]=1
        r=E[a];word.append([r.mean(0),r[0],r[-1]])
        h=r.copy()
        for j in range(1,len(r)):h[j]+=.65*h[j-1]
        hist.append(h)
    w=normalize(np.stack(word)).reshape(len(names),-1)
    k1=w@w.T/3
    lex=normalize(matched);k0=lex@lex.T
    k0=(k0+length+formkernel)/3
    pred={};target=np.concatenate([np.load(d/(k+'.npy')).reshape(288,40,11,-1)for k in ['A','Ac','B']],-1)
    arrays=[np.zeros((2160,40,11,13))for _ in range(2)]
    for pos in range(11):
        sel=np.flatnonzero(counts[R]>pos);n=int((sel<288).sum())
        if not n:continue
        r=R[sel];s=S[sel];f=pos/(counts[r]-1)
        j=f*(counts[s]-1);lo=np.floor(j).astype(int);hi=np.ceil(j).astype(int)
        tags=np.array([names[a][round(b)]for a,b in zip(s,j)])
        coord=(length[r[:,None],r[:n]]+length[s[:,None],s[:n]])*.5
        typ=(formkernel[r[:,None],r[:n]]+formkernel[s[:,None],s[:n]])*.5
        def interp(seq):
            g=normalize(np.stack([seq[a][i]*(1-v+i)+seq[a][k]*(v-i)for a,i,k,v in zip(s,lo,hi,j)]))
            return g@g[:n].T
        local=interp([E[a]for a in names]);history=interp(hist)
        for t,(name,l,h)in enumerate([(k0,tags[:,None]==tags[:n],length[s[:,None],s[:n]]),(k1,local,history)]):
            K=((1.+l+h+name[r[:,None],r[:n]]+name[s[:,None],s[:n]]+coord+typ)/7)**2
            arrays[t][sel[n:]-288,:,pos]=(weights(K)@target[sel[:n],:,pos].reshape(n,-1)).reshape(-1,40,13)
    for t,key in enumerate(['lex','emb']):
        p=arrays[t].reshape(360,6,40,11,13)
        pred[key+'_A']=p[...,0];pred[key+'_Ac']=p[...,1];pred[key+'_B']=p[...,2:]
        for j,tag in enumerate(['raw','mass']):pred[key+'_'+tag]=cut(obtain(p[...,j],p[...,2:]))
    return pred,k0,k1,c
def direct(pred,k0,k1,c):
    old=verify92('dev1')
    mask=np.load(old/'cases.npy')[:,0]>=26
    a={str(l):cent(np.load(old/f'local{l}.npy')[mask,5].reshape(48,6,6,11).astype(float)) for l in [8,20,26,32]}
    for i,k in enumerate(['raw','mass','equal']):a[k]=cent(np.load(old/'local8.npy')[mask,i].reshape(48,6,6,11).astype(float))
    a['end']=cent(tables('dev')[0])
    for k,y in a.items():
        pred['role'+k]=dc(np.tile(y.reshape(24,2,6,6,11).mean(0),(180,1,1,1)))
    for n,k in [('lex',k0),('emb',k1)]:
        G=sum(k[col[:,None],col[None,:48]]for col in c.T)/6
        K=weights(((G+1.)/2)**2)
        for tag,y in a.items():
            pred[n+tag]=cut((K@dc(y).reshape(48,-1)).reshape(360,6,6,11))
def seal(cal):
    guard93();need(not (D/'seal.json').exists(),'once')
    d=verified(cal);pred,k0,k1,c=make(d)
    direct(pred,k0,k1,c)
    pred['W'],pred['W2']=train()
    need(all(np.isfinite(v).all()for v in pred.values()),'finite')
    np.savez(D/'pred.npz',**{k:(v if k.startswith('W')else v.astype('f4'))for k,v in pred.items()})
    save(D/'seal.json',dict(time=clock(),pred=sha(D/'pred.npz'),cal=cal,index=sha(d/'index.json'),panel=sha(D/'panel.json'),formula=sha(D/'formula.md'),code=sha(Path(__file__))))
    print(clock(),sha(D/'seal.json'),pred['W'].shape)
if __name__=='__main__':seal(sys.argv[1])
