"""Independent P4745 readback: 55 margins, 8-name Gram matrices, projection constraints and SVD."""
from p4745_score import *
def verifier(k):
    d=R/k;q=read(R/f'{k}.json');rows=q['rows'];n=len(rows)
    e=np.load(d/'early.npz');t=np.load(d/'trace.npz');s=np.load(d/'scores.npz');br=np.load(d/'branches.npz')
    x=s['logits'].astype(float);ii,jj=np.triu_indices(11,1)
    def pairs(v):return v[...,ii]-v[...,jj]
    def dot55(u,v):return np.sum(u*v,-1)
    def cs(u,v):return dot55(u,v)/(dot55(u,u)*dot55(v,v))**.5
    def diff(z,j,target=None):
        b,c=pairs(z[j]-z[0]),pairs(z[j+1]-z[0])
        a=pairs(z[1]-z[0])if target is None else pairs(target)
        return cs(a,b)-cs(a,c)
    def gram(v):
        # Independently use dot products on all 8 names within group.
        r=v.reshape(-1,8,v.shape[-1]).astype(float)
        g=r@r.transpose(0,2,1);I=np.eye(8);u=np.arange(8);f=I-I[u^2]
        def sim(b):
            numer=(f[None]*(b@g)).sum(2)
            return numer/np.sqrt((f[None]*(f@g)).sum(2)*(b[None]*(b@g)).sum(2))
        return np.stack([(sim(I[u^1]-I[u^j])-sim(I[u^5]-I[u^j])).flatten()for j in (3,7)],1)
    checks={}
    late=np.load(d/'track.npz')
    assert np.array_equal([len(r['ids'])-1 for r in rows],late['pos'])
    for g in range(n//8):
        r=rows[g*8:g*8+8];y=[a['gold']for a in r]
        assert len(set(a['name'].casefold()for a in r))==8 and y[:4]==y[4:] and y[0]==y[1] and y[2]==y[3]
        assert (y[0]==y[2])==(g<491)
    h=late['late'];checks['early']=abs(h[0]-e['h14'][2]).max()
    u=gram((h[-1]-h[0]).astype(float));del h
    v=diff(x,4);v0=diff(x,2)
    y=np.c_[u,v0,v0-u[:,0]]
    checks['angles']=abs(y-t['truth']).max()
    checks['error']=abs((pairs(x-x[1])**2).mean(2)-t['E']).max()
    checks['restore']=abs(x[1]-x[13]).max()
    checks['head']=abs(br['traj'][-1,0]-x[:8]).max()
    checks['native']=abs(br['test']-x[1]).max()
    checks['both']=abs(br['traj'][-1,0,0]-br['clamp'][2,0]).max()
    ca,cm=[diff(a,4,x[1]-x[0])for a in br['clamp'].astype(float)[:2]]
    delta=(e['lex']-y)**2-(e['hs14']-y)**2
    expected=np.c_[u[:,1],v,diff(x,6),t['E'][7]-t['E'][6],(cm-v)**2-(ca-v)**2,delta[:,1],delta[:,3]]
    checks['registered']=abs(expected-t['tests']).max()
    actual=read(R/f'{k}_metrics.json')
    checks['means']=abs(expected[:N].mean(0)-[j['mean']for j in actual['tests'].values()]).max()
    oldrows=read(old44/f'{k}.json')['rows']
    old=design(oldrows,np.load(old44/k/'early.npz'));new=design(rows,e)
    z=np.load(old44/k/'scores.npz')['logits'].astype(float)
    state=np.load(old44/k/'state.npz');w=state['N']-state['A']
    u=gram(w);v=diff(z,2);train=np.c_[u,v,v-u[:,0]]
    for key in new:
        worst=0
        for f,mask in enumerate(e['masks']):
            test=np.arange(n)//8%4==f
            if key=='lex':
                disjoint={a['name'].casefold()for a,b in zip(rows,test)if b}
                assert not disjoint&{a['name'].casefold()for a,b in zip(oldrows,mask)if b}
            a=old[key][mask];mu=a.mean(0);std=a.std(0);std[std<1e-5]=1
            L,D,V=np.linalg.svd((a-mu)/std,full_matrices=False)
            off=train[mask].mean(0)
            check=off+np.clip((new[key][test]-mu)/std,-4,4)@V.T@((D/(D*D+150))[:,None]*(L.T@(train[mask]-off)))
            worst=max(worst,abs(check-e[key][test]).max())
        checks[key]=worst
    checks={k1:float(v)for k1,v in checks.items()}
    print(k,checks,flush=True)
    assert max(checks.values())<.01 and max(checks[z]for z in ['error','registered','angles','means'])<1e-6
    write(R/f'{k}_verify.json',checks)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:verifier(tag)
