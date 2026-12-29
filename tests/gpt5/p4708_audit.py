"""Local cross-checks from raw endpoints and sealed Gram arrays."""
from p4708_evaluate import *
from p4707_audit import slopes
import p4708_free
def audit(tag):
    f=R/tag[0]
    for name in ['done.json','forecast.json']:
        for k,v in read(f/name).items():assert sha(f/k)==v
    assert read(f/'plan.json')['seal']==sha(R/'seal.json')
    old.verify(R/f'{tag}_free_lock.json')
    assert (f/'forecast.json').stat().st_mtime < (R/f'{tag}_free_lock.json').stat().st_mtime < (f/'endpoints.npz').stat().st_mtime
    err=read(f/'audit.json');assert max(err.values())<.005
    doc=read(R/f'{tag}.json')
    assert doc==make(tag,read(R/'groups.json'))
    assert len({w for q in read(R/'groups.json')for w in q['names']})==96
    for lab in ('binary','near','null','exact'):
        rows=doc[lab]
        for i,j in enumerate(rotate(len(rows))):
            delta=[k for k,(a,b)in enumerate(zip(rows[i]['ids'],rows[j]['ids']))if a!=b]
            assert delta==[len(rows[i]['ids'])-11]
    eps=0.
    def verify(a,b):
        nonlocal eps
        eps=max(eps,float(np.max(np.abs(a-b))))
    p=np.load(f/'pred.npz')
    free=np.load(R/f'{tag}_free.npz')
    for key,v in p4708_free.free(tag,False).items():verify(v,free[key])
    dy=slopes(np.load(f/'dynamic.npz'))
    verify(dy,effects(np.load(f/'dynamic.npz')))
    y=slopes(np.load(prev07/tag[0]/'dynamic.npz'))
    z=np.load(prev07/tag[0]/'endpoints.npz')
    ids=256+np.array([j for j,r in enumerate(read(prev07/f'{tag}.json')['three'])if r['mode']=='near'])
    def center2(a):return (a.astype(float)[:,:,None]-a.astype(float)[:,None]).mean(-1)
    u=center2(z['base'][ids])
    v=center2(z['14whole'][ids])
    d=center2(z['14drop'][ids])-u
    diff=d-np.roll(d.reshape(-1,3,11),-1,axis=1).reshape(-1,11)
    for n,target in [(288,np.column_stack([u,v,diff])),(256,y)]:
        rows=doc['old']+doc['near']if n==288 else doc['dyn']+doc['binary']
        lab=np.array([r['slot' if n==288 else 'frame']for r in rows])
        m=len(target)
        if n==256:lab=lab.reshape(-1,4)[:,:2].ravel()
        temp=np.stack([target[lab[:m]==l].mean(0) for l in lab])
        verify(temp[m:],p[str(n)+'template'])
        for k in ['0','8','14']:
            g=np.load(f/f'grams{k}.npz')
            name=g[str(n)+'N'];ctx=(g[str(n)+'A']+g[str(n)+'B'])/2
            if n==256:
                A=np.zeros((256,512));D=A.copy()
                for j in range(256):
                    idx=4*(j//2)+j%2
                    A[j,[idx,idx+2]]=.5
                    D[j,[idx,idx+2]]=[1,-1]
                name=name[np.ix_(A.argmax(1),A.argmax(1))]
                contrast=D@ctx@D.T
                ctx=A@ctx@A.T+contrast/max(1.e-5,np.diag(contrast)[:m].mean())
            for model,ker in [('ctx',ctx),('mix',.5*(name+ctx))]:
                def solve(H):
                    U=np.ones((m+1,m+1));U[0,0]=0
                    U[1:,1:]=H[:m,:m]+np.eye(m)*.05
                    ab=np.linalg.solve(U,np.vstack([np.zeros((1,target.shape[1])),target-temp[:m]]))
                    return temp[m:]+ab[0]+H[:m,m:].T@ab[1:]
                H=ker+ker**2
                est=solve(H)
                if n==256:
                    chooser=np.array([2*int(rows[j]['chosen'])-1 for j in A.argmax(1)])
                    signed=solve(H*np.outer(chooser,chooser));signed[:,22:24]=est[:,22:24]
                    est=signed
                verify(est,p[str(n)+model+k])
    st=read(R/f'{tag}_predicted.json')
    for key,sl in ranges.items():
        expected=1-np.sum((dy[:,sl]-p['256ctx14'][:,sl])**2)/np.sum((dy[:,sl]-y[:,sl].mean(0))**2)
        verify(expected,st[key]['R']['ctx14'][0])
    score=read(R/f'{tag}_causal.json')
    ep=dict(np.load(f/'endpoints.npz'));cal=np.load(f/'cal.npy').argmax(-1)
    def events(a,b):
        return np.array([np.argmax(v)not in np.argsort(q)[-2:] for q,v in zip(a,b)])
    truth=events(ep['base'][256:],ep['14oF'][256:])
    pred=events(p['288ctx14'][:,:11],p['288ctx14'][:,11:22])
    item=st['tri']['main']['all']['ctx14']
    assert np.sum(truth&pred)==item['tp']and np.sum(truth)==item['tp']+item['fn']and pred.sum()==item['tp']+item['fp']
    num=0
    for l in ['8','14']:
        geo=np.load(f/f'geometry{l}.npz')
        for mode,prefix in [('near','three'),('binary','binary')]:
            rows=doc[mode];sample=[]
            for j,r in enumerate(rows):
                g=r['g']*3
                c=[cal[g+r['order'][k]]for k in [r['slot'],(r['slot']+1)%3]]if mode=='near'else [cal[g],cal[g+2]][::(1 if r['chosen']else -1)]
                if c[0]!=c[1]:sample.append([j+256*int(mode=='near'),*c])
            i,a,b=np.array(sample).T
            verify(np.sum(geo[prefix+'a']**2)/np.sum(geo[prefix+'d']**2),score[mode][l]['energy'][0])
            for mask in ('obc'if l=='8'else 'obckvm'):
                z=score[mode][l]['all'][mask]
                def margin(letter):
                    w=ep[l+mask+letter].astype(float)
                    return np.mean(w[i,a]-w[i,b])
                m=margin('0')
                for key in 'PRF':
                    verify(m-margin(key),z[key][0]);num+=1
                verify(z['SP'][0]+z['SR'][0],m-margin('F'))
    assert eps<.0001,eps
    print(tag,'passed',eps,num,max(err.values()))
    return dict(error=eps,contrasts=num,gpuError=max(err.values()),forecastsLocked=True)
if __name__=='__main__':
    old.verify(R/'seal.json')
    z={key:audit(key)for key in sys.argv[1:]or MODELS}
    if not sys.argv[1:]:
        if (R/'final.json').exists():old.verify(R/'final.json')
        else:write(R/'recheck.json',z)
