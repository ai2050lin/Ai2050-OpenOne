"""Local independent arithmetic checks via 55 explicit pairwise margins."""
from p4659_metrics import *
def audit(tag):
    items=read(B/'pairs.json')
    train=read(O58/'pairs.json')
    assert not set(a['group'] for a in items)&set(a['group']for a in train)
    assert len(set(a['index']for a in items))==len(items)
    for a,b in zip(items[::2],items[1::2]):
        assert (a['bin'],a['gold'],a['group'])==(b['bin'],b['gold'],b['group'])
    ok=np.array([True]*len(items))
    different=ok.copy()
    idx=np.array([a['index']for a in items])
    for t in tags:
        rows=read(B/(t+'.json'))
        scores=np.load(stage(t,2)/'scores.npy')[:,idx]
        ok&=(scores.argmax(-1)==np.array([o['gold']for o in items])[None,:,None]).all((0,2))
        for a in rows:assert len(a['ids'])-a['end']==5
        for j in [0,1]:
            for i in range(len(items)):
                def tokens(k):
                    r=rows[j*len(rows)//2+idx[k]*2]
                    return r['ids'][r['start']:r['end']]
                assert len(tokens(i))==len(tokens(i^1))
                different[i]&=set(tokens(i)).isdisjoint(tokens(i^1))
    assert np.array_equal(ok&ok[np.arange(len(ok))^1],[a['both']for a in items])
    assert np.array_equal(different,[a['distinct']for a in items])
    forecast=np.load(B/(tag+'_modes.npy'))
    assert np.array_equal(forecast[0],np.load(B/(tag+'_forecast.npy')))
    errors=[]
    lo,hi=np.triu_indices(11,1)
    for step,objects,base,src in [(1,train,O58,O58/(tag[0]+'1')),(3,items,B,stage(tag,2))]:
        p=stage(tag,step)
        assert read(p/'phase.json')['forecast']==(sha(B/'forecast.json')if step==3 else None)
        native=np.load(src/'scores.npy').reshape(2,-1,2,11)
        writes=np.load(src/'write.npy',mmap_mode='r')
        if step==1:
            n=(len(read(base/(tag+'.json')))-376)//4
            native=np.load(src/'scores.npy').reshape(-1,11)[-4*n:].reshape(2,n,2,11)
        which=[o['index']for o in objects]
        W=writes.reshape(2,native.shape[1],2,-1)[:,which].astype(float)
        U=np.load(O57/(tag[0]+'3/bases.npz'))['0'].astype(float)
        D=np.diff(W,axis=2).squeeze(2)
        D=(D-D[:,np.arange(len(which))^1])/2
        D-=D@U@U.T
        errD=float(np.max(abs(D-np.load(p/'d.npy'))))
        assert errD<1.e-5,errD
        y=np.load(p/'out.npz')
        z=measured(tag,step)
        assert np.max(abs(y['open_native']-native[:,which,1]))<.002
        gap=max(float(np.abs(y['off_'+k]-y['offSwap_'+k]).max())for k in ('native','vp'))
        assert gap==read(p/'errors.json')['blocked'] and gap<.002
        def margins(k):
            a=y[k].astype(float)
            return a[...,hi]-a[...,lo]
        def sq(x):return (x*x).sum(-1)/121
        worst=0
        for m in modes:
            x=margins(m+'_native')-margins(m+'_erase')
            v=(margins(m+'_vp')-margins(m+'_vm'))/.25
            a=(sq(x+v)-sq(x-v))/(4*sq(x))
            b=sq(v)/sq(x)
            g=np.stack([a,b,np.clip(a/b,0,1)],-1)
            xc,d,vc=local(z,m)
            worst=max(worst,float(abs(g-geometric(xc,vc)).max()))
            assert np.min(energy(d)*energy(vc)-dot(d,vc)**2)>-1.e-10
            for k in y.files:
                if k.startswith(m+'_'):
                    e1=sq(margins(k)-margins(m+'_native'))/sq(x)
                    e2=energy(z[k]-z[m+'_native'])/energy(xc)
                    worst=max(worst,float(abs(e1-e2).max()))
        assert worst<1.e-7,worst
        errors.append(dict(step=step,projection_max=errD,margin_max=worst,**read(p/'errors.json')))
    write(B/(tag+'_audit.json'),errors)
    print(tag,errors)
if __name__=='__main__':
    check_write(B,64<<20)
    for tag in sys.argv[1:]or tags:audit(tag)
