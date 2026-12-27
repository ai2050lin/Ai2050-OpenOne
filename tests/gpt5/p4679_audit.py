"""Independent token, reconstruction, forecast and treatment checks."""
from p4679_panel import *
def audit(tag):
    d=B/tag[0]
    train=B/(tag[0]+'t')
    report={}
    tok=Tokenizer.from_file(str((Q if tag=='qwen' else G)/'tokenizer.json'))
    test=read(B/f'{tag}_test.json')
    obj=[r for r in read(B/'panel.json')['test'] for _ in r['names']]
    n=len(obj)*8
    a=np.load(d/'arms.npz')
    z=np.load(d/'scores.npy')[:n]
    v=np.load(d/'target.npy')
    s=read(B/f'{tag}_metrics.json')
    fit=np.load(d/'forecast20.npz')['joint']
    for k in (0,8,14,20):
        def norm(x):return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(min=1e-12)
        def x(dir):return norm(np.load(dir/f'x{k}.npy',mmap_mode='r').astype(float))
        u=x(train)
        w=x(d)
        mean=u.mean(0)
        tr=norm(u-mean)
        te=norm(w-mean)
        def kernel(y,zero=False):
            # All hs0 final colons are identical. In the frozen FP32
            # implementation a tiny common residual normalizes to one unit.
            # Reproduce that common Gram constant explicitly and audit dropping it.
            if k==0:
                assert np.array_equal(u[:,4],np.broadcast_to(u[0,4],u[:,4].shape))
                assert np.array_equal(w[:,4],np.broadcast_to(u[0,4],w[:,4].shape))
                r=(sum(y[:,j]@tr[:,j].T for j in range(4))+int(not zero))/5
            else:r=sum(y[:,j]@tr[:,j].T for j in range(5))/5
            return (r+r**2)/2
        Y=np.load(train/'target.npy').astype(float)
        expected=Y.mean(0)+kernel(te)@np.linalg.solve(kernel(tr)+np.eye(len(tr))*.1,Y-Y.mean(0))
        error=abs(expected-np.load(d/f'forecast{k}.npz')['joint']).max()
        assert error<.005,error
        report[str(k)]=float(error)
        if k==0:
            clean=Y.mean(0)+kernel(te,True)@np.linalg.solve(kernel(tr,True)+np.eye(len(tr))*.1,Y-Y.mean(0))
            report['hs0_no_constant_max_change']=float(abs(clean-expected).max())
            np.save(B/f'{tag}_hs0_no_constant.npy',clean)
    counts={}
    doses=np.stack([a[f'd{k}'] for k in range(-4,5)],1)
    assert np.array_equal(doses.reshape(n,-1),v[:,12:])
    for j,row in enumerate(test[:n]):
        t=tok.encode(row['text'])
        assert t.ids==row['ids']
        l,r=row['slots']
        assert t.ids[l-4:l]==t.ids[r-4:r]
        pair=test[j^3]
        assert (l,r)==tuple(pair['slots']) and row['i']==pair['i']
        assert [row['ids'][i] for i in (l,r)]==[pair['ids'][i] for i in (l,r)]
        assert [i for i in range(len(pair['ids'])) if pair['ids'][i]!=row['ids'][i]]==(
            [l-5,r-5] if j%8<4 else [len(t.ids)-5])
        target=tok.decode([t.ids[(l,r)[row['frame']%2]]]).strip()
        assert int(target=='interior')==row['inner']
        o=obj[j//8]
        gold=o[target.replace('exterior','outer').replace('interior','inner')]
        opposite=o['inner' if gold==o['outer'] else 'outer']
        if z[j].argmax()!=gold:continue
        direction=1 if fit[j,0]>0 else -1
        p=fit[j,12:].reshape(9,11).argmax(1)
        requested=fit[j,1:12].argmax()
        first=next((k for k in range(5) if p[4+direction*k]==requested),4)
        for suffix in ['both','verb' if j%8<4 else 'ordinal']:
            key=o['kind']+'_'+suffix
            q=counts.setdefault(key,dict(fixed=np.zeros((2,5),int),adaptive=np.zeros((2,6),int)))
            for label,steps in [('fixed',range(5)),('adaptive',[min(4,int(first*t+.5)) for t in [0,.5,1,1.5,2,4]])]:
                for i,step in enumerate(steps):
                    win=a['d'+str(step*direction)][j].argmax()
                    if opposite!=gold:q[label][0,i]+=int(win==opposite)
                    else:q[label][1,i]+=int(win!=gold)
    for key,q in counts.items():
        for name,arr in q.items():
            ch=s[key]['dose'][name]
            assert arr.tolist()==[ch['success'],ch['damage']]
    return dict(prediction_max=report,rows=n,curves=len(counts)*2)
if __name__=='__main__':
    old.verify(B/'seal.json')
    for t in sys.argv[1:] or models:
        doc=audit(t)
        print(t,doc)
        write(B/f'{t}_check.json',doc)
