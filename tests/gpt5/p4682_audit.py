"""Independent CPU reconstruction of endpoint contrasts, allocation and prediction hashes."""
from p4682_panel import *
import re
def unit(z):
    return z/np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1e-12)
def audit(tag):
    train=B/(tag[0]+'t')
    test=B/tag[0]
    dev=read(B/f'{tag}_train.json')
    rows=read(B/f'{tag}_test.json')
    obj=read(B/f'{tag}_summary.json')
    assert np.array_equal(np.load(train/'units.npy'),np.load(test/'units.npy'))
    assert all(len(set(m.flatten()))==256 for m in np.load(test/'units.npy'))
    for d,r in [(train,dev),(test,rows)]:
        assert max(read(d/'audit.json')['errors'].values())<.005
        assert read(d/'plan.json')['seal']==sha(B/'seal.json')
        for f,h in read(d/'done.json').items():assert sha(d/f)==h
        for i,row in enumerate(r):
            name=row['text'].splitlines()[1]
            pairs=dict(re.findall(r'(coating|core) of (.*?)(?= and a |$)',name))
            role='core' if 'core' in row['text'].splitlines()[2] else 'coating'
            for j in [1,2,4]:
                after=r[i^j]['text'].splitlines()
                parts=dict(re.findall(r'(coating|core) of (.*?)(?= and a |$)',after[1]))
                chosen='core' if 'core' in after[2] else 'coating'
                assert (chosen==role)==(j!=1)
                assert (parts[chosen]==pairs[role])==(j==2)
                assert set(parts.values())==set(pairs.values())
                assert (parts==pairs)==(j!=4)
        last=np.load(d/'last.npy',mmap_mode='r')
        path=np.load(d/'path.npz')
        arms=np.load(d/'arms.npz')
        for k in arms.files:
            assert np.isfinite(arms[k]).all()
        assert last.shape[:2]==(41,len(r)) and np.isfinite(last[-1]).all()
        assert np.max(abs(arms['free']-arms['base'][np.arange(len(r))^4]))<.005
        assert np.max(abs(arms['bridge']-arms['restore']))<.005
        assert np.array_equal(path['early20'],path['bridge20']) if 'early20' in path else 'bridge20' in path
        assert all(np.isfinite(v).all() and v.min()>-1.e-5 for v in np.load(d/'kl.npz').values())
    # Direct loop over independent families, no use of the bootstrap functions.
    raw=dict(arms)
    e={}
    for name,a,b in [('main','bridge','base'),('necessity','ctrl','cut'),('sufficiency','keep','ctrlkeep')]:
        diff=[]
        for i,r in enumerate(rows):
            if r['source']==r['goal']:continue
            def lead(k):
                a0=raw[k][i].tolist()
                return a0.pop(r['goal'])-max(a0)
            diff.append(lead(a)-lead(b))
        assert len(diff)==512
        assert abs(np.mean(diff)-obj['tests'][name]['diff'][0][0])<1.e-5
        e[name]=float(np.mean(diff))
    ys=np.load(train/'targets.npy').astype(float)
    errors={}
    for layer in [0,8,20]:
        file=test/f'forecast{layer}.npz'
        meta=read(file.with_suffix('.json'))
        assert sha(file)==meta['digest'] and meta['source']==sha(train/'done.json')
        assert meta['time']<=(test/'progress.log').read_text('utf8').split(' B28 ')[0].splitlines()[-1][:19]
        a,b=[unit(np.load(d/f'x{layer}.npy').astype(float)) for d in [train,test]]
        c=a.mean(0)
        active=np.linalg.norm(a-c,axis=2).max(0)>1e-5
        a,b=[unit(v-c)*active[None,:,None] for v in (a,b)]
        def avg(x,ids):
            gram=sum(x[:,i]@a[:,i].T for i in ids)/len(ids)
            return .5*(gram+gram**2)
        for key,subset in [('bag',[0,1]),('role',[0,1,2,5,6]),('order',[0,1,2,3,4])]:
            pred=ys.mean(0)+avg(b,subset)@np.linalg.solve(avg(a,subset)+np.eye(len(a))*.1,ys-ys.mean(0))
            error=abs(pred-np.load(file)[key]).max()
            errors[key+str(layer)]=float(error)
            assert error<.005,(key,error)
        del a,b
    report=dict(dev=len(dev),test=len(rows),cpu=errors,primary=e)
    print(tag,report,flush=True)
    write(B/f'{tag}_check.json',report)
if __name__=='__main__':
    for tag in sys.argv[1:] or models:audit(tag)
