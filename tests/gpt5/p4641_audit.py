"""Independent indexing, score and trajectory checks on the local run."""
from p4641_base import *
def main():
    check_write(Z,1<<26)
    for k in ['opposite1','fit1','hold1','probe1','step1','step2','step3','reload1']:
        u=valid41(k);p=read(u/'plan.json')
        assert p['seal']==sha(Z/'seal.json')
        for j,h in p['scripts'].items():assert sha(Z.parent.parent/j)==h,j
    for v,k in [('lock','hold1'),('pathlock','step1'),('external','opposite1')]:
        a=read(Z/(v+'.json'));assert a['time']<read(Z/k/'plan.json')['start']
        for j,h in a['files'].items():assert sha(ROOT/j)==h,j
    r=read(M/'design.json')['rows'];y=np.load(M/'matrix.npy')
    for j,v in enumerate(r):
        assert v['q']==j%2 and v['form']==(j//2)%2 and v['id']==r[4*(j//4)]['id']
    for k in ['fit1','hold1']:
        ix=read(M/k/'audit.json')['ix']
        assert np.array_equal(y.reshape(len(r),2,11)[ix].transpose(1,0,2),np.load(M/k/'y.npy'))
    ix=read(Z/'hold1/audit.json')['ix'];ids=ix[1::2]
    assert ids==read(Z/'opposite1/audit.json')['ix']
    a,b=np.triu_indices(11,1);g=np.array([r[i]['group']for i in ids])
    base,whole=y.reshape(-1,2,11)[ids].astype(float).transpose(1,0,2)
    rep,last,rest=np.load(Z/'hold1/y.npy')[:,1::2].astype(float)
    actual=np.stack([base,whole-base,last-rep,rest-rep],1)
    s0=read(Z/'summary.json')['D']
    for k,p in np.load(Z/'forecast.npz').items():
        if k.endswith('_sci'):continue
        s1=s0['models'][k];er=p[ids]-actual
        e=((er[:,:,a]-er[:,:,b])**2).mean(2)
        assert np.allclose(np.sqrt(np.mean([e[g==q].mean(0)for q in sorted(set(g))],axis=0)),s1['rms'])
        for i in [1,2,3]:
            old=base.argmax(1);new=(base+actual[:,i]).argmax(1)
            l=p[ids,0].argmax(1);h=(p[ids,0]+p[ids,i]).argmax(1)
            assert int(sum((old!=new)&(l==old)&(h==new)))==s1['both'][i-1]
    hit=np.load(Z/'opposite1/y.npy').argmax(2)
    for k,p in np.load(Z/'external.npz').items():
        c=read(Z/'exscore.json')['models'][k]
        l,h=p[:,0].argmax(1),p[:,1:].argmax(2).T
        assert ((hit[1:]!=hit[0])&(hit[1:]==h)&(l==hit[0])).sum(1).tolist()==c['both']
        assert ((hit[1:]==hit[0])&(l!=h)).sum(1).tolist()==c['fp']
    assert abs(np.load(Z/'external.npz')['local'][:,1]-np.load(Z/'external.npz')['local'][:,0]-np.load(Z/'sign.npz')['local']).max()<1.e-8
    g0=read(Z/'guard.json');vals=np.load(Z/'reload1/scores.npy')
    ans=vals[:,:,:,:11].argmax(-1);ans[:,:,32:36]=vals[:,:,32:36,11:13].argmax(-1)
    for j,k in enumerate(read(Z/'reload1/audit.json')['arms']):
        for q in [5,7]:
            flags=[];affected=0
            for i,c in enumerate(g0['cases']):
                m=ans[i,j];nat=ans[i,0];p=4*q
                assert m.tolist()==c['classes'][k]and c['ok'+str(q)]==bool((nat[:p]==c['gold']).all())
                guard=[h for h in range(38)if h>=28 or (h<p and h%4 in (2,3))]
                if c['ok'+str(q)]:affected+=int(sum(m[guard]!=nat[guard]))
                flags.append(c['ok'+str(q)] and np.all(m[guard]==nat[guard]) and np.all(m[:p].reshape(q,4)[:,:2]==5))
            z=g0[str(q)]['arms'][k]['eligible']
            assert sum(z['damage'])==affected and sum(x and y1 for x,y1 in zip(flags[::2],flags[1::2]))==z['both']
    t0=np.load(Z/'probe1/tape.npz')
    scores=np.stack([t0['q'],*[np.load(Z/('step'+str(j))/'step.npz')['y'] for j in [1,2,3]]])
    changed=(scores[:,: ,4:].argmax(-1)!=t0['old'][:,4:].argmax(-1)).any(2)
    times=[next((j+1 for j in range(4)if changed[j,i]),5)for i in range(42)]
    assert times==read(Z/'drift.json')['first']
    U=np.load(Z/'probe1/adapters.npz')['U'];norm=np.array(read(Z/'probe1/info.json')['norm'])
    assert not U[:,:5,44:88].any() and abs(norm[:,[1,2,5]]-norm[:,:1]).max()<.0002
    assert (U[:,4]==t0['direction']).all()
    # Check actual gradients of the orange-minus-gold score against the direction and form-specific input.
    X=np.load(L/'update1/adapters.npz')['X'].astype(float)
    for j in [1,2,3]:
        z=np.load(Z/('step'+str(j))/'step.npz');a=z['v']
        for i,c in enumerate(g0['cases']):
            v=a[i,:,5]-(a[i,:,c['gold']-(c['gold']>9)]if c['gold']!=9 else 0)
            w=X[i]@(X[i].T@U[i,4].astype(float))
            assert abs(v-(z['b'][i]*w.reshape(8,22,-1)).sum((1,2))).max()<.0001
    logs=[line for path in Z.glob('*/progress.log')for line in path.read_text().splitlines()]
    write(Z/'audit.json',dict(checked=True,peak=max(int(line.split('peak=')[1].split()[0])for line in logs),shared=max(float(line.split('shared=')[1].split()[0])for line in logs),stages=len(list(Z.glob('*/done.json')))))
    print('passed')
if __name__=='__main__':main()
