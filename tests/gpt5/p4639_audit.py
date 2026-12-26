"""Independent indexing, score and trajectory checks on the local run."""
from p4639_base import *
def main():
    check_write(M,1<<26)
    for k in ['early1','fit1','hold1','probe1','step1','step2','step3','reload1']:
        u=valid39(k);p=read(u/'plan.json')
        assert p['seal']==sha(M/'seal.json')
        for j,h in p['scripts'].items():assert sha(M.parent.parent/j)==h,j
    for v,k in [('lock','hold1'),('pathlock','step1')]:
        a=read(M/(v+'.json'));assert a['time']<read(M/k/'plan.json')['start']
        for j,h in a['files'].items():assert sha(ROOT/j)==h,j
    r=read(M/'design.json')['rows'];y=np.load(M/'matrix.npy')
    for j,v in enumerate(r):
        assert v['q']==j%2 and v['form']==(j//2)%2 and v['id']==r[4*(j//4)]['id']
    for k in ['fit1','hold1']:
        ix=read(M/k/'audit.json')['ix']
        assert np.array_equal(y.reshape(len(r),2,11)[ix].transpose(1,0,2),np.load(M/k/'y.npy'))
    ids=np.array([i for i,o in enumerate(r) if not o['train'] and o['q']==1])
    g=np.array([r[i]['group']for i in ids]);target=y.reshape(len(r),2,11)[ids]
    s0=read(M/'summary.json')['D'];a,b=np.triu_indices(11,1)
    for k,v in np.load(M/'pred.npz').items():
        p=v[ids].cumsum(1)
        er=p-target;er[:,1]-=er[:,0]
        e=((er[:,:,a]-er[:,:,b])**2).mean(2)
        rms=np.sqrt(np.mean([e[g==q].mean(0)for q in sorted(set(g))],axis=0))
        s1=s0['model'][k]
        assert np.allclose(rms,s1['rms'])
        old,z=target.argmax(-1).T;u,w=p.argmax(-1).T
        assert sum((u==old)&(w==z)&(old!=z))==s1['both']
        assert sum((u!=w)&(old==z))==s1['fp']
    g0=read(M/'guard.json');vals=np.load(M/'reload1/scores.npy')
    ans=vals[:,:,:,:11].argmax(-1);ans[:,:,32:36]=vals[:,:,32:36,11:13].argmax(-1)
    for j,k in enumerate(read(M/'reload1/audit.json')['arms']):
        for q in [5,7]:
            flags=[];affected=0
            for i,c in enumerate(g0['cases']):
                m=ans[i,j];nat=ans[i,0];p=4*q
                assert m.tolist()==c['classes'][k]and c['ok'+str(q)]==bool((nat[:p]==c['gold']).all())
                guard=[h for h in range(38)if h>=28 or (h<p and h%4 in (2,3))]
                if c['ok'+str(q)]:affected+=int(sum(m[guard]!=nat[guard]))
                flags.append(c['ok'+str(q)] and np.all(m[guard]==nat[guard]) and np.all(m[:p].reshape(q,4)[:,:2]==1))
            z=g0[str(q)]['arms'][k]['eligible']
            assert sum(z['damage'])==affected and sum(x and y1 for x,y1 in zip(flags[::2],flags[1::2]))==z['both']
    t0=np.load(M/'probe1/tape.npz')
    scores=np.stack([t0['q'],*[np.load(M/('step'+str(j))/'step.npz')['y'] for j in [1,2,3]]])
    changed=(scores[:,: ,4:].argmax(-1)!=t0['old'][:,4:].argmax(-1)).any(2)
    times=[next((j+1 for j in range(4)if changed[j,i]),5)for i in range(42)]
    assert times==read(M/'drift.json')['first']
    # Vachellia example, no imputation from labels
    k=next(i for i,v in enumerate(r)if v['name']=='Vachellia vernicosa')
    a=y[k//4];b=np.load(M/'pred.npz')['joint'][k:k+4].reshape(a.shape).cumsum(2)
    assert a.argmax(-1).ravel().tolist()==[10]*7+[9] and (b.argmax(-1)==9).all()
    write(M/'audit.json',dict(checked=True,example=[r[k]['name'],r[k+2]['name']],obs=(a[...,10]-a[...,9]).tolist(),pred=(b[...,10]-b[...,9]).tolist(),peak=int(max(int(line.split('peak=')[1].split()[0])for path in M.glob('*/progress.log')for line in path.read_text().splitlines()))))
    print('passed')
if __name__=='__main__':main()
