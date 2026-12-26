from p4637_score import *
@t.no_grad()
def run(doc):
    l=read(I/'lock.json');rr=doc['rows'];tr=l['tr'];ts=l['ts'];r=[rr[i] for i in ts]
    n=np.array([o['n']for o in r]);q=Panel(r)
    test=valid('test1');A,T,V=inputs37(valid('fit1'));early=valid('early1')
    truth=[np.load(test/k,mmap_mode='c')for k in ['P.npy','D.npy','V.npy']]
    w=dev(np.load(I/'weights.npz')['x14'][ts]);proxy=dev(np.load(early/'proxy14.npy'))
    values=defaultdict(list)
    for i in range(0,len(r),32):
        a=slice(i,i+32);p,d,v=step(w[a],A,T,V,proxy[ts[a]],proxy[tr],dev(n[a]).long())
        P0,D0,V0=[dev(x[a])for x in truth]
        for j in range(4):
            g=rebuild(P0 if j&1 else p,D0 if j&2 else d).cpu().numpy()
            for b in [0,4]:values[b+j].append(deriv(g,(V0 if b else v).cpu().numpy()))
        if not i%128:s.log('eight cells '+str(i),int(10+80*i/len(r)))
    y,z=np.load(test/'y.npy').astype('d')
    effect=np.stack([np.concatenate(values[j])for j in range(8)])
    assert np.allclose(effect[0],np.load(I/'effect.npz')['PDV_x14'][ts],atol=.0002)
    np.save(s.out/'cells.npy',effect)
    mse=np.stack([q.agg(pair(u-z+y)**2) for u in effect])
    total=mse[0]-mse[7];out=dict(mse=mse.mean(1).tolist(),rows={})
    for j,key in [(1,'P'),(2,'D'),(4,'V')]:
        pairs=[k for k in range(8)if not k&j]
        changes=[mse[k]-mse[k+j]for k in pairs]
        out['rows'][key]=dict(weights=interval((2*changes[0]+changes[1]+changes[2]+2*changes[3])/6,total),contexts={str(k):interval(c,mse[0])for k,c in zip(pairs,changes)})
    assert abs(sum(o['weights'][0] for o in out['rows'].values())-1)<.00001
    write(s.out/'summary.json',out)
if __name__=='__main__':launch(run)
