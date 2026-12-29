from p4752_panel import *
import json
def audit(k):
    d=R/k;rows=read(R/'rows.json');doc=read(R/(k+'.json'));N=len(rows)
    assert read(d/'plan.json')['seal']==sha(R/'seal.json')
    for name,h in read(d/'done.json').items():assert sha(d/name)==h
    assert sha(d/'units.npz')==read(d/'group.json')['hash']
    tok=Tokenizer.from_file(str(MODELS[k]/'tokenizer.json'))
    assert all(tok.encode(r['text']).ids==t['ids'] for r,t in zip(rows,doc['rows']))
    assert len(doc['rows'])==N==5553
    U=np.load(d/'units.npz');D=doc['model']['blocks'];tr=U['fit']
    assert tr.sum()==1152 and all(not tr[i]or r['f']==0 and r['split']=='fit' for i,r in enumerate(rows))
    assert not set(U['ids'].ravel())&set(U['active'].ravel())
    assert all(len(set(a))==32 for a in np.vstack([U['ids'],U['active']]))
    assert all(set(a)==set(b)for a,b in zip(U['ids'],np.argsort(-U['scores'])[:,:32]))
    a=np.load(d/'route.npy',mmap_mode='r');assert a.shape==(D,N,doc['model']['heads'],8)
    assert np.isfinite(a).all()and a[...,:3].min()>=0 and a[...,:3].sum(-1).max()<1.0001
    assert ((a[...,6:8]**2)<=(a[...,3:5]*a[...,5:6])**2*1.0001+.0001).all()
    err=[]
    for j in read(d/'audit.json')['points']:
        x=np.load(d/f'h{j}.npy',mmap_mode='r')
        assert x.shape==(3,N,doc['model']['width'])and np.isfinite(x).all()
        err.append(max([float(np.max(abs(x[0,:4096:4]-x[0,i:4096:4])))for i in [1,2,3]]+[float(np.max(abs(x[0,4096:4608:4]-x[0,4097:4608:4])))]))
    assert max(err)<.001,err
    res=read(R/(k+'_scores.json'));ev=np.load(d/'output.npz')
    assert all(np.isfinite(ev[x]).all() for x in ev.files)
    s=np.zeros((4,9));ct=np.zeros(4)
    with (R/(k+'_cases.jsonl')).open(encoding='utf8')as handle:
        for i,line in enumerate(handle):
            r=rows[i];case=json.loads(line);assert case['prompt']==r['text']
            if r['split']=='hold'and r['f']==1 and r['task']<4:
                ct[r['task']]+=1;s[r['task']]+=ev['kl'][:,i]
            if r['candidates']:
                assert case['winner'][0]==r['candidates'][ev['logits'][0,i,[doc['words'].index(t) for t in r['candidates']]].argmax()]
    assert i==N-1 and (ct==256).all()
    np.testing.assert_allclose(s/256,res['hold1']['matrix'],atol=1e-9)
    for j in (0,1):
        m=[]
        for i in range(4096,4608,8):
            idx=i+4+j*2
            if rows[idx]['split']!='hold':continue
            l,h=[doc['words'].index(w) for w in rows[idx]['candidates']]
            y=ev['logits'][:,idx:idx+2].astype(float)
            m.append([y[:,0,l]-y[:,0,h],y[:,1,h]-y[:,1,l]])
        assert len(m)==32
        np.testing.assert_allclose(np.mean(m,axis=(0,1)),res['sense'][str(j)]['margins'])
    return dict(noFuture=max(err),peak=read(d/'audit.json')['peak'],margins=int(len(m)),topRestored=int((ev['tokens'][0,:,0]==ev['tokens'][-1,:,0]).sum()))
if __name__=='__main__':
    for name,h in read(R/'seal.json').items():assert sha(ROOT/name)==h
    vals={k:audit(k)for k in sys.argv[1:]or MODELS}
    print(vals)
    if len(vals)==3:write(R/'audit.json',vals)
