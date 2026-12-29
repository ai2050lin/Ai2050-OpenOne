"""Check manifests, immutable ordering, frozen regression by joint normal equations and colour contrasts via 55 margins."""
from p4706_score import *
def verify(tag):
    root=R/tag[0];doc=read(R/f'{tag}.json')
    assert doc==build(tag,read(R/'groups.json'))
    assert doc['model']==describe(tag)
    for f in ['done.json','forecast.json']:
        for key,d in read(root/f).items():assert sha(root/key)==d
    assert read(root/'plan.json')['seal']==sha(R/'seal.json')
    times=[(root/f).stat().st_mtime_ns for f in ['../seal.json','plan.json','g0.npy','g8.npy','g14.npy','pred.npz','forecast.json','test.npz','cal.npy','tri0.npz','tri1.npz','tri2.npz','audit.json','done.json']]
    assert sorted(times)==times
    assert (R/'extra.json').stat().st_mtime_ns<times[1]
    assert (R/'identity_lock.json').stat().st_mtime_ns<times[7]
    if tag!='qwen':assert (R/'diag_code.json').stat().st_mtime_ns<times[1]
    tol=max(read(root/'audit.json').values())
    assert tol<.005
    diffs={}
    def close(name,a,b):
        err=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
        assert err<.0001,(tag,name,err)
        diffs[name]=err
    scores=read(R/f'{tag}_stats.json')
    z=dict(np.load(root/'test.npz'))
    tr=z['trace'].astype(float)
    assert tr.shape==(describe(tag)['blocks']-14,512,6)
    assert (tr[:,:,1]>0).all()
    close('equal',tr[:,:,2]/tr[:,:,1],1)
    close('sharedMin',tr[:,:,1],np.minimum(tr[:,:,0],tr[:,np.arange(512)^2,0]))
    close('base',z['natural'],z['base'])
    def pairs(v):
        i,j=np.triu_indices(11,1)
        return v[...,i]-v[...,j]
    def contrast(a,b):
        diff=a.astype(float)-b
        return (diff[...,None]-diff[...,None,:]).sum(-1)/11
    d=contrast(z['goal'],z['base'])
    j=contrast(z['Sp'],z['Sm'])*5
    coef=np.sum(pairs(d)*pairs(j),1)/np.sum(pairs(d)**2,1)
    rr=j-coef[:,None]*d
    check=targets(z)
    close('a',coef,check['a'].flatten());close('r',rr,check['r']);close('perp',(pairs(rr)*pairs(d)).sum(1),0)
    # Row ordered paired block: A own, A cross, B cross, B own.
    idx=np.where((np.arange(512)&2)==0)[0]
    vals=[pairs(contrast(z[key+'p'],z[key+'m']))*5 for key in 'AB']
    m=np.stack([vals[0][idx],vals[1][idx],vals[1][idx^2],vals[0][idx^2]]).reshape(2,2,-1)
    common=m.mean((0,1));rec=m.mean(1)-common;inp=m.mean(0)-common
    extra=m-common-rec[:,None,:]-inp[None,:,:]
    en=np.array([np.sum(common**2),np.sum(rec**2)/2,np.sum(inp**2)/2,np.sum(extra**2)/4])
    close('parseval',en.sum(),np.sum(m**2)/4)
    close('summary',en/en.sum(),list(scores['cross']['total'][k][0]for k in ['common','receiver','input','joint']))
    close('gap',(en[1]-en[2])/en[1:].sum(),scores['cross']['gap'][0])
    pr=dict(np.load(root/'pred.npz'))
    oldz=dict(np.load(prev05/tag[0]/'train.npz'))
    d0=contrast(oldz['goal'],oldz['base'])
    j0=contrast(oldz['Sp1'],oldz['Sm1'])*5
    # Match archived training end point rounding before computing target.
    train=terms(response(oldz))
    close('oldJ',j0,train[:,-11:]);close('oldD',d0,train[:,:11])
    allrows=doc['train']+doc['rows']
    assert not set(tuple(v['ids'][v[j]:v[j]+2])for v in doc['train']for j in ['lo','reflo']) & set(tuple(v['ids'][v[j]:v[j]+2])for v in doc['rows']for j in ['lo','reflo'])
    lookup={f:train[[i for i,x in enumerate(doc['train'])if x['frame']==f]].mean(0)for f in frames}
    template=np.stack([lookup[r['frame']]for r in allrows])
    close('template',template[512:],pr['frame'])
    sign=np.array([1 if v['chosen']else -1 for v in allrows])
    signs=np.outer(sign[:512],sign)
    for k in [0,8,14]:
        gram=np.load(root/f'g{k}.npy').astype(float)
        close('sym'+str(k),gram[:,:,:512],gram[:,:,:512].transpose(0,2,1))
        n=gram[:4].sum(0)/4
        m=gram[5:13].sum(0)/8
        g=(n+gram[4]+m)/3
        paired=m[::2,::2]+m[1::2,1::2]-m[::2,1::2]-m[1::2,::2]
        pair=np.kron(paired,np.array([[1.,-1.],[-1.,1.]]))
        def scale(x):return x/max(1e-5,np.trace(x)/512)
        c=gram[11:13].sum(0)/2
        h=signs*(scale(n)+scale(c)+.25*scale(c*g))+.25*(scale(g)+scale(g*g))+.5*scale(pair)
        for code,x in [('h',h),('base',g+g*g+scale(pair))]:
            lhs=np.ones((513,513));lhs[0,0]=0;lhs[1:,1:]=x[:,:512]+.05*np.eye(512)
            rhs=np.vstack([np.zeros((1,47)),train-template[:512]])
            fit=np.linalg.solve(lhs,rhs)
            test=template[512:]+fit[0]+x[:,512:].T@fit[1:]
            close(code+str(k),test,pr[code+str(k)])
    # Spot check every main forecast score.
    for code,v in predict(pr).items():
        if code=='mean':continue
        for l in ['J','u','a','r','d','b','g','rebuild']:
            name='J'if l=='rebuild'else l
            y=check[name]
            pred=v[name]if code=='frame'else v[l]
            ratio=1-np.sum((pred-y)**2)/np.sum((split(pr['mean'])[name]-y)**2)
            close(code+l,ratio,scores['pred'][l]['R'][code][0])
    cal=np.load(root/'cal.npy').argmax(1).reshape(32,3)
    for f in range(3):
        rows=[r for r in doc['three'] if r['fam']==f]
        z=dict(np.load(root/f'tri{f}.npz'))
        close('base'+str(f)+'tri',z['natural'],z['base'])
        for mode,key in enumerate(modes):
            vals=[];hits=[]
            for i,row in enumerate(rows):
                if row['mode']!=mode:continue
                assert row['slot']==i%3
                c=cal[row['g'],row['order']]
                if c.max()!=c.min():
                    match=c==z['natural'][i].argmax()
                    hits.append(1.5*float(match[i%3])-.5*match.sum())
                vals.append(np.dot(pairs(z['V'][i].astype(float)-z['inv'][i]),pairs(z['goal'][i].astype(float)-z['back'][i]))/11)
            stats=scores['tri'][f][key]
            assert len(hits)==stats['n'] and len(vals)==288
            close(key+'B'+str(f),np.mean(hits),stats['behavior'][0])
            close(key+'C'+str(f),np.mean(vals),stats['C'][0])
    print(tag,'recomputed',len(diffs),'max',max(diffs.values()),'replay',tol)
    return dict(replay=tol,count=len(diffs),errors=diffs)
if __name__=='__main__':
    for x in ['seal','extra','identity_lock','diag_lock','diag_code']:old.verify(R/f'{x}.json')
    res={tag:verify(tag)for tag in sys.argv[1:]or MODELS}
    if len(res)==3:
        if (R/'audit.json').exists():assert res==read(R/'audit.json')
        else:write(R/'audit.json',res)
    if (R/'final.json').exists():old.verify(R/'final.json')
