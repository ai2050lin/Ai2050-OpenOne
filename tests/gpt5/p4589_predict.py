from p4589_pool import *
TR=D/'train1/local'
M=['pos','own','bag','add','interaction']
layers=[8,12,19]
def verify(d):
    i=jsonread(d/'index.json');p=jsonread(d.parent/'offline_plan.json')
    need(i['state']=='completed'and p['phase']==4589 and p['offline'],'phase')
    check(d.parent/'offline_plan.json',i['plan'])
    for f,h in i['files'].items():check(d/f,h)
    for f,h in p['code'].items():check(Path(__file__).with_name(f),h)
    check(D/'panel.json',p['design']['panel']);check(D/'protocol.md',p['design']['protocol'])
    return p
def valid(rr):
    return np.arange(11)<np.array([r['end']-r['start']for r in rr])[:,None]
def goals(d,rr):
    mask=valid(rr);y={}
    for l in layers:
        z=np.load(d/f'B{l}.npz')
        need(np.array_equal(mask,z['valid']),'span')
        y['V'+str(l)]=z['v'][mask].reshape(mask.sum(),1024)
        y['A'+str(l)]=np.moveaxis(z['a'],-1,1)[mask].reshape(mask.sum(),280)
    s=np.load(d/'scores.npz')
    def center(x):return x-x.mean(-1,keepdims=True)
    y['sens']=center((s['plus']-s['minus'])/.10)
    y['natural']=center(s['full'])
    return y
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)
def kernels(rr):
    z=np.load(TR/'emb.npz');mask=valid(rr)
    ids=np.array([j for r in rr for j in r['ids'][r['start']:r['end']]])
    u=np.searchsorted(z['ids'],ids)
    need(np.array_equal(z['ids'][u],ids),'vocab')
    tok=unit(z['x'][u]);grid=np.zeros((*mask.shape,tok.shape[-1]),'f4')
    grid[mask]=tok
    hist=np.zeros_like(grid)
    for j in range(1,11):hist[:,j]=grid[:,j-1]+.65*hist[:,j-1]
    h=unit(hist[mask]);bag=unit(grid.sum(1));lens=mask.sum(1);form=np.array([t['form']for t in rr])
    row,pos=np.where(mask);last=grid[np.arange(len(rr)),lens-1]
    return dict(tok=tok,h=h,bag=bag,pos=pos,row=row,form=form,lens=lens,last=last)
def sim(a,b,piece):
    def eq(x,y):return (x[:,None]==y[None]).astype('f4')
    if piece:
        i,j=a['row'],b['row'];p,q=a['pos'],b['pos']
        g=(eq(p,q)+eq(a['lens'][i]-p,b['lens'][j]-q)+eq(a['lens'][i],b['lens'][j])+eq(a['form'][i],b['form'][j]))/4
        x=a['tok']@b['tok'].T
        c=a['h']@b['h'].T+((p[:,None]==0)&(q[None,:]==0))
        bag=(a['bag']@b['bag'].T)[i[:,None],j]
    else:
        g=(eq(a['form'],b['form'])+eq(a['lens'],b['lens']))/2
        x=a['last']@b['last'].T
        c=bag=a['bag']@b['bag'].T
    return dict(pos=g,own=g+x,bag=g+bag,add=g+.75*x+.25*c,interaction=g+.5*x+.25*c+.25*x*c)
def predict():
    setup();verify(TR)
    need(not (D/'seal.json').exists() and not list(D.glob('test*')),'already sealed')
    doc=jsonread(D/'panel.json')
    need(not {v['family']for v in doc['test']}&{v['family']for v in doc['train']},'family')
    a,b0=doc['rows'];b1=b0[::2]
    need(all(x['ids'][x['start']:x['end']]==y['ids'][y['start']:y['end']] for x,y in zip(b1,b0[1::2])),'order')
    train=kernels(a);test=kernels(b1);target=goals(TR,a)
    yout={}
    for piece in [False,True]:
        tr=sim(train,train,piece);te=sim(test,train,piece)
        keys=[k for k in target if k[0].isupper()==piece]
        y=np.concatenate([target[k]for k in keys],axis=1)
        avg=y.mean(0);n=len(y);cut=np.cumsum([target[k].shape[1]for k in keys])[:-1]
        for method in M:
            inv=la.solve(tr[method]+np.eye(n,dtype='f4'),te[method].T,assume_a='pos')
            result=inv.T@(y-avg)+avg
            for k,m in zip(keys,np.split(result,cut,axis=1)):
                yout[method+'_'+k]=m
            print(clock(),piece,method,flush=True)
        if piece:
            for k in keys:
                yout['ordinal_'+k]=np.stack([target[k][train['pos']==p].mean(0) if (train['pos']==p).any()else target[k].mean(0)for p in test['pos']])
        else:
            for k in keys:yout['ordinal_'+k]=np.broadcast_to(target[k].mean(0),(len(b1),target[k].shape[1]))
    need(all(np.isfinite(y).all()for y in yout.values()),'finite')
    np.savez(D/'pred.npz',**yout)
    files=['pred.npz','prediction.md','protocol.md','screen.md','panel.json','pool.json','train1/local/index.json']
    save(D/'seal.json',dict(time=clock(),code=sha(Path(__file__)),files={k:sha(D/k)for k in files}))
    print(sha(D/'seal.json'))
if __name__=='__main__':
    with threadpool_limits(limits=4):predict()
