from p4621_base import *
from p4621_local import g,new,ci,count
U=P/'p4622'
def main():
    check_write(U,15<<30)
    assert not (U/'seal.json').exists()
    assert sha(C/'final.json')=='52a8cff7b25424a73799106bb747ca1ab4ee548aab3535d2b81accf5dd92fd1b'
    items={**read(C/'seal.json'),**read(C/'final.json')['files']}
    for k,h in items.items():
        assert sha(ROOT/k)==h,k
        if 'model-' in k:print(time.strftime('%T'),k)
    tok=Tokenizer.from_file(str(Q/'tokenizer.json'))
    rr=[]
    for r in read(C/'q10.json'):
        tail=['Its flowers are usually: "','Its leaves are usually: "','Leaf arrangement is usually:'][r['attr']]
        text=r['text'].rsplit('\n',1)[0]+'\n'+tail;ids=tok.encode(text).ids
        assert ids[:r['end']+1]==r['ids'][:r['end']+1]
        rr.append(dict(r,text=text,ids=ids,q=11))
    write(U/'rows.json',rr)
    for p in [Path(__file__),U/'protocol.md',C/'final.json',U/'rows.json']:items[str(p.relative_to(ROOT))]=sha(p)
    write(U/'seal.json',items)
    print(max(len(r['ids'])for r in rr),g[test],new[test])
def start(fn):
    def wrap():
        d=read(s.out/'plan.json');d['code22']={p.name:sha(p)for p in U.parent.parent.glob('p4622_*.py')}
        write(s.out/'plan.json',d)
        s.cols+=read(N/'words.json')['ids'][-2:];s.init_scores()
        fn()
    engine.B=U;engine.start(wrap)
def valid(tag):
    d=U/tag
    assert sha(U/'seal.json')==read(d/'plan.json')['seal']
    for k,h in read(d/'done.json').items():assert sha(d/k)==h
    return d
def tap(x):
    X=t.empty((len(x),s.W,17408),device='cuda')
    with s.layers(19)as ls:
        for i in range(0,len(x),32):
            sl=slice(i,i+32);y,a=s.tapped(ls[0],x[sl]);X[sl]=a;x[sl]=y
    return X,x
def fwd(x,cache=False,off=10,scale=1):
    tmp={}
    with t.no_grad():
        for j in range(20,40):
            if cache and j%4==0:tmp[j]=x.cpu()
            s.fwd(x,j,36)
            if j%2:s.log('read B'+str(j),int(off+(j-19)*scale))
    return tmp
def backward(x,last,idx,lab,cache,off=32,scale=12,head=None):
    idx=t.as_tensor(idx,device='cuda',dtype=t.long)
    y=x[idx].detach().requires_grad_(True)
    raw=(s.score(y,last[idx])if head is None else head(y,last[idx])).gather(1,t.as_tensor(lab,device='cuda',dtype=t.long))
    grad=t.autograd.grad((raw[:,0]-raw[:,1]).sum(),y)[0]
    del y,raw
    sel=idx.cpu()
    for lo in [36,32,28,24,20]:
        with s.layers(lo,4)as ls:
            tmp=cache.pop(lo)
            for i in range(0,len(idx),20):
                sl=slice(i,i+20);u=tmp[sel[sl]].cuda().requires_grad_(True);v=u
                for l in ls:v=s.block(l,v)
                grad[sl].copy_(t.autograd.grad(v,u,grad[sl])[0])
                del u,v
                if i%500==0:s.log('vjp B%d %d'%(lo,i),int(off+scale*((36-lo)/4+i/len(idx))))
        del tmp
    assert t.isfinite(grad).all() and not grad[t.arange(s.W,device='cuda')>last[idx,None]].count_nonzero()
    return grad
def weight(w,X,D):
    ix=np.flatnonzero(w)
    a=D[ix]*t.as_tensor(w[ix],device='cuda',dtype=t.float32)[:,None,None]
    return a.flatten(0,1).T@X[ix//28*12+np.array(src)[ix%28//4]*4+ix%4].flatten(0,1)
def source5():
    from p4621_edit import loadData
    X,D,h=loadData()
    return X[:612].clone(),D,h[:612].clone()
if __name__=='__main__':main()
