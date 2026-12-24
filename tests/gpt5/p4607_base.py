from p4606_train import *
V7=P/'p4607'
REF7='b2a8b70a6691fa78b2aa1941f67cdf69733a99957ae10b612668fbb7524f0259'
SS=V6/'seed1/local'
def launch7(tag,fn,**kw):
    check_write(V7,25*2**30);check(V6/'final.json',REF7)
    p=initial82(tag);old=jsonread(SS.parent/'offline_plan.json')
    need(old['snapshot']==p['snapshot']and old['choices']==p['choices'],'snapshot')
    p['code'].update(old['code'])
    p.update(phase=4607,parent=REF7,design=dict(material=sha(R/'panel.json'),panel=sha(V6/'panel.json'),protocol=sha(V7/'protocol.md'),offline=True,**kw))
    p['environment'].update(weight_change='B7 fixed, reversible shared B19 delta')
    for x in Path(__file__).parent.glob('p4607_*.py'):p['code'][x.name]=sha(x)
    b.gpu.__globals__['D']=V7;b.gpu(p,fn)
def ok7(tag):
    d=V7/tag/'local';p=jsonread(d.parent/'offline_plan.json');ix=jsonread(d/'index.json')
    need(ix['state']=='completed'and p['phase']==4607 and p['parent']==REF7 and p['offline'],'stage')
    check(d.parent/'offline_plan.json',ix['plan'])
    check(V7/'protocol.md',p['design']['protocol']);check(V6/'panel.json',p['design']['panel'])
    for k,h in ix['files'].items():check(d/k,h)
    for k,h in p['code'].items():check(Path(__file__).with_name(k),h)
    return d
def features():
    A=cuda(np.load(LD/'a0.npy',mmap_mode='c'))
    return A@A.T
def jac7(x,idx,score,group,block,log,offset,total):
    n=len(x);saved=[]
    # Stash only five group inputs, 10 gradients propagate through the same graph.
    with t.no_grad():
        for lo in range(20,40,4):
            saved.append(x.cpu())
            with group(lo,lo+4)as L:
                for h in x.split(16):
                    for l in L:h.copy_(block(l,h))
                del l,h
            del L;log('pass '+str(lo),offset+len(saved),total)
    x.requires_grad_(True);s=score(x,idx)
    D=t.empty((10,*x.shape),device='cuda')
    for j in range(10):D[j]=t.autograd.grad((s[:,j]-s[:,10]).sum(),x,retain_graph=j<9)[0]
    y=s.detach().cpu().numpy();del s,x
    for lo in reversed(range(20,40,4)):
        prev=saved.pop()
        with group(lo,lo+4)as L:
            for i in range(0,n,16):
                sl=slice(i,i+16);a=prev[sl].cuda().requires_grad_(True);h=a
                for l in L:h=block(l,h)
                for j in range(10):D[j,sl]=t.autograd.grad(h,a,D[j,sl],retain_graph=j<9)[0]
                del l,h,a
        del L,prev;log('reverse '+str(lo),offset+10-len(saved),total)
    return y,D
def gram7(K,D):
    n=D.shape[1];a=D.reshape(10,n*33,-1)
    H=t.empty((n,10,n,10),device='cuda')
    for i in range(10):
        for j in range(i+1):
            q=a[i]@a[j].T;q.mul_(K)
            H[:,i,:,j]=q.view(n,33,n,33).sum((1,3))
            if j!=i:H[:,j,:,i]=H[:,i,:,j].T
            del q
    g=H.flatten(0,1).flatten(1).cpu().numpy().astype(float)
    return (g+g.T)*.5
def fc(s,z):
    x=s.astype(float).copy();x[np.arange(len(s)),z]=-np.inf
    a=np.exp(x-x.max(1,keepdims=True));return (np.eye(11)[z]-a/a.sum(1,keepdims=True))[:,:10]
def seed(p,d):
    doc,log,ids,x,score,group,block=setup62(p,d);del x
    ix,z,_=design6()
    y,D=jac7(cuda(np.load(SS/'hs20.npy')),cuda(ix),score,group,block,log,0,12)
    H=gram7(features(),D);log('Gram',11,12)
    r=np.stack([fc(y,v)for v in [z,8-z]])
    A=np.einsum('rik,ikjl,sjl->risj',r,H.reshape(N,10,N,10),r,optimize=True).reshape(384,384)
    B=np.load(SS/'H.npy');err=float(np.linalg.norm(A-B)/np.linalg.norm(B))
    dev=float(abs(y-np.load(SS/'scores.npy')).max());print(dev,err)
    save(d/'check.json',dict(error=dev,relative=err))
    need(dev<.0005 and err<.001,'seed')
    np.save(d/'H.npy',H);np.save(d/'D.npy',D.cpu().numpy());np.save(d/'s.npy',y)
    log('done',12,12)
if __name__=='__main__':launch7(sys.argv[1],seed)
