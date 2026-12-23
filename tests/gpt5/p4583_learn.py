"""P4583. Shared training-only output basis, causal history and learned bilinear factors."""
from p4583_panel import *
import torch as t
import torch.nn.functional as F
import copy
W=256
kinds=['linear','add','self','fixed','cross']
def full(path):
    return t.from_numpy(un(np.load(path))).cuda()
def basis():
    h=t.from_numpy(un(references('h8'))).cuda()
    subset=t.randperm(len(h),device='cuda')[:1024]
    def sample(x):
        x=x[subset]
        return (x-x.mean(0))/x.std()
    mats=[sample(h)]
    for s in range(12):
        y=full(DEV/f's{s+1}.npy');mats.append(sample(y-h));h=y
    x=t.cat(mats)
    U=t.pca_lowrank(x,W+16,center=False,niter=2)[2][:,:W].contiguous()
    # QR in FP64 preserves the training subspace and removes CUDA thin SVD drift.
    U=t.linalg.qr(U.double(),mode='reduced').Q.float().contiguous()
    need((U.T@U-t.eye(W,device='cuda')).abs().max().item()<1e-4,'orthogonal')
    return U
def padded(x,v):
    a=x.new_zeros((*v.shape,W));a[v]=x
    return a
def training(U):
    v=t.tensor(valid(oldrows()),device='cuda')
    h=t.from_numpy(un(references('h8'))).cuda()
    x0=h.mean(0);states=[padded((h-x0)@U,v)]
    bias=[];sd=[];acc=[]
    for s in range(12):
        y=full(DEV/f's{s+1}.npy')
        d=y-h;h=y;b0=d.mean(0);bias.append(b0)
        z=(d-b0)@U
        states.append(states[-1]+padded(z,v))
        sd.append(z.std());acc.append((states[-1]-states[0])[v].std())
    return v,t.stack(states),x0,t.stack(bias),t.stack(sd)[:,None,None,None],t.stack(acc)[:,None,None,None]
class History(t.nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        def init(n,m,scale=1):
            return t.nn.Parameter(t.randn(12,n,m,device='cuda')*(scale/n**.5))
        self.direct=init(W*2,W,.035)
        self.qk=init(W,64,.35)
        self.paths=init(W,2*128,.7)
        self.mix=init(128,W,.04)
        i=t.arange(11,device='cuda')
        dist=i[:,None]-i
        self.prior=((dist-1)*np.log(.65)).masked_fill(dist<=0,-1.e4)
        self.active=(i[:,None]>0).float()
    def forward(self,state,s,ablate=False):
        x=F.layer_norm(state,(W,))
        def dot(a,p):
            z=t.bmm(a.flatten(1,2),p[s])
            return z.view(*a.shape[:-1],-1)
        w=self.prior
        if self.kind!='fixed' and not ablate:
            q,k=dot(x,self.qk).chunk(2,-1)
            w=w+q@k.transpose(-2,-1)/32**.5
        c=(w.softmax(-1)@x)*self.active
        y=dot(t.cat([x,c],-1),self.direct)
        if self.kind=='linear':return y
        g=dot(x,self.paths)[:,:,:,:128]
        z=dot(x if self.kind=='self' else c,self.paths)[:,:,:,128:]
        act=F.silu(g)+F.silu(z) if self.kind=='add' else F.silu(g)*z
        return y+dot(act,self.mix)
def rollout(net,x,sd,ablate=False):
    ds=[];seq=[]
    for i in range(12):
        a=net(x,slice(i,i+1),ablate)
        x=x+a*sd[i];ds.append(a);seq.append(x)
    return t.cat(ds),t.cat(seq)
def fit(p,d):
    t1,_,log=b.entry(d)
    t.manual_seed(4583)
    U=basis()
    v,x,x0,bias,sd,acc=training(U)
    t.save(dict(U=U,x0=x0,bias=bias,sd=sd,acc=acc),d/'basis.pt')
    log('basis',1,121)
    t.set_float32_matmul_precision('high')
    it=0
    for kind in kinds:
        t.manual_seed(4583)
        net=History(kind)
        for phase in ['warm','teacher','joint']:
            if phase=='warm':teacher=None
            else:net.load_state_dict(teacher)
            opt=t.optim.AdamW(net.parameters(),lr=.002 if phase=='warm' else .0008,fused=True)
            for epoch in range(8):
                rng=t.Generator(device='cuda').manual_seed(4583+epoch+8*(phase!='warm'))
                costs=[]
                for ids in t.randperm(len(v),device='cuda',generator=rng).split(192):
                    a=x[:,ids]
                    mask=v[ids][None,:,:,None]
                    target=a.diff(dim=0)/sd
                    opt.zero_grad(set_to_none=True)
                    if phase=='joint':
                        delta,seq=rollout(net,a[:1],sd)
                        err=(delta-target).square()+((seq-a[1:])/acc).square()
                    else:
                        err=(net(a[:-1],slice(None))-target).square()
                    loss=(err*mask).sum()/(mask.sum()*12*W)
                    loss.backward();t.nn.utils.clip_grad_norm_(net.parameters(),2.)
                    opt.step();costs.append(loss.detach())
                loss=t.stack(costs).mean().item()
                need(np.isfinite(loss),'loss')
                it+=1
                if it%4==0:log(f'{kind} {phase} loss={loss:.6f}',it+1,121)
            if phase=='warm':teacher=copy.deepcopy(net.state_dict())
            else:t.save(net.state_dict(),d/f'{kind}_{phase}.pt')
    save(d/'settings.json',dict(seed=4583,batch=192,projection=W,torch=t.__version__,TF32='high',ntrain=len(v)))
if __name__=='__main__':
    p=initial82(sys.argv[-1]);p.update(phase=4583,parent=PRE82)
    check(R82/'final.json',PRE82)
    for f,h in jsonread(R82/'final.json')['files'].items():check(ROOT/f,h)
    p['design']=dict(protocol=sha(R83/'protocol.md'),scope='CUDA serial <1h; train P4580 only. No evaluation data in training.')
    for z in Path(__file__).parent.glob('p458[23]_*.py'):p['code'][z.name]=sha(z)
    b.gpu.__globals__['D']=R83;b.gpu(p,fit)
