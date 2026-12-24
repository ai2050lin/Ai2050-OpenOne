"""P4599. Paired, causal intervention in B8..13 and original suffix readout."""
from p4599_setup import *
import psutil
arms=[f'f{k}'for k in range(16)]+['past','read','both','restoreName','restoreQ','avgName','avgQ','avgBoth','zero','local','fixed','dynamic','shuffled','direct','wrong']
def sealed():
    guard99()
    for k,v in jsonread(D/'seal.json')['inputs'].items():check(ROOT/k,v)
    need(jsonread(D/'panel.json')['rows']==material(),'material')
def launch(tag):
    sealed();p=initial82(tag);ref=jsonread(D98/'test1/offline_plan.json')
    need(p['snapshot']==ref['snapshot']and p['choices']==ref['choices'],'model')
    p.update(phase=4599,parent=prior99,seed=4599,code=ref['code'].copy())
    for name in ['p4597_score','p4598_score','p4599_gpu','p4599_setup']:
        p['code'][name+'.py']=sha(Path(__file__).with_name(name+'.py'))
    p['design']=dict(seal=sha(D/'seal.json'),arms=arms,precision='FP32',offline=True)
    b.gpu.__globals__['D']=D;b.gpu(p,run)
def valid99(tag):
    sealed()
    dr=D/tag/'local';p=jsonread(dr.parent/'offline_plan.json');z=jsonread(dr/'index.json')
    need(p['parent']==prior99 and p['phase']==4599 and p['offline'] and z['state']=='completed'and p['snapshot']==ix['snapshot'],'stage')
    need(jsonread(D/'seal.json')['time']<z['start']and p['design']['arms']==arms,'order')
    check(dr.parent/'offline_plan.json',z['plan']);check(D/'seal.json',p['design']['seal'])
    for k,v in p['code'].items():check(Path(__file__).with_name(k),v)
    for k,v in z['files'].items():check(dr/k,v)
    return dr
def swap(x):
    return x.view(len(x)//2,2,*x.shape[1:]).flip(1).flatten(0,1)
def avg(x):return .5*(x+swap(x))
class Run99(Model96):
    def __init__(self,p,d):
        _,old,self.log=b.entry(d);self.rows=rr=material()
        self.n=n=len(rr);self.W=W=max(len(z['ids'])for z in rr)
        self.end=ten98([v['end']for v in rr]);self.I=t.arange(n,device='cuda')
        self.pos=t.arange(W,device='cuda')[None]
        self.name=(self.pos>=5)&(self.pos<self.end[:,None])
        self.at=self.end[:,None]+t.arange(7,device='cuda')
        self.question=(self.pos>=self.end[:,None])&(self.pos<self.end[:,None]+7)
        self.valid=self.name|self.question
        self.net=net=old.Stream(p['snapshot']);net.net.requires_grad_(False)
        net.net.model.norm.float();self.hues=p['choices']
        self.colors=net.net.lm_head.weight[ten98(sum(self.hues,[]))].float().contiguous()
        net.net.lm_head.to_empty(device='meta')
        ids=ten98([v['ids']+[0]*(W-len(v['ids']))for v in rr])
        self.x=net.net.model.embed_tokens(ids).float()
        net.net.model.embed_tokens.to_empty(device='meta')
        self.angle=net.rope(self.x[:1],self.pos)
        self.mask=t.ones((W,W),dtype=t.bool,device='cuda').tril()
        self.prior=self.pos[:,None,:]<self.pos[:,:,None]
    def mixed(self,L,x,k,sl):
        q,a,v=self.qkv(L,x,self.angle)
        v=v.repeat_interleave(5,1);a=a.repeat_interleave(5,1)
        prob=((q@a.transpose(-1,-2))*q.size(-1)**-.5).masked_fill_(~self.mask,-t.inf).softmax(-1)
        if k<16:
            if not k&1:prob=avg(prob)
            if not k&2:v=avg(v)
            y=prob@v
        else:
            dest=self.name[sl] if k==16 else self.question[sl] if k==17 else self.valid[sl]
            subset=(self.prior & dest[:,:,None] & self.name[sl,None,:])[:,None]
            partial=(prob*subset)@v
            y=prob@v+.5*(swap(partial)-partial)
        h=x+L.self_attn.o_proj(y.transpose(1,2).reshape_as(x))
        u=L.post_attention_layernorm(h)
        gate=L.mlp.act_fn(L.mlp.gate_proj(u))
        up=L.mlp.up_proj(u)
        if k<16 and not k&4:gate=avg(gate)
        if k<16 and not k&8:up=avg(up)
        return h+L.mlp.down_proj(gate*up)
    def join(self,x,base,z,arm):
        if arm=='restoreName':return t.where(self.name[:,:,None],x,z)
        if arm=='restoreQ':return t.where(self.question[:,:,None],x,z)
        if arm=='wrong':return t.where(self.name[:,:,None],swap(x),x)
        if arm=='zero':return t.where(self.valid[:,:,None],base,x)
        delta=x-base;common=avg(delta)
        if arm in ['avgName','avgQ','avgBoth']:
            mask={'avgName':self.name,'avgQ':self.question,'avgBoth':self.valid}[arm]
            return t.where(mask[:,:,None],base+common,x)
        pred=ten98(np.load(D/(('dynamic' if arm=='direct'else arm)+'.npy')))
        ans=x.clone();v=t.zeros_like(base);v[self.name]=pred
        shift=v if arm=='direct'else common+.5*(v-swap(v))
        ans[self.name]=(base+shift)[self.name]
        return ans
    def capture99(self,d,l):
        np.save(d/f'n{l}.npy',cpu(self.x[self.name]))
        np.save(d/f'q{l}.npy',cpu(self.x[self.question]))
@t.inference_mode()
def run(p,d):
    r=Run99(p,d);x=r.x
    r.log('loaded',1,42);t.cuda.empty_cache()
    n=r.n;front=10
    need(psutil.virtual_memory().available>9*2**30,'host staging')
    ref=origin(r.rows);checks={};results={};record=[]
    def validate(name,error):
        checks[name]=float(error);print(name,checks[name],flush=True)
        need(checks[name]<.0005,'calibration '+name)
    def get(k):
        return first[k] if k<front else host[k-front].to('cuda')
    def put(k,u):
        if k<front:first[k].copy_(u)
        else:host[k-front].copy_(u)
    for l in range(40):
        if l in [8,14]:
            r.capture99(d,l)
            A=raw(D98/'test1/local',l)
            validate('prior'+str(l),abs(cpu(x[r.name])-A[ref]).max())
        if l==8:
            base=x.clone()
            first=t.empty((front,*x.shape),device='cuda')
            host=t.empty((len(arms)-front,*x.shape),device='cpu')
            for k in range(19):put(k,base)
        if l==14:
            z=get(0)
            validate('noDiff',abs(((z-base)-swap(z-base))[r.valid]).max())
            validate('open',abs((get(15)-x)[r.valid]).max())
            for k in range(19,len(arms)):put(k,r.join(x,base,z,arms[k]))
            del z
            t.cuda.empty_cache()
        with r.net.block(l)as L:
            L.float().requires_grad_(False)
            r.step(L,x)
            if 8<=l<14:
                rec=[]
                for k in range(19):
                    u=get(k)
                    for i in range(0,n,24):
                        sl=slice(i,min(n,i+24))
                        u[sl]=r.mixed(L,u[sl],k,sl)
                    if k>=front:put(k,u)
                    # Mean and signed difference of the cumulative added state.
                    dx=u-base;true=x-base
                    masks=[r.name,r.question]
                    vals=[]
                    for y in [avg(dx)-avg(true),.5*(dx-swap(dx)-true+swap(true)),.5*(dx-swap(dx))]:
                        err=y.square().mean(-1)
                        vals.append(t.stack([(err*mask).sum(1)/mask.sum(1)for mask in masks],-1))
                    rec.append(t.stack(vals,1))
                    del u,dx,true,y
                record.append(cpu(t.stack(rec)))
                if l==13:
                    np.save(d/'trace.npy',np.stack(record))
            if l>=14:
                r.step(L,first.flatten(0,1))
                scores=[]
                capture=l in [19,25,31,39]
                if capture:scores.append(t.stack([r.scores(r.lens(v,r.I))for v in first]))
                for k in range(front,len(arms)):
                    u=get(k);r.step(L,u)
                    if capture:scores.append(r.scores(r.lens(u,r.I))[None])
                    if l!=39:put(k,u)
                    del u
                if capture:
                    y=cpu(cat(scores));true=cpu(r.scores(r.lens(x,r.I)))
                    validate('self'+str(l+1),abs(y[15]-true).max())
                    need(np.isfinite(y).all(),'finite')
                    results['y'+str(l+1)]=y.reshape(len(arms),n//2,2,11)
                    results['nat'+str(l+1)]=true.reshape(n//2,2,11)
                    np.savez(d/'readout.npz',**results,arms=arms)
        r.log('B'+str(l),l+2,42)
    save(d/'checks.json',checks);r.log('done',42,42)
if __name__=='__main__':launch(sys.argv[-1])
