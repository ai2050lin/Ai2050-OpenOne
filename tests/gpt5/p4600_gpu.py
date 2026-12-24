"""Local frozen recurrence test. No fitted or held future state in free branches."""
from p4600_panel import *
from p4599_law import mid,half
import psutil
modes=[31,19,30,29,28,15,0,63]
branches=[(s,k) for s in (0,8) for k in modes+([95,223] if not s else [])]
labels60=['natural','single','base0','base8']+[f's{s}m{k}'for s,k in branches]
def inputs60():
    return [dict(ids=a['inputs'][j],end=5+len(a['token']))for u in jsonread(D/'panel.json')['panel']for j in range(2)for w in u['refs']for a in [u['target'],w]]
def seal60():
    guard();seal=jsonread(D/'seal.json')
    check(D/'panel.json',seal['panel']);check(D/'protocol.md',seal['protocol'])
    check(Path(__file__).with_name('p4600_panel.py'),seal['code'])
    need(seal['parent']==parent,'identity')
def launch60(tag):
    seal60()
    p=initial82(tag);q=jsonread(D99/'factor1/offline_plan.json')
    need(p['snapshot']==q['snapshot'] and p['choices']==q['choices'],'model')
    p.update(phase=4600,parent=parent,seed=4600,code=q['code'].copy(),design=dict(seal=sha(D/'seal.json'),arms=labels60,precision='FP32',offline=True))
    for k in ['p4600_panel.py','p4600_gpu.py']:p['code'][k]=sha(Path(__file__).with_name(k))
    b.gpu.__globals__['D']=D;b.gpu(p,run60)
class Field60(Model96):
    def __init__(self,p,d):
        _,old,self.log=b.entry(d);self.rows=rr=inputs60()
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

def advance(r,L,C,D0,mode):
    a=L.self_attn;m=L.mlp
    fix=bool(mode&1)
    def norm(c,d,layer,correct):
        if mode&128:
            a,b=layer(c+d),layer(c-d)
            return .5*(a+b),.5*(a-b)
        return rms(c,d,layer,correct)
    c,d=norm(C,D0,L.input_layernorm,fix)
    def proj(W,n):
        return tuple(W(x).view(len(x),r.W,n,128).transpose(1,2)for x in [c,d])
    Q,dQ=norm(*proj(a.q_proj,40),a.q_norm,bool(mode&2))
    K,dK=norm(*proj(a.k_proj,8),a.k_norm,bool(mode&2))
    Q,K=r.net.rotate(Q,K,*r.angle);dQ,dK=r.net.rotate(dQ,dK,*r.angle)
    V,dV=proj(a.v_proj,8)
    K,dK,V,dV=[z.repeat_interleave(5,1)for z in (K,dK,V,dV)]
    def product(x,y):return (x@y.transpose(-1,-2))*(128**-.5)
    logits=product(Q,K)
    if mode&4:logits+=product(dQ,dK)
    P0=logits.masked_fill_(~r.mask,-t.inf).softmax(-1)
    y=P0@V;dy=P0@dV
    dA=product(dQ,K)+product(Q,dK)
    dP=P0*(dA-(dA*P0).sum(-1,keepdim=True))
    dy+=dP@V
    if mode&8:y+=dP@dV
    def out(z):return a.o_proj(z.transpose(1,2).reshape_as(C))
    h=C+out(y);dh=D0+out(dy)
    z,dz=norm(h,dh,L.post_attention_layernorm,fix)
    g=m.gate_proj(z);s=t.sigmoid(g);gate=s*g;u=m.up_proj(z);du=m.up_proj(dz)
    dg0=m.gate_proj(dz)
    dg=(s+g*s*(1-s))*dg0
    if mode&64:
        a1,a2=m.act_fn(g+dg0),m.act_fn(g-dg0)
        gate,dg=.5*(a1+a2),.5*(a1-a2)
    yy=gate*u;dd=gate*du
    if not mode&32:dd+=dg*u
    if mode&16:yy+=dg*du
    return h+m.down_proj(yy),dh+m.down_proj(dd)

def single(r,L,x):
    for j in range(0,len(x),32):
        sl=slice(j,j+32);u=x[sl]
        q,k,v=r.qkv(L,u,r.angle)
        mask=r.name[::2][sl]
        keep=r.mask&~(mask[:,:,None]&mask[:,None,:]&r.prior)
        y=F.scaled_dot_product_attention(q,k.repeat_interleave(5,1),v.repeat_interleave(5,1),attn_mask=keep[:,None])
        h=u+L.self_attn.o_proj(y.transpose(1,2).reshape_as(u))
        u.copy_(h+L.mlp(L.post_attention_layernorm(h)))
def variation(v):
    y=v.reshape(-1,3,*v.shape[1:]);return float((y-y[:,:1]).abs().max())
@t.inference_mode()
def run60(p,d):
    r=Field60(p,d);x=r.x
    r.log('start',0,42)
    n=len(x)//2;name=r.name[::2];question=r.question[::2]
    def reduce(v):
        E=v.square().mean(-1)
        return t.stack([(E*m).sum(-1)/m.sum(-1)for m in (name,question)],-1)
    one=x[::2].clone()
    # A shared prefix is its own causal calculation, independent of either plant.
    # Run once from its input embeddings with the native SDPA/RMS kernels and zero padding.
    prefix=t.zeros_like(x[:32]);prefix[0,:5]=x[0,:5];prefix[1,:5]=x[6,:5]
    which=(t.arange(n,device='cuda')//3)%2
    test0=(x[::2,:5]-prefix[which,:5]).abs().max()
    need(float(test0)==0,'prefix input')
    live={};starts={};checks={};diag={}
    def test(k,v):
        checks[k]=float(v);print(k,float(v),flush=True);need(float(v)<.0005,k)
    def savefield(l):
        np.save(d/f'hs{l}.npy',cpu(x[r.valid]))
    need(psutil.virtual_memory().available>9*2**30,'host')
    savefield(0)
    for l in range(14):
        if l in (0,8):
            starts[l]=half(x)
            for i,key in enumerate(branches):
                if l==key[0]:
                    dev='cpu' if i%2 or i==8 else 'cuda'
                    live[key]=[mid(x).to(dev),starts[l].to(dev,copy=True)]
        with r.net.block(l)as L:
            L.float().requires_grad_(False)
            r.step(L,prefix)
            single(r,L,one)
            r.step(L,x)
            test(f'prefixOnly{l}',(prefix[which,:5]-x[::2,:5]).abs().max())
            c0,d0=mid(x),half(x)
            for (s,k),(c,h)in live.items():
                for j in range(0,n,32):
                    a=slice(j,j+32)
                    C,H=c[a].cuda(),h[a].cuda()
                    u,v=advance(r,L,C,H,k)
                    if j==0 and k==31:
                        w,y=factor(r,L,C,H,15)
                        test(f'old{s}_{l}',max(float((u-w).abs().max()),float((v-y).abs().max())))
                    if j==0 and k==31:
                        checks[f'unaligned{s}_{l}']=float((u[:,:5]-prefix[which[a],:5]).abs().max())
                    u[:,:5]=prefix[which[a],:5]
                    c[a].copy_(u);h[a].copy_(v)
                cc=c.cuda();dd=h.cuda()
                # Per-pair per-position errors and variance of predictions across the three references.
                pred=cc+dd
                m=pred.reshape(-1,3,r.W,5120).mean(1).repeat_interleave(3,0)
                diffs=[dd-d0,cc-c0,pred-x[::2],pred-m,d0-starts[s],d0]
                diag[f'{s}_{k}_{l}']=cpu(t.stack([reduce(a0)for a0 in diffs],-1))
                del diffs,cc,dd,pred,m
            if l in (7,13):
                savefield(l+1)
                test('target'+str(l+1),variation(x[::2]))
            del c0,d0
        r.log(f'B{l}',l+1,42)
    need(all(np.isfinite(v).all()for v in diag.values()),'finite')
    np.savez(d/'trace.npz',**diag)
    # Release pair states once their target rows are assembled.
    states=[x[::2].clone(),one,mid(x)+starts[0],mid(x)+starts[8]]
    for s,k in branches:
        c,h=live.pop((s,k))
        y=c+h
        if k==31:
            test('prefix'+str(s),(y[:,:5].cuda()-x[::2,:5]).abs().max())
        states.append(y)
        del y,c,h
    del starts,one
    t.cuda.empty_cache()
    r.log('hs14',15,42)
    outs={}
    for l in range(14,40):
        with r.net.block(l)as L:
            L.float().requires_grad_(False)
            layer=[]
            for i,state in enumerate(states):
                block=state.cuda()
                r.step(L,block)
                if l in (19,39):layer.append(cpu(r.scores(block[t.arange(n,device='cuda'),r.end[::2]+6])))
                if not state.is_cuda:state.copy_(block)
                del block
            if layer:
                Y=np.stack(layer);need(np.isfinite(Y).all(),'score')
                test('natural'+str(l),variation(t.from_numpy(Y[0])))
                outs['y'+str(l+1)]=Y
                np.savez(d/'outputs.npz',arms=labels60,**outs)
        r.log(f'B{l}',l+2,42)
    save(d/'kernel_roundoff.json',{k:checks.pop(k)for k in list(checks)if k.startswith('unaligned')})
    save(d/'checks.json',checks)
    r.log('end',42,42)
if __name__=='__main__':launch60(sys.argv[-1])
