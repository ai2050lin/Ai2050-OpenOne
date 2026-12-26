from p4643_base import *
from p4642_drift import orange,err
import hashlib
def proj(g,x):
    delta=lambda a:t.diff(a.reshape(len(a)//3,3,-1).double(),dim=1)
    return (delta(g)*delta(x)).sum(-1)*2
def walk(x,last,ref,layer,lo,size,ma=None,edit=False,de=None,ge=None,ve=None):
    N=len(x)
    def hook(mod,args,v):
        a,b=h.start//3,h.stop//3
        delta=de[a:b] if edit else ma[a:b]*v[::3]
        change=t.zeros_like(v);change[1::3]=delta*.5;change[2::3]=delta
        return v+change
    z=x.repeat_interleave(3,0);bank=[]
    with t.no_grad():
        for j in range(layer,40):
            bank.append(z.cpu())
            with s.layers(j)as ls:
                l=ls[0]
                if j==layer:handle=l.self_attn.v_proj.register_forward_hook(hook)
                try:
                    for i in range(0,len(z),24):
                        h=slice(i,min(i+24,len(z)));z[h]=s.block(l,z[h])
                finally:
                    if j==layer:handle.remove()
            s.log('paired B'+str(j),lo+int(size*.45*(j-layer)/(40-layer)))
    # propagate a fixed pair of score coordinates at both endpoints
    z=z.requires_grad_();jj=t.arange(len(z),device='cuda')
    v=s.net.model.norm(z[jj,last.repeat_interleave(3)])
    y=t.stack([a.logsumexp(-1)for a in (v@s.head.T).split(list(map(len,s.cols)),-1)],-1)
    values=y.detach().cpu().numpy().reshape(N,3,11)
    which=np.argsort(-ref[:,0])[:,:2].copy()
    if edit:which[:,0]=5;which[:,1]=ge
    a,b=t.tensor(which,device='cuda').repeat_interleave(3,0).T
    f=y[jj,a]-y[jj,b]
    g,gv=t.autograd.grad(f.sum(),[z,v]);checks=dict(scores=err(values[:,0],ref[:,0]))
    if ref.shape[1]>1:checks["ref1"]=err(values[:,2],ref[:,1])
    out=proj(gv,v.detach());norm=proj(g,z.detach())-out
    parts=t.zeros((N,2,40-layer,7),device='cuda',dtype=t.float64)
    micro=t.zeros((N,2,40-layer,3),device='cuda',dtype=t.float64)
    leaders=t.zeros((N,2,40-layer,32),device='cuda',dtype=t.int32)
    parts[:,:,-1,5]=norm;parts[:,:,-1,6]=out
    slopes=[]
    del z,gv,v,y
    for j in range(39,layer-1,-1):
        start=bank.pop().cuda()
        with s.layers(j)as ls:
            l=ls[0]
            if j==layer:handle=l.self_attn.v_proj.register_forward_hook(hook)
            for i in range(0,len(start),21):
                h=slice(i,min(i+21,len(start)));x=start[h].detach().requires_grad_()
                trace={}
                def capture(key):
                    def grab(mod,args,v):trace[key]=(args[0],v)
                    return grab
                taps=[l.input_layernorm.register_forward_hook(capture('ln1')),l.post_attention_layernorm.register_forward_hook(capture('ln2')),l.mlp.down_proj.register_forward_hook(capture('down'))]
                if s.tag=='qwen':
                    taps.extend([l.mlp.up_proj.register_forward_hook(capture('up')),l.mlp.act_fn.register_forward_hook(capture('act'))])
                else:taps.append(l.mlp.gate_up_proj.register_forward_hook(capture('both')))
                try:y=s.block(l,x)
                finally:
                    for a0 in taps:a0.remove()
                u=trace['ln1'][1];r,m=trace['ln2'];p=trace['down'][0]
                gy=g[h];gx,gu,gr,gm,gp=t.autograd.grad(y,[x,u,r,m,p],gy)
                with t.no_grad():
                    if s.tag=='qwen':act,up=trace['act'][1],trace['up'][1]
                    else:
                        gate,up=trace['both'][1].chunk(2,-1);act=t.nn.functional.silu(gate)
                    assert (p-act*up).abs().max()<.0001
                    vec=parts[h.start//3:h.stop//3,:,j-layer]
                    if j==layer:
                        chord=(r[2::3]-r[::3]).flatten(1).double()
                        assert float(abs(r[1::3]-(r[::3]+r[2::3])*.5).max())<.01
                        slopes.append(t.einsum('ijk,ik->ij',gr.reshape(len(chord),3,-1).double(),chord))
                    else:
                        att=proj(gu,u)
                        vec[:,:,0]=proj(gx-gr,x)-att
                        vec[:,:,1]=att-proj(gr,r-x)
                    post=proj(gm,m)
                    pair=proj(gp*up,act)+proj(gp*act,up)
                    vec[:,:,2]=proj(gr-gy,r)-post
                    vec[:,:,3]=post-pair
                    vec[:,:,4]=pair-proj(gp,p)
                    # Product identity for each unit at each position, divided by half-step.
                    aa,uu,pp=[q.reshape(-1,3,22,q.shape[-1]).double() for q in (act,up,gp)]
                    local=2*(pp[:,1:]+pp[:,:-1])*aa.diff(dim=1)*uu.diff(dim=1)
                    mi=micro[h.start//3:h.stop//3,:,j-layer]
                    mi[:,:,0]=local.sum((2,3))
                    mi[:,:,1]=local.abs().sum((2,3))
                    mi[:,:,2]=local.sum(3).abs().sum(2)
                    leaders[h.start//3:h.stop//3,:,j-layer]=local.sum(2).abs().topk(32,dim=2).indices
                    del aa,uu,pp,local
                    g[h]=gx
            if j==layer:handle.remove()
        s.log('back B'+str(j),lo+int(size*(.45+.54*(39-j)/(40-layer))))
    parts=parts.cpu().numpy();sl=t.cat(slopes).cpu().numpy()
    checks['sum']=err(parts.sum((2,3)),np.diff(sl,axis=1))
    if edit:checks['orange']=err(sl[:,::2],ve)
    micro=micro.cpu().numpy()
    checks['product']=err(micro[:,:,:,0],parts[:,:,:,4])
    print(checks);assert max(checks.values())<.002
    return dict(y=values,parts=parts,slopes=sl,colors=which,micro=micro,leaders=leaders.cpu().numpy()),checks
def run(rr):
    p=verified(s.tag[0]+'map1')
    layer=read(p/'choice.json')['pick']
    f=valid42(s.tag[0]+'drift1')
    sel=read(f/'index.json')['idx']
    raw,ms=design([rr[i] for i in sel])
    x,last=inp(raw)
    with t.no_grad():
        for j in range(layer):
            s.fwd(x,j,28)
            if j%4==0:s.log('pre '+str(j),1+j//2)
    te=list(np.load(p/'design.npz')['test'])
    ref=np.load(p/'test.npy')[[te.index(i)for i in sel],None]
    if layer==28 or s.tag=='glm' and layer==26:
        ref=np.load(A/(s.tag[0]+'map1/y.npy' if layer==28 else 'gextra1/y.npy'))[[te.index(i) for i in sel],:2]
    res,checks=walk(x,last,ref,layer,20,56 if s.tag=='qwen' else 79,ma=ms[:,1,:,None]*.75)
    np.savez(s.out/'dynamic.npz',**res)
    if s.tag=='qwen':
        h,l,de,re,ve,ge,ok=orange()
        z,ce=walk(h,l,re,28,77,22,edit=True,de=de,ge=ge,ve=ve)
        checks['edit']=ce
        np.savez(s.out/'orange.npz',**z,ok=ok)
    write(s.out/'index.json',dict(layer=layer,sel=sel,checks=checks,keys=read(f/'index.json')['keys']))
if __name__=='__main__':launch43(run)
