from p4642_forecast import *
import hashlib
def err(a,b):return float(np.max(abs(a-b)))
def proj(g,x):
    # adjacent rows refer to t=0,1
    return t.einsum('ij,ij->i',(g[1::2]-g[::2]).flatten(1).double(),(x[1::2]-x[::2]).flatten(1).double())
def orange():
    from p4641_path import data
    h,last,g,x,_,y,gold,pp=data();del g
    tape=np.load(Z/'probe1/tape.npz');step=np.load(Z/'step3/step.npz')
    ok=np.array([i for i,v in enumerate(read(Z/'guard.json')['cases'])if v['ok7']])
    k=(8*ok[:,None]+np.arange(4,8)).ravel()
    U=tape['direction'];delta=np.stack([((x[i]@x[i].T)@U[i]).reshape(8,22,-1)[4:]for i in ok]).reshape(len(k),22,-1)
    ref=np.stack([y[ok,4:],step['y'][ok,4:]],2).reshape(len(k),2,11)
    v=np.stack([tape['v0'][ok,4:],step['v'][ok,4:]],2)
    slopes=(v[:,:,:,5]-np.insert(v,9,0.,axis=-1)[np.arange(len(ok)),:,:,gold[ok]]).reshape(-1,2)
    return h[k],last[k],t.tensor(delta,dtype=t.float32,device='cuda'),ref,slopes,gold[ok].repeat(4),ok
def run(rr):
    folder=valid42('qmap1' if s.tag=='qwen' else 'gmap1')
    te=read(folder/'index.json')['test'];panels={}
    for i in te[::2]:
        panels.setdefault(rr[i]['group'],[]).append(i)
    sel=[j for pool in panels.values()for i in sorted(pool,key=lambda i:hashlib.sha256(rr[i]['id'].encode()).digest())[:3]for j in (i,i+1)]
    raw,ms=design([rr[i] for i in sel])
    ref=np.load(folder/'y.npy')[[te.index(i)for i in sel],:2]
    if s.tag=='qwen':he,le,de,re,ve,ge,ok=orange()
    x,last=inp(raw)
    with t.no_grad():
        for j in range(28):
            s.fwd(x,j,28)
            if j%3==0:s.log('pre '+str(j),2+j)
    n=len(x);ma=ms[:,1,:,None]*.75
    if s.tag=='qwen':
        x=t.cat([x,he]);last=t.cat([last,le]);ref=np.concatenate([ref,re])
    N=len(x)
    def hook(mod,args,v):
        a,b=h.start//2,h.stop//2;change=t.zeros_like(v)
        if a<n:change[1:2*(min(b,n)-a):2]=ma[a:b]*v[::2][:min(b,n)-a]
        if b>n:change[2*max(0,n-a)+1::2]=de[max(a-n,0):b-n]
        return v+change
    z=x.repeat_interleave(2,0);bank=[]
    with t.no_grad():
        for j in range(28,40):
            bank.append(z.cpu())
            with s.layers(j)as ls:
                l=ls[0]
                if j==28:handle=l.self_attn.v_proj.register_forward_hook(hook)
                try:
                    for i in range(0,len(z),24):
                        h=slice(i,min(i+24,len(z)));z[h]=s.block(l,z[h])
                finally:
                    if j==28:handle.remove()
            s.log('paired B'+str(j),30+(j-28)*2)
    # propagate a fixed pair of score coordinates at both endpoints
    z=z.requires_grad_();jj=t.arange(len(z),device='cuda')
    v=s.net.model.norm(z[jj,last.repeat_interleave(2)])
    y=t.stack([a.logsumexp(-1)for a in (v@s.head.T).split(list(map(len,s.cols)),-1)],-1)
    which=np.argsort(-ref[:,0])[:,:2].copy()
    if N>n:which[n:,0]=5;which[n:,1]=ge
    a,b=t.tensor(which,device='cuda').repeat_interleave(2,0).T
    f=y[jj,a]-y[jj,b]
    g,gv=t.autograd.grad(f.sum(),[z,v]);checks=dict(scores=err(y.detach().cpu().numpy().reshape(N,2,11),ref))
    out=proj(gv,v.detach());norm=proj(g,z.detach())-out
    parts=t.zeros((N,12,7),device='cuda',dtype=t.float64)
    parts[:,-1,5]=norm;parts[:,-1,6]=out
    slopes=[]
    del z,gv,v,y
    for j in range(39,27,-1):
        start=bank.pop().cuda()
        with s.layers(j)as ls:
            l=ls[0]
            if j==28:handle=l.self_attn.v_proj.register_forward_hook(hook)
            for i in range(0,len(start),20):
                h=slice(i,min(i+20,len(start)));x=start[h].detach().requires_grad_()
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
                    vec=parts[h.start//2:h.stop//2,j-28]
                    if j==28:
                        chord=(r[1::2]-r[::2]).flatten(1).double()
                        slopes.append(t.einsum('ijk,ik->ij',gr.reshape(len(chord),2,-1).double(),chord))
                    else:
                        att=proj(gu,u)
                        vec[:,0]=proj(gx-gr,x)-att
                        vec[:,1]=att-proj(gr,r-x)
                    post=proj(gm,m)
                    pair=proj(gp*up,act)+proj(gp*act,up)
                    vec[:,2]=proj(gr-gy,r)-post
                    vec[:,3]=post-pair
                    vec[:,4]=pair-proj(gp,p)
                    g[h]=gx
            if j==28:handle.remove()
        s.log('back B'+str(j),55+(39-j)*4)
    parts=parts.cpu().numpy();sl=t.cat(slopes).cpu().numpy()
    checks['sum']=err(parts.sum((1,2)),sl[:,1]-sl[:,0])
    if N>n:checks['orange']=err(sl[n:],ve)
    print(checks)
    write(s.out/'index.json',dict(checks=checks,idx=sel,edit=ok.tolist()if N>n else [],keys=['attRMS','attention','mlpRMS','activation','product','finalRMS','readout']))
    np.savez(s.out/'drift.npz',slopes=sl,parts=parts,colors=which,ref=ref)
    assert max(checks.values())<.002,checks
if __name__=='__main__':launch42(run)
