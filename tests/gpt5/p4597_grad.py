"""Development VJP of centered color group scores wrt every name position."""
from p4596_score import *
D96=D
D=P/'p4597'
prior96='1db151677fb80cb243dbd20fd66c422ca7a9912ffe6230cc090e7e4ab0c43430'
def guard97():
    check_write(D,14*2**30);guard96()
    check(D96/'final.json',prior96)
    for k,h in jsonread(D96/'final.json')['files'].items():check(ROOT/k,h)
def submit(tag,fn):
    guard97();p=initial82(tag)
    need(p['snapshot']==ix['snapshot'] and p['choices']==ix['choices'],'snapshot')
    p.update(phase=4597,parent=prior96,seed=4597)
    docs=['protocol.md']
    extra=[]
    if tag.startswith('cross'):
        extra=['p4597_cross','p4597_predict']
        docs+=['seal.json','formula.md','pred.npz']
        for k,h in jsonread(D/'seal.json')['inputs'].items():check(ROOT/k,h)
    p['design']=dict(docs={k:sha(D/k)for k in docs},precision='FP32',offline=True)
    for u in ['p4593_base','p4593_gpu','p4595_panel','p4595_gpu','p4595_generate','p4595_score','p4596_field','p4596_cut','p4596_score','p4596_generate','p4597_grad']+extra:
        p['code'][u+'.py']=sha(Path(__file__).with_name(u+'.py'))
    p['environment'].update(remainingMiB=4096)
    b.gpu.__globals__['D']=D;b.gpu(p,fn)
def valid97(tag):
    root=D/tag;dr=root/'local';p=jsonread(root/'offline_plan.json');j=jsonread(dr/'index.json')
    need(p['phase']==4597 and p['parent']==prior96 and p['offline'] and j['state']=='completed'and p['snapshot']==ix['snapshot'],'stage')
    check(root/'offline_plan.json',j['plan'])
    for k,v in p['code'].items():check(Path(__file__).with_name(k),v)
    for k,v in p['design']['docs'].items():check(D/k,v)
    for k,v in j['files'].items():check(dr/k,v)
    return dr
def sublayer(r,L,h):
    q,k,v=r.qkv(L,h,r.angle)
    z=F.scaled_dot_product_attention(q,k.repeat_interleave(5,1),v.repeat_interleave(5,1),is_causal=True)
    y=h+L.self_attn.o_proj(z.transpose(1,2).reshape_as(h))
    return y+L.mlp(L.post_attention_layernorm(y))
def grad(p,d):
    gen=t.Generator(device='cuda').manual_seed(4597)
    with t.no_grad():
        r=Model96(p,d,'dev');x=r.x;pre=x[:32].clone()
        for l in range(20):
            with r.net.block(l)as L:r.step(L.float().requires_grad_(False),pre)
            r.log('prefix B'+str(l),l+1,62)
        x[:,:5]=pre[0,:5];x[r.valid]=t.as_tensor(raw(D96/'dev1/local',20).copy(),device='cuda')
        n=len(x);s=48
        u=t.randn(x[:s].shape,generator=gen,device='cuda')
        u=F.normalize(u,dim=-1)*x[:s].norm(dim=-1,keepdim=True)*r.name[:s,:,None]
        step=.003
        side=cat([x[:s]+step*u,x[:s]-step*u])
        stack=[]
        for l in range(20,40):
            stack.append(x.cpu() if l%2 else x.clone())
            with r.net.block(l)as L:
                L.float().requires_grad_(False);r.step(L,x);r.step(L,side)
            r.log('forward B'+str(l),l+1,62)
        y=r.scores(r.lens(x,r.I))
        prior=np.load(D95/'dev1/local/trace.npz')['full'][:n]
        err=float(abs(cpu(y)-prior).max());need(err<.0005,'replay')
        endpoints=r.scores(side[t.arange(2*s,device='cuda'),(r.end[:s]+6).repeat(2)]).view(2,s,11)
        probes=t.randint(0,2,(2,n,11),device='cuda',generator=gen).float()*2-1
        probes-=probes.mean(-1,keepdim=True)
        fd=(((endpoints[0]-endpoints[1])/(2*step))*probes[:,:s]).sum(-1)
    h=r.lens(x,r.I).detach().requires_grad_()
    y=r.scores(h)
    grads=t.zeros((2,*x.shape),device='cuda')
    for j in range(2):
        grads[j,r.I,r.end+6]=t.autograd.grad(y,h,probes[j],retain_graph=j==0)[0]
    for l in reversed(range(20,40)):
        X=stack.pop().to('cuda')
        with r.net.block(l)as L:
            L.float().requires_grad_(False)
            for i in range(0,n,24):
                sl=slice(i,i+24)
                h=X[sl].detach().requires_grad_()
                y=sublayer(r,L,h)
                for j in range(2):
                    g=t.autograd.grad(y,h,grads[j,sl],retain_graph=j==0)[0]
                    grads[j,sl]=g
        del X,y,h
        r.log('reverse B'+str(l),80-l,62)
    with t.no_grad():
        analytic=(grads[:,:s]*u).sum((-1,-2))
        corr=float(np.corrcoef(cpu(fd).ravel(),cpu(analytic).ravel())[0,1])
        sel=analytic.abs()>.001
        sign=float((analytic[sel]*fd[sel]>0).float().mean())
        print('fd',corr,sign,int(sel.sum()),'replay',err,flush=True)
        np.savez(d/'fd.npz',fd=cpu(fd),analytic=cpu(analytic),probes=cpu(probes),corr=corr,sign=sign,replay=err)
        need(corr>=.98 and sign>=.9 and sel.sum()>=20,'derivative')
        G=grads[:,r.name]
        need(t.isfinite(G).all(),'finite')
        np.save(d/'grad.npy',cpu(G))
        r.log('VJP',61,62)
        def eig(z):
            w=(z.T@z).double()
            e,J=t.linalg.eigh((w+w.T)*.5)
            return e.flip(0),J[:,-256:].flip(1).float().contiguous(),w.diag()
        ev,pc,diag=eig(G.flatten(0,1))
        a=eig(G[0])[1];b0=eig(G[1])[1]
        v0=t.eye(5120,device='cuda')[:,diag.topk(64).indices]
        random=t.linalg.qr(t.randn((5120,256),device='cuda',generator=gen)).Q
        split=[float((a[:,:k].T@b0[:,:k]).square().sum()/k)for k in (16,64,256)]
        print('overlap',split,flush=True)
        np.savez(d/'basis.npz',active=cpu(pc),eig=cpu(ev),coord=cpu(v0),random=cpu(random),split=split)
        r.log('done',62,62)
if __name__=='__main__':submit(sys.argv[-1],grad)
