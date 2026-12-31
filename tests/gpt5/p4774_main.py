"""Native 7212 input lens, head-source interventions and complete three-unit factorial."""
import p4772_main as lib, p4772_run as runtime
from p4772_main import s,t,ar,gpu,cpu,last,step,score,fwd,apply_rotary_pos_emb
from p4774_panel import *
lib.R=runtime.R=R;lib.G8=anchor
pri=read(old73/'main/lock.json')
routes=['clean','replay','cut','peer','scene','tag','menu','rest','old','oldPeer','all']
masks=[[i for i in range(3)if k>>i&1]for k in range(1,8)]
extras=['gate','up','one','control','two','three','pred','mean','reverse']
arms=routes+['off'+str(k)for k in range(1,8)]+['ctl'+str(k)for k in range(1,8)]+[h+'_'+k for h in ['cut','old','all']for k in extras]
def extract(b,v,kv,P):
    q=b.self_attn.q_proj(b.input_layernorm(v)).view(P.n,32,1,128)
    co,si=[a[0,P.p,None,:]for a in s.rot]
    q=apply_rotary_pos_emb(q,q,co,si)[0].reshape(P.n,8,4,128)
    logits=q@kv[0].transpose(-1,-2)*b.self_attn.scaling
    A=logits.masked_fill(ar(s.W)[None,None,None]>P.p[:,None,None,None],-t.inf).softmax(-1)
    W=b.self_attn.o_proj.weight.T.reshape(32,128,-1)
    vec=[];mass=[]
    for r in range(6):
        a=A*(P.reg[:,None,None]==r)
        vec.append((a@kv[1]).reshape(P.n,32,128));mass.append(a.reshape(P.n,32,-1).sum(2))
    V=t.stack(vec,2);full=V.sum(2)
    norm=t.einsum('nhd,hde,nhe->nh',full,W@W.transpose(-1,-2),full).clamp_min(0).sqrt()
    proj=t.einsum('nhrd,hde->nhre',V,W@P.proj.T)
    return V,cpu(t.stack(mass,2)),cpu(proj),cpu(norm)
def branch(b,l,kv,P,F,V):
    c=len(routes);a0,h,ctrl=F['head']
    for ids in P.q.split(10):
        n=len(ids);ii=ids.repeat(c);hooks=[]
        def action(mod,args):
            a=args[0].view(c,n,32,128).clone()
            assert (a[0]-V[ids].sum(2)).abs().max()<.002
            def matched(q,r,where,src):
                def mag(x,k):return (x@mod.weight[:,k*128:(k+1)*128].T).norm(dim=-1,keepdim=True)
                y=a[src,:,r];v=y*mag(a[src,:,q],q)/mag(y,r).clamp_min(1.e-9)
                assert t.allclose(mag(v,r),mag(a[src,:,q],q),rtol=.001,atol=.001)
                a[where,:,r]-=v
            if l==a0:
                matched(h,ctrl,3,0);a[2,:,h]=0;a[10,:,h]=0
                for dest,zone in [(4,[3]),(5,[4]),(6,[1]),(7,[0,2,5])]:
                    a[dest,:,h]-=V[ids,h][:,zone].sum(1)
            if l in [23,30]:
                q,r=(13,25)if l==23 else (12,18)
                matched(q,r,9,9);a[8,:,q]=0;a[10,:,q]=0
            return (a.reshape_as(args[0]),)
        if l in [a0,23,30]:hooks.append(b.self_attn.o_proj.register_forward_pre_hook(action))
        def capture(k,is_input=False):
            def keep(mod,args,out):
                x=args[0]if is_input else out
                P.buff[k].append(x.view(c,n,-1)[:,:,units].clone())
            return keep
        if l==31:hooks.extend([b.mlp.gate_proj.register_forward_hook(capture('gate')),b.mlp.up_proj.register_forward_hook(capture('up')),b.mlp.down_proj.register_forward_hook(capture('z',True))])
        try:P.last[:,ids]=last(b,P.last[:,ids].reshape(-1,s.H),tuple(x[ii]for x in kv),P.p[ii]).reshape(c,n,-1)
        finally:
            for hook in hooks:hook.remove()
def work(doc,start,n,F):
    check_write(R,6<<30);P=lib.Data(doc,start,n);P.units=units;P.buff=collections.defaultdict(list)
    tr=[P.get()@P.proj.T];pack={};L0=min(23,F['head'][0])if F else 32
    def log(j):return int(100*(start+n*j/36)/2560)
    for l in range(32):
        v=P.get()
        if l==L0:P.last=v[None].repeat(len(routes),1,1)
        with s.layers(l)as(b,):
            kv,info=fwd(b,l,P);u=info['attn'];V=None
            if l>=14:
                V,mass,proj,norm=extract(b,v,kv,P)
                pack[f'p{l}']=proj;pack[f'mass{l}']=mass;pack[f'norm{l}']=norm
            if l>=L0:branch(b,l,kv,P,F,V)
            tr.extend([u@P.proj.T,(P.get()-v-u)@P.proj.T])
            if l==31:down=b.mlp.down_proj.weight[:,units].clone();pre=v+u
            del kv,V
        if l%4==3:s.log(f'{start}+{n} B{l}',log(l+1))
    rms=(pre.square().mean(1,keepdim=True)+s.net.config.rms_norm_eps).sqrt()
    proj=t.stack(tr[:-1],1)
    e=float((proj.sum(1)/rms-t.cat([info['gate'],info['up']],1)).abs().max())
    assert e<.001,e
    w=s.load('lm_head.weight');D=(w[sum(s.cols,[])]*s.net.model.norm.weight)@down
    ref=score(P.get(),w);pack.update(proj=cpu(proj),preRMS=cpu(rms),naturalZ=cpu(info['z']),err=e,direct=cpu(D),**{'orig_'+k:v for k,v in ref.items()})
    path=s.out/f'part{start}.npz'
    if not start:
        # Negative Up shift under the no-music semantic contrast, pooled tasks. No use of held endpoints.
        picks=[];a=np.arange(0,n,16);a=np.r_[a,a+1]
        for l in range(14,32):
            proj=pack[f'p{l}'][:,:,:,3].sum(2)/pack['preRMS']
            gap=(proj[a]-proj[a+8]).mean(0);norm=pack[f'norm{l}'].mean(0)
            for h in range(32):
                if (l,h)in [(23,13),(23,25),(30,12),(30,18)]:continue
                peer=next(int(k)for k in np.argsort(abs(norm-norm[h]))if k!=h)
                picks.append((float(gap[h]),l,h,peer))
        picks.sort(reverse=True)
        np.savez(path,**pack)
        F=dict(units=units,anchor=anchor,controls=control,arms=arms,head=list(picks[0][1:]),ranks=picks,source=sha(path),when=time.strftime('%F %T'))
        write(s.out/'lock.json',F);s.log('freeze '+str(picks[:3]),log(36));return F
    z,g,u=[t.cat(P.buff[k],1)for k in ['z','gate','up']]
    assert (z[0]-info['z']).abs().max()<.001 and (t.nn.functional.silu(g)*u-z).abs().max()<.001
    pack.update(z=cpu(z),gate=cpu(g),up=cpu(u))
    y=P.last
    result=collections.defaultdict(list)
    def record(x):
        for k,v in score(x,w).items():result[k].append(v)
    for x in y:record(x)
    def vec(a,ids):return a[:,ids]@down[:,ids].T
    ix=[units.index(h)for h in anchor];ctl=[units.index(h)for h in control]
    for group in (ix,ctl):
        for m in masks:record(y[0]-vec(z[0],[group[k]for k in m]))
    f=pri['fit'];h=ix[0]
    for name in ['cut','old','all']:
        k=routes.index(name);pred=((pack['z'][k]-f['mu'])/f['scale']@np.array(f['beta'])[:,0]+f['average'][0]).astype('float32')
        pack['pred'+name]=pred;delta=z[0]-z[k];one=gpu(pred)[:,None]*down[:,h]
        for dx in [(t.nn.functional.silu(g[0,:,h])*u[k,:,h]-z[k,:,h])[:,None]*down[:,h],
                   (t.nn.functional.silu(g[k,:,h])*u[0,:,h]-z[k,:,h])[:,None]*down[:,h],vec(delta,[h]),vec(delta,[ctl[0]]),
                   vec(delta,ix[1:]),vec(delta,ix),one,float(f['average'][0])*down[:,h],-one]:record(y[k]+dx)
    assert len(result['ids'])==len(arms)
    val={k:np.stack(v,1)for k,v in result.items()}
    assert np.array_equal(val['ids'][:,0],val['ids'][:,1])
    bad=np.flatnonzero(val['ids'][:,0,0]!=ref['ids'][:,0]);drift=abs(val['option'][:,0]-ref['option']).max()
    assert len(bad)<.01*n and drift<.03,(bad,drift)
    np.savez(path,**pack,**val,changed=bad,maxerr=drift)
    s.log(f'{start}+{n} verified',log(36))
def main(doc):
    lock=work(doc,0,256,None)
    for i in range(256,2560,384):work(doc,i,384,lock)
if __name__=='__main__':
    if 'seal'in sys.argv:
        files=[src/f'p4774_{x}.py'for x in ['panel','main']]+[R/k for k in ['rows.json','llama.json','verified.json','protocol.md']]+[ROOT/k for k in read(old73/'seal.json')if k.endswith('.py')]+[old73/'main/lock.json',old73/'final.json',base/'p4773/llama.json']
        assert not (R/'seal.json').exists()
        write(R/'seal.json',{str(p.relative_to(ROOT)):sha(p)for p in files})
    else:runtime.run(main,'main')
