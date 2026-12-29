"""One terminal query. The cue immediately precedes it. All other prefix tokens are held fixed."""
from p4715_cal import *
from p4715_predict import *
from p4692_run import Prefix
from p4686_retry import check

def specs(test):
    out=[('mid',0,0.)]+[('grid',j,a)for j in range(4)for a in (-1.,-.5,.5,1.)]
    if test:
        for kind in ('wrong','noise','fixQ','free'):
            out.extend((kind,j,a)for j in range(4)for a in (-.5,.5))
        for kind in ('self','freeSelf','native'):
            out.extend((kind,0,a)for a in (-.5,.5))
        out.append(('freeMid',0,0.))
    return out

def nrm(a):
    return t.linalg.vector_norm(a.flatten(1),dim=1)
def proposal(x,n,group,err):
    # Cue K or V or last-site pre-RoPE Q. All arrays keep singleton sequence axis.
    pair=x[:2*n]
    center=(pair[0::2]+pair[1::2])*.5
    own=(pair[0::2]-pair[1::2])*.5
    z=x[2*n:]
    assert len(z)==16
    signal=(z[::4]-z[1::4])*.5
    reverse=(z[2::4]-z[3::4])*.5
    scale=(nrm(signal)/nrm(reverse).clamp_min(1e-12)).view(-1,*([1]*(signal.ndim-1)))
    wrong=reverse*scale
    noise=signal.index_select(-1,t.randperm(signal.shape[-1],device=x.device))
    for m in (noise,wrong):
        check(err,'equal',(nrm(m)-nrm(signal))/(1+nrm(signal)))
    edits=[]
    for kind,j,amt in group:
        v={'wrong':wrong,'noise':noise}.get(kind,signal)[j]
        if kind in ('self','freeSelf'):v=own
        edits.append(center+amt*v)
    h=t.stack(edits)
    for k,(kind,j,a) in enumerate(group):
        if kind=='native':h[k]=pair[int(a<0)::2]
    # Check applied offsets for every recipient and retain actual source lengths per block.
    check(err,'commonOffset',(h[4]-center-signal[0])/(1+center.abs()))
    return h.flatten(0,1),center,array(t.stack([nrm(signal),nrm(wrong),nrm(noise)],1)),array(signal.flatten(1))
def execute(b,kv,state,origin,cues,query,dynamic):
    tail=s.W-1
    rot=tuple(z[:,tail:]for z in s.rot)
    for a in range(0,len(state),512):
        sl=slice(a,a+512);h=state[sl];ix=origin[sl]
        tmp=[]
        for v,cv in zip(kv,cues):
            buf=v[ix]
            buf[:,:,-2:-1]=cv[sl]
            tmp.append(buf)
        # Every token is visible from the very last position.
        ii=ar(len(h));pos=(ii*0+tail)[:,None]
        cache=Prefix(tmp,ii,pos)
        def shift(module,inputs,out):
            return t.where(dynamic[sl,None,None],out,query[sl])
        hook=b.self_attn.q_proj.register_forward_hook(shift) if query is not None else None
        try:
            h.copy_(b(h,position_embeddings=rot,past_key_values=cache,attention_mask=t.ones((1,1,1,s.W),device=h.device,dtype=t.bool),use_cache=False))
        finally:
            if hook is not None:hook.remove()

def late15(x,test,err):
    n=N*2;spec=specs(test)
    t.manual_seed(4715)
    last=x[:2*n,-1:]
    center=.5*(last[::2]+last[1::2])
    z=center.repeat(len(spec),1,1)
    origin=(2*ar(n)).repeat(len(spec))
    dyn=gpu([v[0].startswith('free')for v in spec]).repeat_interleave(n)
    for j,(k,_,a) in enumerate(spec):
        if k=='native':z[n*j:n*(j+1)]=last[int(a<0)::2]
    norms=[];fields=[];traj=[]
    depth=describe(s.tag)['blocks']
    for k in range(14,depth):
        if k%4==0:check_write(R,3<<30)
        with s.layers(k)as(b,):
            q=b.self_attn.q_proj(b.input_layernorm(x[:,-1:]))if k<=25 else None
            kv=natural(b,x)[0]
            buf=[];lens=[];directions=[]
            for v in kv:
                check(err,'samePrefix',v[:2*n:2,:,:-2]-v[1:2*n:2,:,:-2])
            if k<=25:
                for src in (kv[0][:,:,-2:-1],kv[1][:,:,-2:-1],q):
                    h,m,lens0,fd=proposal(src,n,spec,err)
                    if src is q:
                        for j,(kind,_,a) in enumerate(spec):
                            if kind=='fixQ':h[j*n:(j+1)*n]=m
                        query=h
                    else:buf.append(h)
                    lens.append(lens0);directions.append(fd)
                norms.append(np.stack(lens))
                fields.append(np.concatenate(directions,axis=1))
            else:
                query=None
                for v in kv:
                    v=v[:2*n,:,-2:-1]
                    m=.5*(v[::2]+v[1::2])
                    h=m.repeat(len(spec),1,1,1)
                    for j,(kind,_,a) in enumerate(spec):
                        if kind=='native':h[n*j:(j+1)*n]=v[int(a<0)::2]
                    buf.append(h)
            execute(b,kv,z,origin,buf,query,dyn)
            states=z.view(len(spec),n,-1)
            if test:
                for j,(kind,_,a) in enumerate(spec):
                    if kind=='native':
                        native=x[int(a<0):2*n:2,-1]
                        check(err,'nativeHS',(states[j]-native)/(1+native.abs()))
            traj.append(array(t.linalg.vector_norm(states-states[:1],dim=-1)))
            del kv,buf,query
        s.log(('test' if test else 'train')+' B'+str(k),18+int((k-13)/(depth-14)*(49 if test else 29))+(32 if test else 0))
    y=array(last_score(z[:,0])).reshape(len(spec),N,2,11)
    out=dict(mid=y[0],lengths=np.stack(norms),offsets=np.stack(fields),states=np.stack(traj),
             natural=array(last_score(x[:2*n,-1])).reshape(N,2,2,11))
    arr=y[1:17].reshape(4,4,N,2,11).transpose(2,3,0,1,4)
    out['grid']=np.concatenate([arr[:,:,:,:2],np.broadcast_to(y[0][:,:,None,None],(N,2,4,1,11)),arr[:,:,:,2:]],3)
    if test:
        for kind in ('wrong','noise','fixQ','free','freeMid','freeSelf','self','native'):
            a=y[[j for j,w in enumerate(spec)if w[0]==kind]]
            out[kind]=a.reshape(-1,2,N,2,11).transpose(2,3,0,1,4)if len(a)==8 else np.moveaxis(a,0,2)
        check(err,'nativeLogit',out['native']-out['natural'][:,:,::-1])
    assert all(np.isfinite(v).all()for v in out.values())
    return out

@t.no_grad()
def study(doc,tag,err):
    src=[r['ids']for r in doc['main']if (not r['swap'] and r['g']<2*N)or (r['g']>=2*N and not r['rev'])]
    x,pos=runner.inputs(src);assert len(src)==8*N+16 and (pos==s.W-1).all()
    G={}
    for k in range(14):
        if k in (0,8):G[{0:'e0',8:'h8'}[k]]=kernels(x)
        with s.layers(k)as(b,):ordinary(b,x)
        s.log('initial B'+str(k),int((k+1)*17/14))
    G['h14']=kernels(x)
    train=late15(t.cat([x[:4*N],x[-16:]]),False,err)
    np.savez(s.out/'train.npz',**train)
    seal15(s.out,G,train)
    s.log('forecasts sealed',49)
    test=late15(x[4*N:],True,err)
    check(err,'sameDonor',test['offsets']-train['offsets'])
    np.savez(s.out/'test.npz',**test)
    write(s.out/'arms.json',dict(train=specs(False),test=specs(True),dose=[-1,-.5,0,.5,1],fields=['cueK','cueV','terminalQ'],models=methods))
if __name__=='__main__':
    if len(sys.argv)==1:run_serial(Path(__file__).resolve())
    else:start15(sys.argv[1],'cross',study)
