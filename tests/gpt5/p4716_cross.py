"""One terminal query. The cue immediately precedes it. All other prefix tokens are held fixed."""
from p4716_cal import *
from p4716_predict import *
from p4692_run import Prefix
from p4686_retry import check

from p4715_cross import execute,nrm
def specs(test):
    out=[('mid',0,0.)]+[('grid',j,a)for j in range(4)for a in (-.125,.125,-.25,.25)]
    if test:
        out+=[('grid',j,a)for j in range(4)for a in (-.5,.5)]
        for kind in ('wrong','noise'):
            out.extend((kind,j,a)for j in range(4)for a in (-.25,.25))
        for kind in ('self','native'):
            out.extend((kind,0,a)for a in (-.25,.25))
        out.append(('repeatMid',0,0.))
    else:out.append(('repeatHalf',0,.5))
    return out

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
    check(err,'commonOffset',(h[4]-center-.25*signal[0])/(1+center.abs()))
    return h.flatten(0,1),center,array(t.stack([nrm(signal),nrm(wrong),nrm(noise)],1)),array(signal.flatten(1))
def late(x,test,err,stage):
    n=N*2;spec=specs(test)
    t.manual_seed(4716)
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
        s.log('arm group '+str(stage)+' B'+str(k),12+stage*29+int((k-13)/(depth-14)*29))
    y=array(last_score(z[:,0])).reshape(len(spec),N,2,11)
    out=dict(mid=y[0],lengths=np.stack(norms),offsets=np.stack(fields),states=np.stack(traj),
             natural=array(last_score(x[:2*n,-1])).reshape(N,2,2,11))
    out['grid']=y[1:17].reshape(4,2,2,N,2,11).transpose(3,4,0,1,2,5)
    if test:
        half=y[17:25].reshape(4,1,2,N,2,11).transpose(3,4,0,1,2,5)
        out['grid']=np.concatenate((out['grid'],half),3)
        for kind in ('wrong','noise','self','native'):
            a=y[[j for j,w in enumerate(spec)if w[0]==kind]]
            out[kind]=a.reshape(4,2,N,2,11).transpose(2,3,0,1,4)if len(a)==8 else np.moveaxis(a,0,2)
        out['repeat']=y[-1]
        check(err,'nativeLogit',out['native']-out['natural'][:,:,::-1])
        check(err,'repeatMid',out['repeat']-y[0])
    else:
        with np.load(p15/'cross'/s.tag[0]/'train.npz')as ref:
            check(err,'oldMid',out['mid']-ref['mid'])
            check(err,'oldHalf',y[-1]-ref['grid'][:,:,0,3])
            check(err,'oldOffsets',out['offsets']-ref['offsets'])
            out['grid']=np.concatenate([out['grid'],ref['grid'][:,:,:,[1,3],:][:,:,:,None]],3)
    assert all(np.isfinite(v).all()for v in out.values())
    return out
@t.no_grad()
def study(doc,tag,err):
    x,pos=runner.inputs([r['ids']for r in doc['train']+doc['test']])
    assert (pos==s.W-1).all() and len(x)==992
    G={}
    for k in range(14):
        if k in (0,8):G['e0' if k==0 else 'h8']=early(x)
        with s.layers(k)as(b,):ordinary(b,x)
        s.log('input B'+str(k),int((k+1)*12/14))
    G['h14']=early(x)
    train=late(x[:336].clone(),False,err,0)
    np.savez(s.out/'train.npz',**train)
    forecast(s.out,G,train)
    s.log('predictions sealed',41)
    rows=x[336:-16].reshape(N,2,2,2,*x.shape[1:])
    d=x[-16:].reshape(4,2,2,*x.shape[1:])
    for j in range(2):
        z=d.flip(1) if j else d
        test=late(t.cat([rows[:,:,j].flatten(0,2),z.flatten(0,2)]),True,err,j+1)
        np.savez(s.out/f'test{j}.npz',**test)
    write(s.out/'arms.json',dict(train=specs(False),test=specs(True),dose=steps.tolist(),methods=methods,grid='pair,rev,donor,h,minusPlus,color'))
if __name__=='__main__':
    if len(sys.argv)==1:run_serial(Path(__file__).resolve())
    else:start16(sys.argv[1],'cross',study)
