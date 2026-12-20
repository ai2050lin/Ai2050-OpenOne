"""Intervene at native gated products. Indices 0/1 are never edited at or after B31."""
from p4509_split import *
import verify_p4509_bridge as bridge
from scipy.special import expit
BASE10=BASE9.parent/'p4510'
R10=BASE10/'field';D10=R10/'local'
ARMS=['F','T']+[v+'_'+k for v in ['all','k128','k16','k1024','norm','random','roll','B31','B32','B33',
       'trio','up','gate','all_holdUp','all_holdGate'] for k in ['copy','restore']]
def groups(t,layer,W,l,d):
    # Static rank. No model response, token or color label enters this choice.
    V=layer.mlp.down_proj.weight.float()
    proj=(t.as_tensor(W.reshape(6,-1),device=V.device,dtype=t.float32)@V).cpu().numpy()
    norm=V.norm(dim=0).cpu().numpy()
    s=np.linalg.norm(proj[3:].astype(float),axis=0)/norm
    top=np.argsort(-s,kind='stable');by_norm=np.argsort(-norm,kind='stable')
    rand=np.random.default_rng(4510+l).permutation(len(norm))
    np.savez(d/f'rank{l}.npz',projection=proj,norm=norm,order=top,strength=s,by_norm=by_norm,random=rand)
    return [t.as_tensor(v,device=V.device) for v in (top[:128],top[:16],top[:1024],by_norm[:128],rand[:128])]
def forecast(d,eps):
    # No B34 intervention outcomes required. Keep the recipient normalization fixed.
    x=f64(np.load(D/'x.npy')).astype(float)
    inv=1/np.sqrt(np.mean(x*x,2)+eps)
    g,u,z=[f64(np.load(D/(k+'.npy'),mmap_mode='r')[:,:,TRIO]).astype(float) for k in ('gate','up','product')]
    pred=np.zeros((N,10,6))
    for l in (31,32,33):
        r=np.load(d/f'rank{l}.npz')
        y=f64(np.load(d/f'z{l}.npy',mmap_mode='r')).astype(float)
        p=r['projection'].astype(float)
        dz=y[:,1]-y[:,0]
        pred[:,0]+=dz@p.T
        pred[:,l-24]=dz@p.T
        for j,col in enumerate((r['order'][:128],r['order'][:16],r['order'][:1024],r['by_norm'][:128],r['random'][:128]),1):
            pred[:,j]+=dz[:,col]@p[:,col].T
    # Arm 14/15 is a deliberately rotated control, never forecast.
    i=[0,1,2,3,4,5,7,8,9]
    y=pred[:,i,None,:]*inv[:,None,:,None]*np.array([1.,-1.])[None,None,:,None]
    dg=y[:,:,:,:3];du=y[:,:,:,3:]
    def f(g,u):return g*expit(g)*u
    dz=f(g[:,None]+dg,u[:,None]+du)-f(g,u)[:,None]
    return dict(arms=np.array(i)*2+2,gate=dg,up=du,product=dz)
def edit(t,layer,x,l,idx,detail,zsave=None):
    if l>34:return x+layer.mlp(layer.post_attention_layernorm(x))
    ml=layer.mlp;m=layer.post_attention_layernorm(x)
    g=ml.gate_proj(m);u=ml.up_proj(m);z=ml.act_fn(g)*u
    M=ml.down_proj(z)[:,:32].contiguous()
    if l<=33:
        if zsave is not None:zsave.append(z[:,:2].contiguous().view(t.uint16).cpu().numpy())
        both=z[:,:2].flip(1)
        for j,ix in enumerate(idx):
            a=4+2*j
            z[:,a:a+2,ix]=both[:,:,ix]
        out=ml.down_proj(z)[:,:32].contiguous()
        # Interchanging a whole product vector gives the donor down-projection exactly.
        for a in [2,16+(l-31)*2,28,30]:out[:,a:a+2]=M[:,:2].flip(1)
        diff=out[:,4:6].float()-M[:,4:6].float()
        out[:,14:16]=(M[:,14:16].float()+diff.roll(1,2)).to(x.dtype)
        detail.append(((out.float()-M.float()).square().sum(2),))
    else:
        need(t.equal(x[:,2:4],x[:,28:30]) and t.equal(x[:,2:4],x[:,30:32]),'full duplicate')
        need(t.equal(x[:,22:28],x[:,:2].repeat(1,3,1)),'origin duplicate')
        gs=g[:,:32,TRIO];us=u[:,:32,TRIO];zs=z[:,:32,TRIO]
        go=gs[:,:2];uo=us[:,:2]
        z[:,22:24,TRIO]=zs[:,:2].flip(1)
        z[:,24:26,TRIO]=ml.act_fn(go)*uo.flip(1)
        z[:,26:28,TRIO]=ml.act_fn(go.flip(1))*uo
        z[:,28:30,TRIO]=ml.act_fn(gs[:,28:30])*uo
        z[:,30:32,TRIO]=ml.act_fn(go)*us[:,30:32]
        out=ml.down_proj(z)[:,:32].contiguous()
        need(t.equal(out[:,:22],M[:,:22]),'outside trio conditions')
        detail.append(((out.float()-M.float()).square().sum(2),gs.float(),us.float(),zs.float(),
                       z[:,:32,TRIO].float(),z[:,:32,9998].float()))
    return x[:,:32]+out
@threadpool_limits.wrap(limits=3)
def compute(q):
    d=D10;t,old,log=gpu_entry(d)
    W,eps=bridge.rows(q)
    with t.inference_mode():
        net,states,meta=tr.init06(t,old,q,testrows(q))
        peerid=t.arange(8,device='cuda')^2;dr=[];saveall={}
        for l in range(40):
            quota(d);cache=[];nat=[];fp=[];zs=[];ix=None
            if l==28:Y=t.cat([s[:,-1:].repeat(1,32,1) for s in states]).float()
            if l==31:
                a=t.from_numpy(np.load(D/'step30.npy')[:,1].copy()).cuda().view(t.bfloat16)
                ends=list(a.repeat(1,16,1).split(8));del a
                Y=Y[:,:2].repeat(1,16,1)
            if l==34:
                np.savez(d/'forecast.npz',**forecast(d,eps))
                log('forecast frozen',34,41)
            with net.block(l) as layer:
                att=layer.self_attn
                if 31<=l<=33:ix=groups(t,layer,W,l,d)
                for j,(mask,rot) in enumerate(meta):
                    raw=states[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    if l<28:continue
                    Q,K,V=net.qkv(layer,raw,rot);peer=None
                    if l in HEAD:
                        peer=t.nn.functional.scaled_dot_product_attention(Q,K,V,attn_mask=mask,scale=att.scaling)[:,:,-1].reshape(8,5120)[peerid].contiguous()
                    cache.append((K[:,::net.G].contiguous(),V[:,::net.G].contiguous(),peer))
                    if l>=31:
                        h=tr.attend(t,att,mask,*tr.terminal(t,net,layer,ends[j],rot),K,V)
                        x=tr.pack(t,ends[j])+att.o_proj(tr.pack(t,h))
                        ends[j]=edit(t,layer,x,l,ix,nat,zs)[:,:32].contiguous()
                        if l<39:need(t.equal(ends[j][:,0],states[j][:,-1]),'natural terminal')
                if zs:np.save(d/f'z{l}.npy',np.concatenate(zs))
                if l>=28:
                    x=post32(t,net,layer.float(),Y,meta,cache,l,dr,None,None)
                    if l<31:Y=t.cat([u+layer.mlp(layer.post_attention_layernorm(u)) for u in x.split(80)])
                    else:Y=t.cat([edit(t,layer,u,l,ix,fp) for u in x.split(80)])
                    del x
                    cache.clear();need(t.isfinite(Y).all(),'finite')
                if 31<=l<=34:
                    for mode,items in [('native',nat),('tail32',fp)]:
                        for key,data in zip(['dose'+str(l),'gate','up','product','sent','whiteUnit'],zip(*items)):
                            saveall[mode+'_'+key]=t.cat(data).cpu().numpy()
                    if l==34:np.savez(d/'detail.npz',**saveall)
                if l%4==0 or l>=26:log('B'+str(l),l+1,41)
        tr.finish(d,t,net,t.cat(ends),Y);log('done',41,41)
