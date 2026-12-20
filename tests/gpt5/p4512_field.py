"""P4512 -- same terminal, counterfactual prefix, explicit branch writes."""
from p4512_base import *
def mutate(full,off,K,V,p,peer):
    k=K[peer];w=V[peer]
    def cb(cut,a,v):
        for u,i in enumerate(range(cut.start,cut.stop)):
            r=i-off
            if i==full or r in (0,1,2,3,4,5):
                s=slice(p,p+1) if r in (2,4) else slice(p+1,63) if r in (3,5) else slice(p,63)
                if i==full or r in (1,4,5):a[u,:,:,s]=k[:,:,s]
                if i==full or r in (0,2,3,4,5):v[u,:,:,s]=w[:,:,s]
            if r in (6,7,8):
                for i0,i1 in {6:[(15,20),(30,35)],7:[(0,15),(20,30),(35,40)],8:[(32,33)]}[r]:
                    v[u,:,i0:i1,p]=w[:,i0:i1,p]
    return cb
def switch(t,old,net,layer,l,Y,raw,K,V,mask,rot,p,peer,ref,bank):
    base=l-24;full=base+1;off=4+(l-25)*14
    need(t.equal(Y[:,0],raw[:,-1]) and (l==25 or t.equal(Y[:,base],raw[peer,-1])),'entry')
    need(t.equal(K[:,:,:p],K[peer,:,:p]) and t.equal(V[:,:,:p],V[peer,:,:p]),'prefix')
    Y[:,base:full+1]=raw[peer,-1:];Y[:,off:off+14]=raw[peer,-1:]
    att=layer.self_attn
    h=tr.attend(t,att,mask,*tr.terminal(t,net,layer,Y,rot),K,V,change=mutate(full,off,K,V,p,peer))
    need(t.equal(h[:,full],h[peer,0]),'full read')
    X=tr.pack(t,Y)+att.o_proj(tr.pack(t,h))
    def turn(x,i):return (x[:,base].float()+(x[:,i].float()-x[:,base].float()).roll(1,1)).to(x.dtype)
    X[:,off+9]=X[:,full];X[:,off+10]=X[:,base]
    X[:,off+11]=turn(X,full);X[:,off+12]=X[:,base];X[:,off+13]=turn(X,off+6)
    ml=layer.mlp;m=layer.post_attention_layernorm(X)
    Z=ml.act_fn(ml.gate_proj(m))*ml.up_proj(m);M=ml.down_proj(Z)
    M[:,off+9]=M[:,base];M[:,off+10]=M[:,full]
    M[:,off+11]=M[:,base];M[:,off+12]=turn(M,full)
    out=(X+M)[:,:32].contiguous()
    need(t.equal(out[:,full],ref[peer,-1]) and t.equal(out[:,0],ref[:,-1]),'block replay')
    def size(x,i):return (x[:,i].float()-x[:,base].float()).norm(dim=-1)
    dose=t.stack([size(X,full),size(X,off+11),size(M,full),size(M,off+12),size(X,off+6),size(X,off+13)],1)
    bank.append(dict(H=old.bits(h[:,[base,full,off,off+1,off+2,off+6]]),X=old.bits(X[:,[base,full]]),
            M=old.bits(M[:,[base,full]]),z=old.bits(Z[:,[base,full]]),dose=dose.cpu().numpy()))
    return out
def combine(t,li):return np.stack([t.cat(v).cpu().numpy() for v in li],axis=1).reshape(N,32,4,-1)
def finish12(d,t,net,ns,ys):
    a=[];z=[]
    for x in ns:a.append(tr.live.base.util.logits(t,net,t.cat(x).cuda().contiguous()))
    ids=sum(net.hues,[]);sizes=list(map(len,net.hues))
    weights=net.net.lm_head.weight[ids].float();norm=net.net.model.norm.float()
    for x in ys:
        logits=norm(x.cuda())@weights.T
        z.append(t.stack([r.logsumexp(-1) for r in logits.split(sizes,-1)],-1).cpu().numpy())
    np.savez(d/'scores.npz',native=np.stack(a,axis=1).reshape(N,32,4,-1),tail32=np.stack(z,axis=1).reshape(N,32,4,-1))
def compute(q,d=D12,callback=switch):
    t,old,log=gpu_entry(d)
    with t.inference_mode():
        net,states,meta=tr.init06(t,old,q,testrows(q))
        ids=t.as_tensor(np.load(T11/'donors.npy'),device='cuda')
        peer=t.arange(8,device='cuda')^4
        part=np.load(probe.D/'positions.npz')['part']
        for l in range(40):
            quota(d);cache=[];donor=None;na=[[] for _ in range(4)];fp=[[] for _ in na];bank=[]
            if l==25:ends=[s[:,-1:].repeat(1,32,1) for s in states]
            if l==28:
                ns=[[v[:,i*8:i*8+8].repeat_interleave(4,dim=1).cpu() for v in ends] for i in range(4)]
                ys=[t.cat(n).float() for n in ns];del ends
            if l in HEAD:
                rawhead=t.from_numpy(np.load(probe.D/f'head{l}.npy')[:,0,:128].copy()).cuda().view(t.bfloat16)
                donor=rawhead[ids].repeat(1,8,1)
            with net.block(l) as layer:
                att=layer.self_attn
                for j,(mask,rot) in enumerate(meta):
                    raw=states[j];sl=slice(j*8,j*8+8)
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    if l<25:continue
                    _,K,V=net.qkv(layer,raw,rot)
                    if l<=26:
                        ends[j]=callback(t,old,net,layer,l,ends[j],raw,K,V,mask,rot,int(part[j*8]),peer,states[j],bank)
                        continue
                    if l==27:
                        h=tr.attend(t,att,mask,*tr.terminal(t,net,layer,ends[j],rot),K,V)
                        ends[j]=tr.step(t,layer,ends[j],h,l,[]);continue
                    cache.append((K[:,::net.G].contiguous(),V[:,::net.G].contiguous()))
                    for i in range(4):
                        y=ns[i][j].cuda()
                        h=tr.attend(t,att,mask,*tr.terminal(t,net,layer,y,rot),K,V)
                        if donor is not None:
                            if i==0:need(t.equal(h[:,0,128*HEAD[l]:128*(HEAD[l]+1)],rawhead[sl]),'free head')
                            put(h,l,donor[sl])
                        x=tr.pack(t,y)+att.o_proj(tr.pack(t,h))
                        val=mlp(t,layer,x,l,na[i])[:,:32].contiguous()
                        if i==0 and l<39:need(t.equal(val[:,0],states[j][:,-1]),'natural')
                        ns[i][j]=val.cpu()
                if bank:
                    np.savez(d/f'b{l}.npz',Wo=old.bits(att.o_proj.weight),**{k:np.concatenate([v[k] for v in bank]) for k in bank[0]})
                if l>=28:
                    layer.float()
                    for i in range(4):
                        ys[i]=advance(t,net,layer,ys[i].cuda(),meta,cache,l,donor,fp[i]).cpu()
                        need(t.isfinite(ys[i]).all(),'finite')
                    cache.clear()
                if l==34:np.savez(d/'units.npz',native=combine(t,na),tail32=combine(t,fp))
                if l%4==0 or l>=24:log('B'+str(l),l+1,41)
        del states
        finish12(d,t,net,ns,ys);log('done',41,41)
def anchors(d=D12):
    out={}
    for name in ['scores','units']:
        f=name+'.npz';s=np.load(d/f);a=np.load(BD/f);b0=np.load(T11/f)
        for k in ['native','tail32']:
            u=s[k];v=np.concatenate([a[k][:,:4],a[k][:,8:16],b0[k][:,12:16]],axis=1)
            e=float(abs(u[:,:4].reshape(N,16,-1)[:,:,:15]-v[:,:,:15]).max())
            need(e<(1e-12 if k=='native' else 1.e-4) and np.isfinite(u).all(),k+' anchor '+str(e))
            out[k+'_'+name]=e
    return out
def execute(root,d,q,plan,callback):
    root.mkdir(exist_ok=True);b.host.freeze(root/'offline_plan.json',plan)
    print(parent.now(),'frozen',digest(plan),flush=True)
    with GpuLease():
        d.mkdir();os.environ.update(AI2050_TEST_WORK_DIR=str(d))
        ix=dict(start=parent.now(),state='failed',plan=digest(plan))
        try:
            compute(q,d,callback);ix['anchors']=anchors(d);ix['state']='completed'
        except BaseException:
            ix['error']=traceback.format_exc();raise
        finally:
            ix.update(files=src.inventory(d),end=parent.now());save(d/'index.json',ix)
    print(parent.now(),ix['anchors'],file_sha(d/'index.json'))
if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('action',choices=['local','check']);action=arg.parse_args().action
    q=check12();plan=plan12(q)
    if action=='local':
        BASE12.mkdir(exist_ok=True);execute(R12,D12,q,plan,switch)
    need(valid12()['plan']==digest(plan) and valid12()['anchors']==anchors(),'field')
