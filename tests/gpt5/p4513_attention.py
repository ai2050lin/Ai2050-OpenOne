"""K at the part position. Split its two writes under identical queries before O."""
from p4513_base import *
def mask13(l,heads):
    m=np.zeros((32,40),bool)
    m[5]=m[11]=m[18]=True
    m[19]=(l==26)
    m[6]=(l==25);m[7]=(l==26)
    m[12]=heads[2];m[14]=heads[0]
    m[16]=np.roll(m[12],5);m[17]=np.roll(m[14],5)
    if l==25:m[20,32]=True
    if l==26:m[22,12]=True
    for i in [12,14,20,22]:m[i+1]=~m[i]
    m[24:]=m[:8]
    return m
def partition(t,att,mask,qkv,K,V,p,peer,h,old):
    # Replicate the current query and self KV for each of four versions of a read.
    # Five states use 20 temporary slots. 0,1 use all values; 2,3 isolate part V.
    arms=[4,5,8,9,10]
    idx=arms*4+[0]*12
    Q,A,W=[u[idx].contiguous() for u in qkv];W[10:20]=0
    moved=K[peer,:,p];value=V[peer,:,p]
    def patch(cut,a,w):
        for i in range(cut.start,min(cut.stop,20)):
            j=i-cut.start
            if (i//5)%2:a[j,:,:,p]=moved
            if i>=10:w[j].zero_()
            w[j,:,:,p]=value
    aux=tr.attend(t,att,mask,Q,A,W,K,V,change=patch)
    v0,v1,f0,f1=aux[:,:20].chunk(4,1)
    need(t.equal(h[:,4],v0[:,0]) and t.equal(h[:,5],v1[:,1]) and t.equal(h[:,8:11],v0[:,2:]),'paired reads')
    need(t.equal(v1[:,4],h[:,5]),'matched switch before arithmetic')
    F=f1.double()-f0.double();C=v1.double()-v0.double()-F
    h[:,8]=(v0[:,2].double()+F[:,2]).to(h.dtype)
    h[:,9]=(v0[:,3].double()+C[:,3]).to(h.dtype)
    h[:,10]=(v0[:,4].double()+F[:,4]+C[:,4]).to(h.dtype)
    # Check how many coordinates FP32 arithmetic alone would have changed.
    f32=f1[:,4].float()-f0[:,4].float()
    c32=v1[:,4].float()-v0[:,4].float()-f32
    rounded=(v0[:,4].float()+f32+c32).to(h.dtype)
    delta=(rounded.float()-h[:,10].float()).abs()
    need(t.equal(h[:,10],h[:,5]),'partition rejoined')
    # Diagnostics for the two matched anchor paths. All natural non-part keys cached except self.
    x=Q[:2].transpose(0,1).contiguous();key=K[:,:,p].contiguous()
    scores=(x.float().unsqueeze(3)@K[:,None].float().transpose(-1,-2)).squeeze(3)*att.scaling
    scores[:,:,:,-1]=(x.float()*A[:2].transpose(0,1).float()).sum(-1)*att.scaling
    scores=scores.masked_fill(~mask[:,:,-1:],-t.inf);scores[:,:,:,p]=-t.inf
    logother=scores.logsumexp(-1);weights=scores.softmax(-1)
    avg=(weights[:,:,:,None,:-1]@V[:,None,:,:-1].float()).squeeze(3)+weights[:,:,:,-1:]*W[:2].transpose(0,1).float()
    return dict(q=old.bits(x),partK=old.bits(key[:,::5]),partV=old.bits(V[:,::5,p]),
        logother=logother.cpu().numpy(),meanOther=avg.cpu().numpy(),
        H0=old.bits(v0[:,:2]),H1=old.bits(v1[:,:2]),F=F[:,:2].float().cpu().numpy(),
        count32=(delta!=0).sum(1).cpu().numpy(),max32=delta.amax(1).cpu().numpy())
def callback13(t,old,net,layer,l,Y,raw,K,V,mask,rot,p,peer,ref,bank,heads):
    j=len(bank);full=l-23
    if l==25:Y[:,1:24]=raw[peer,-1:]
    else:need(t.equal(Y[:,2],raw[peer,-1]),'entry')
    Y[:,full]=raw[peer,-1];Y[:,24:]=Y[:,:8]
    att=layer.self_attn;need(net.G==5 and abs(att.scaling-128**-.5)<1e-7,'architecture')
    switches=t.as_tensor(mask13(l,heads[j]),device='cuda')
    qkv=tr.terminal(t,net,layer,Y,rot)
    if l==26:
        qkv[0][18]=qkv[0][4];qkv[0][19]=qkv[0][5]
    changed=K[peer];val=V[peer]
    def patch(cut,a,w):
        a[:,:,:,p]=t.where(switches[cut,None,:,None],changed[None,:,:,p],a[:,:,:,p])
        for i in range(cut.start,cut.stop):
            k=i if i<24 else i-24
            if k==full:
                a[i-cut.start,:,:,p:63]=changed[:,:,p:63];w[i-cut.start,:,:,p:63]=val[:,:,p:63]
            elif k>=4 and k!=11:w[i-cut.start,:,:,p]=val[:,:,p]
    h=tr.attend(t,att,mask,*qkv,K,V,change=patch)
    data=partition(t,att,mask,qkv,K,V,p,peer,h,old)
    out=tr.step(t,layer,Y,h,l,[])
    need(t.equal(out[:,0],ref[:,-1]) and t.equal(out[:,full],ref[peer,-1]) and t.equal(out[:,24:],out[:,:8]) and t.equal(out[:,10],out[:,5]),'replay')
    if l==25:need(t.equal(out[:,18],out[:,5]) and t.equal(out[:,19],out[:,4]),'query controls')
    bank.append(data)
    return out
def compute13(q,d):
    t,old,log=gpu_entry(d)
    with t.inference_mode():
        net,states,meta=tr.init06(t,old,q,testrows(q))
        ids=t.as_tensor(np.load(T11/'donors.npy'),device='cuda')
        np.save(d/'donors.npy',t.stack([ids,ids^1],dim=1).cpu().numpy())
        heads={l:np.load(JD/f'b{l}.npz')['heads'] for l in [25,26]}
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
                donor=[rawhead[ids].repeat(1,8,1)]*3+[rawhead[ids^1].repeat(1,8,1)]
            with net.block(l) as layer:
                att=layer.self_attn
                for j,(mask,rot) in enumerate(meta):
                    raw=states[j];sl=slice(j*8,j*8+8)
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    if l<25:continue
                    _,K,V=net.qkv(layer,raw,rot)
                    if l<=26:
                        ends[j]=callback13(t,old,net,layer,l,ends[j],raw,K,V,mask,rot,int(part[j*8]),peer,states[j],bank,heads[l])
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
                            put(h,l,donor[i][sl])
                        x=tr.pack(t,y)+att.o_proj(tr.pack(t,h))
                        val=mlp(t,layer,x,l,na[i])[:,:32].contiguous()
                        if i==0 and l<39:need(t.equal(val[:,0],states[j][:,-1]),'natural')
                        ns[i][j]=val.cpu()
                if bank:
                    np.savez(d/f'b{l}.npz',**{k:np.concatenate([v[k] for v in bank]) for k in bank[0]})
                if l>=28:
                    layer.float()
                    for i in range(4):
                        ys[i]=advance(t,net,layer,ys[i].cuda(),meta,cache,l,None if donor is None else donor[i],fp[i]).cpu()
                        need(t.isfinite(ys[i]).all(),'finite')
                    cache.clear()
                if l==34:np.savez(d/'units.npz',native=combine(t,na),tail32=combine(t,fp))
                if l%4==0 or l>=24:log('B'+str(l),l+1,41)
        del states
        finish12(d,t,net,ns,ys);log('done',41,41)
def anchors13():
    e={}
    for f in ['units','scores']:
        z=np.load(D13/(f+'.npz'));y=np.load(JD/(f+'.npz'));cross=np.load(D11/(f+'.npz'))
        for m in ['native','tail32']:
            u=z[m];v=y[m]
            dif=[]
            dif.append(abs(u[:,[0,1,2,3,4,5],:,:15]-v[:,[0,1,2,3,CONDITIONS.index('PV'),CONDITIONS.index('PKV')],:,:15]).max())
            dif.append(abs(u[:,10,:,:15]-u[:,5,:,:15]).max())
            dif.append(abs(u[:,24,:2,:15]-cross[m][:,2:4,:15]).max())
            e[f+m]=float(max(dif))
            need(e[f+m]<(1e-12 if m=='native' else 1e-4) and np.isfinite(u).all(),'anchors '+str(e))
    return e
def fixture13():
    for l in [25,26]:
        for h in np.load(JD/f'b{l}.npz')['heads']:
            m=mask13(l,h)
            for i in [12,14,20,22]:
                need((m[i]!=m[i+1]).all(),'rest')
            need(m[12].sum()==5 and m[14].sum()==1 and m[20].sum()==int(l==25) and m[22].sum()==int(l==26),'head counts')
            need((m[18]==m[5]).all() and (m[19]==m[7]).all() and (m[24:]==m[:8]).all(),'query/alias')
            need(m[6].all()==(l==25) and m[7].all()==(l==26) and (m[6]!=m[7]).all(),'layer')
    print(parent.now(),'masks verified',flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['local','check']);a=ap.parse_args().action
    q=check13();plan=plan13(q);fixture13()
    if a=='local':
        R13.mkdir(parents=True,exist_ok=True);b.host.freeze(R13/'offline_plan.json',plan)
        print(parent.now(),'frozen',digest(plan),flush=True)
        with GpuLease():
            D13.mkdir();os.environ.update(AI2050_TEST_WORK_DIR=str(D13))
            ix=dict(start=parent.now(),state='failed',plan=digest(plan))
            try:
                compute13(q,D13);ix['anchors']=anchors13();ix['state']='completed'
            except BaseException:
                ix['error']=traceback.format_exc();raise
            finally:
                ix.update(files=src.inventory(D13),end=parent.now());save(D13/'index.json',ix)
    need(valid13(q)['anchors']==anchors13(),'verify');print(parent.now(),anchors13(),file_sha(D13/'index.json'))
if __name__=='__main__':main()
