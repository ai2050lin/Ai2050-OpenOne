"""CUDA BF16 streamed Qwen3. All 32 arms at the last real prompt position. Immutable common prefix."""
import p4524_base
import p4530_base as old30
from p4540_base import *
import traceback
from threadpoolctl import threadpool_limits

def terminal(t,net,layer,E,x,mask,rot,last):
    # Native [8,64] GEMM size, recipient-specific RoPE. No keys after the receiver are visible.
    idx=t.arange(8,device=x.device)
    def pad(u):return t.nn.functional.pad(u.contiguous(),(0,0,0,32))
    angles=tuple(a[idx,last][:,None].expand(-1,64,-1) for a in rot)
    Q,K,V=net.qkv(layer,pad(E),angles)
    _,K0,V0=net.qkv(layer,x,rot)
    A=layer.self_attn
    pieces=[]
    for s in range(0,32,8):
        def prepare(tensor,one):
            v=tensor[None].expand(8,-1,-1,-1,-1).clone()
            v[:,idx,:,last,:]=one[:,:,s:s+8].permute(0,2,1,3)
            return v.flatten(0,1)
        a=prepare(K0,K);b=prepare(V0,V)
        q=Q[:,:,s:s+8].permute(2,0,1,3).flatten(0,1)[:,:,None,:].expand(-1,-1,64,-1).contiguous()
        out=t.nn.functional.scaled_dot_product_attention(q,a,b,attn_mask=mask.repeat(8,1,1,1),scale=A.scaling)
        h=out.view(8,8,40,64,128)[:,idx,:,last,:]
        pieces.append(h.reshape(8,8,5120).contiguous())
        del a,b,q,out
    return t.cat(pieces,1)

def packed(t,x):return t.nn.functional.pad(x.contiguous(),(0,0,0,32))

def roll(t,sent,clean,ref,target,measures):
    # Rotate the genuine local update in residual coordinates, without extrapolating the magnitude.
    diff=sent[:,ref].float()-clean[:,ref].float()
    sent[:,target]=(clean[:,target].float()+diff.roll(1,1)).to(sent.dtype)
    measures.append(t.stack([diff.norm(dim=1),(sent[:,target].float()-clean[:,target].float()).norm(dim=1)],1))

def step(t,l,layer,E,h,orig,ctrl,details):
    A=layer.self_attn
    if l in HEAD:
        k=HEAD[l];s=slice(128*k,128*(k+1));ss=slice(128*ctrl[l],128*(ctrl[l]+1))
        old=A.o_proj(packed(t,h))[:,:32]
        h[:,[1,2 if l==28 else 3,13,14,15,16,17,23,24,25,26,27,28,29],s]=0
        h[:,9,ss]=0
        h[:,31,s]=0
        h[:,31,s]=orig
        h=A.o_proj(packed(t,h))[:,:32]
        roll(t,h,old,1,11,details)
    else:h=A.o_proj(packed(t,h))[:,:32]
    M=layer.mlp;u=E+h;m=layer.post_attention_layernorm(packed(t,u))
    if l not in [31,32,33,34]:return u+M(m)[:,:32]
    z=M.act_fn(M.gate_proj(m))*M.up_proj(m)
    if l==34:
        k=9998
        details.append(z[:,:32,k].float().clone())
        z[:,8,k]=0
        z[:,25,k]=orig
        z[:,31,k]=0
        z[:,31,k]=orig
        return u+M.down_proj(z)[:,:32]
    k=Z[l];c=ctrl[l]
    clean=M.down_proj(z)[:,:32]
    pieces=orig[:,:6]
    details.append(t.stack([z[:,0,k],z[:,1,k],z[:,13,k],z[:,14,k],z[:,15,k]],1).float())
    z[:,[4,l-26],k]=0
    z[:,10,c]=0
    z[:,13:18,k]=pieces[:,:5]
    z[:,18:23,k]=pieces[:,:5]
    z[:,24,c]=orig[:,6]
    z[:,l-5,k]=pieces[:,0]
    z[:,29:31,k]=pieces[:,5,None]
    z[:,31,k]=0
    z[:,31,k]=pieces[:,0]
    sent=M.down_proj(z)[:,:32]
    roll(t,sent,clean,4,12,details)
    roll(t,sent,clean,13,23,details)
    details.append((sent[:,[13,14,15,16,17,24]].float()-clean[:,[13,14,15,16,17,24]].float()).norm(dim=2))
    return u+sent

def scores(t,net,ends,log,d,n):
    allout=[];top=[];kl=[]
    for i,E in enumerate(ends):
        # 64 rows per unembedding call, identical to the historical scorer.
        raw=net.logits(E.reshape(4,64,-1)).view(8,32,-1).float()
        vals=t.stack([t.logsumexp(raw[...,k],-1) for k in net.hues],2)
        v,k=raw.topk(2,-1);den=t.logsumexp(raw,2,keepdim=True)
        allout.append(t.cat([vals,k.float(),v,den],-1).cpu().numpy())
        lp=raw-den
        kl.append((lp[:,:1].exp()*(lp[:,:1]-lp)).sum(2).cpu().numpy())
        del raw,lp
        if (i+1)%100==0:log('vocab',i+1,len(ends))
    np.savez(d/'scores.npz',scores=np.concatenate(allout)[:n],kl=np.concatenate(kl)[:n])

def compute(plan,d):
    q=read(source(4531,'material','questions.json'));ids=[r['qid']for r in plan['items']]
    n=len(ids);padded=ids+ids[:(-n)%8]
    S=np.load(source(4531,'material','panel.npz'))['origin'][ids]
    rows=[q[i]for i in padded]
    table=np.array(plan['donors']);table=np.where(table<0,np.arange(n)[:,None],table)
    table=np.vstack([table,table[:len(rows)-n]])
    ctrl=controls()
    t,old,log=old30.gpu_entry(d,seconds=2400)
    with t.inference_mode():
        net=old.Stream(plan['snapshot']);net.hues=plan['choices']
        require(net.H==40 and net.width==5120 and len(net.layers)==40,'architecture')
        hs=[];pos=[];ii=t.arange(8,device='cuda')
        for j in range(0,len(rows),8):
            batch=[dict(v,ids=v['ids']+[int(net.cfg.pad_token_id or 0)]*(64-len(v['ids'])))for v in rows[j:j+8]]
            x,mask,rot,k=old.inputs(net,batch);hs.append(x);pos.append(k[:,-1])
        require(t.equal(mask,t.ones(64,64,dtype=t.bool,device='cuda').tril().expand_as(mask)),'causal')
        donor=t.tensor(table,device='cuda')
        matched=[];traces={};deltas={}
        for l in range(41):
            check_write(d,4*2**30)
            if l in (0,27,28,30,31,32,33,34,35,39,40):
                base=t.cat([x[ii,z]for x,z in zip(hs,pos)])[:n]
                bits=old.bits(base);ref=old30.fetch30(S,l,3)
                require(np.array_equal(bits,ref),'old native boundary '+str(l)+' bad cells '+str((bits!=ref).sum()))
                matched.append(l)
                if l==28:ends=[x[ii,z][:,None].repeat(1,32,1)for x,z in zip(hs,pos)]
                if l in (34,35,40):
                    E=t.cat(ends)[:n]
                    if l==34:
                        require(t.equal(E[:,0],E[:,8]),'late sentinel')
                        w=t.tensor(np.load(source29())['answer34_W'][[61,62]],dtype=t.float64,device='cuda')
                        traces['selector']=(t.nn.functional.normalize(E[:12].double(),dim=-1)@w.T).cpu().numpy()
                        traces['jasmine_h34']=old.bits(E[:12])
                    if l==40:np.save(d/'h40.npy',old.bits(E))
                    del E
            if l==40:break
            with net.block(l)as layer:
                if l<28:
                    for j,x in enumerate(hs):hs[j]=old.apply(layer,x,mask,rot)
                else:
                    # Read all clean donors BEFORE any suffix operation. Keep the same layer resident.
                    orig=None;parts=[];seen=[]
                    def capture(mod,args):
                        z=args[0][ii,last]
                        if l in HEAD:parts.append(z[:,128*HEAD[l]:128*(HEAD[l]+1)].contiguous())
                        elif l in Z:parts.append(z[:,[Z[l],ctrl[l]]].contiguous())
                        else:parts.append(z[:,9998].contiguous())
                    mod=layer.self_attn.o_proj if l in HEAD else layer.mlp.down_proj
                    hook=mod.register_forward_pre_hook(capture)if l in [28,30,31,32,33,34]else None
                    try:
                        for j,x in enumerate(hs):
                            last=pos[j]
                            if hook is None:continue
                            seen.append(old.apply(layer,x,mask,rot))
                    finally:
                        if hook is not None:hook.remove()
                    if parts:
                        orig=t.cat(parts)
                        if l in Z:orig=t.cat([orig[donor,0],orig[:,1,None]],1)
                        traces['clean'+str(l)]=old.bits(orig[:n])
                    small=[]
                    for j,x in enumerate(hs):
                        last=pos[j];E=ends[j];detail=[]
                        h=terminal(t,net,layer,E,x,mask,rot,last)
                        val=None if orig is None else orig[8*j:8*j+8]
                        y=step(t,l,layer,E,h,val,ctrl,detail)
                        new=seen[j]if seen else old.apply(layer,x,mask,rot)
                        require(t.equal(y[:,0],new[ii,last])and t.equal(y[:,31],new[ii,last])and t.equal(y[:,18],new[ii,last]),'arm self '+str((l,j)))
                        hs[j]=new;ends[j]=y
                        if detail:small.append(detail)
                        if l==28 and j==0:log('first native terminal replay',29,41)
                    if small:
                        for k,cols in enumerate(zip(*small)):deltas[f'L{l}_{k}']=t.cat(cols).cpu().numpy()[:n]
                    seen.clear()
                if l%3==0 or l>=27:log('B'+str(l),l+1,41)
        del hs
        np.savez(d/'detail.npz',**deltas,**traces)
        scores(t,net,ends,log,d,n)
        save(d/'replay.json',dict(boundaries=matched,rows=n,arms=len(ARMS),clean=True,reinsert=True))
        log('done',41,41)

def source29():
    loc=BASE/'p4529/selectors/local'
    require(sha(loc/'panel.npz')==read(loc/'index.json')['files']['panel.npz'],'external QR')
    return loc/'panel.npz'

def run():
    mode,run=sys.argv[1:];require(mode in ['pilot','eval']and run.isalnum(),'arguments')
    root=R/run;d=root/'local'
    print(now(),mode,run,'preflight',flush=True)
    p=prereg(mode)
    if mode=='eval':
        x=read(R/'advance.json');require(x['runEval'] and x['cuda']==sha(Path(__file__)),'pilot gate')
        p['advance']=sha(R/'advance.json')
    require(not root.exists(),'new run only')
    d.mkdir(parents=True)
    save(root/'offline_plan.json',p)
    state=dict(start=now(),plan=sha(root/'offline_plan.json'),provenance=p['provenance'],state='running')
    save(d/'index.json',state)
    try:
        with old30.GpuLease(),threadpool_limits(limits=3):
            os.environ.update(AI2050_TEST_WORK_DIR=str(d),USE_PYTORCH_KERNEL_CACHE='0')
            compute(p,d)
        state['state']='completed'
    except BaseException:
        state.update(state='failed',error=traceback.format_exc())
        raise
    finally:
        state.update(end=now(),files={v.name:sha(v)for v in d.iterdir()if v.name!='index.json'})
        save(d/'index.json',state)
if __name__=='__main__':run()
