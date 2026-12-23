"""P4552. Development-only head and MLP selection, paired interventions at B0..3."""
from p4552_base import *
from p4549_native import diagnostics
ARMS='F C b0 b1 b2 b3 b01 b12 b23 last inside M gate up M0 M1 M2 M3 endM preM wrongM H Hctrl unit amp V0 K0 KV0'.split()
CUT={'F':(), 'C':(0,1,2,3),'b0':(0,),'b1':(1,),'b2':(2,),'b3':(3,),'b01':(0,1),'b12':(1,2),'b23':(2,3)}
def entry(d):
    import torch as t,psutil,p4440_order as old
    from p4469_cuda import memory
    old.t=t;old.shared=memory;t.manual_seed(4552);t.set_float32_matmul_precision('highest')
    t.backends.cuda.matmul.allow_tf32=False;start=time.monotonic()
    require(psutil.virtual_memory().available>=9*2**30 and t.cuda.mem_get_info()[0]>=12*2**30,'quota')
    def log(label,i,n):
        sec=time.monotonic()-start
        msg=(f'{now()} {label} {i}/{n} elapsed_s={sec:.2f} ETA_s={round(sec*(n-i)/i,2) if i else None} '
             f'allocated_MiB={t.cuda.memory_allocated()/2**20:.1f} peak_MiB={t.cuda.max_memory_allocated()/2**20:.1f} '
             f'free_MiB={t.cuda.mem_get_info()[0]/2**20:.1f} shared_MiB={memory()} peak_host_MiB={psutil.Process().memory_info().peak_wset/2**20:.1f}')
        print(msg,flush=True)
        with (d/'output.log').open('a',encoding='utf8') as file:print(msg,file=file,flush=True)
        require(sec<2400 and t.cuda.mem_get_info()[0]>2**30 and psutil.virtual_memory().available>2**30,'resources')
        check_write(d,240*2**20)
    old.log=log;log('start',0,1)
    save(d/'runtime.json',dict(runtime=runtime.runtime_identity(),machine=t.cuda.get_device_name(),plan=sha(d.parent/'offline_plan.json'),
        receipt=None,offline=True,seed=4552,shared='IDXGIAdapter3 non-local',reserve_mib=240))
    return t,old,log

def masked_output(t,layer,q,k,v,m):
    return t.nn.functional.scaled_dot_product_attention(q,k,v,attn_mask=m,scale=layer.self_attn.scaling)

def parts52(layer,x,out):
    r=x+layer.self_attn.o_proj(out.transpose(1,2).reshape(8,64,5120))
    h=layer.post_attention_layernorm(r);m=layer.mlp
    g=m.act_fn(m.gate_proj(h));u=m.up_proj(h)
    return r,g,u
def select(t,net,layer,dev,w,mask,rot,ii):
    # O and down norms are used for ranking only. Rescue uses the unmodified BF16 unit values.
    o=layer.self_attn.o_proj.weight.float().reshape(5120,40,128).transpose(0,1)
    gram=o.transpose(1,2)@o
    norm=layer.mlp.down_proj.weight.float().square().sum(0)
    sums=[t.zeros((2,n),device='cuda')for n in (40,40,len(norm),len(norm))]
    for j,(x,p,block)in enumerate(dev):
        q,k,v=net.qkv(layer,x,rot)
        clean=masked_output(t,layer,q,k,v,mask);cut=masked_output(t,layer,q,k,v,block)
        r,g,u=parts52(layer,x,clean);a,b,c=parts52(layer,x,cut)
        y=r+layer.mlp.down_proj(g*u)
        if not j:require(t.equal(y,old_apply(layer,x,mask,rot)),'factorization replay')
        dev[j]=(y,p,block)
        last=p[:,5]
        dh=(clean.transpose(1,2)[ii,last].float()-cut.transpose(1,2)[ii,last].float()).transpose(0,1)
        energy=((dh@gram)*dh).sum(-1).T
        ar=t.arange(64,device='cuda')[None,None,:]
        raw=(q.transpose(1,2)[ii,last].float().unsqueeze(2)@k.float().transpose(2,3)).squeeze(2)*layer.self_attn.scaling
        att=raw.masked_fill(ar>last[:,None,None],-t.inf).softmax(-1)
        mass=(att*((ar>=p[:,4,None,None])&(ar<last[:,None,None]))).sum(-1)
        p0=(g[ii,last]*u[ii,last]).float();p1=(b[ii,last]*c[ii,last]).float()
        for total,arr in zip(sums,[energy,mass,(p0-p1).square()*norm,p0.square()*norm]):
            total.add_(arr.reshape(2,4,-1).mean(1),alpha=float(w[j]))
    h,a,u,base=[v.cpu().numpy()for v in sums]
    def top(x,n):return np.argsort(-x.min(0),kind='stable')[:n].tolist()
    H=top(h,4);ctrl=[]
    for k in H:ctrl.append(min((sum((a[:,k]-a[:,j])**2),j)for j in range(40)if j not in H+ctrl)[1])
    units=top(u,256);base[:,units]=-1;ref=top(base,256)
    return dict(H=H,Hctrl=ctrl,unit=units,amp=ref),[h,a,u,base]
def prepare(t,old,net,rows):
    hs,pos,m,rot=prep(t,old,net,rows)
    fields=[]
    for j,k in enumerate(pos.split(8)):
        x=hs[j];ban=make(t,m,k)[0]['inCue']
        fields.append((x,k,ban))
    return fields,m,rot
def collect(p,d,data,dev0):
    global old_apply
    t,old,log=entry(d);old_apply=old.apply
    heads=p['design']['heads'];grab={l:([i for i,(b,h,s)in enumerate(heads)if b==l],[h for b,h,s in heads if b==l])for l,h,s in heads}
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        require(len(dev0['items'])==144 and not set(v['family']for v in dev0['items'])&set(v['family']for v in data['items']),'dev families')
        dev,m,rot=prepare(t,old,net,dev0['rows'][:144*8])
        w=uniform(dev0['items'])
        fields,mask,rot=prepare(t,old,net,data['rows'])
        bundle=[];n=len(fields)
        for j,(x,k,ban)in enumerate(fields):
            width=max(len(v['ids'])for v in data['rows'][j*8:j*8+8])
            ar=t.arange(64,device='cuda')[None,:];end=(ar==k[:,5,None])
            target=(ar>=k[:,4,None])&(ar<=k[:,5,None])
            last=t.where(end[:,None,:,None],ban,mask)
            inside=t.where(end[:,None,:,None],mask,ban)
            bundle.append((k,ban,last,inside,target,end,begin(t,x,k),dict.fromkeys(ARMS,x[:,:width].contiguous())))
        del fields
        qk=t.full((n*8,len(ARMS),16,2),t.nan,device='cuda')
        records=[];traces=[];stats=[];selection=[];h12=[];log('prepared',1,41)
        for l in range(40):
            with net.block(l)as layer:
                if l<4:
                    chosen,scores=select(t,net,layer,dev,w,mask,rot,ii)
                    stats.append(scores);selection.append(chosen)
                    save(d/('B'+str(l)+'.json'),chosen)
                    which={}
                    for key,idx in chosen.items():
                        active=t.zeros(40 if key in ('H','Hctrl')else net.cfg.intermediate_size,dtype=t.bool,device='cuda')
                        active[idx]=True;which[key]=active
                    if l==3:del dev
                stage=[]
                for j,(k,ban,last,inside,target,end,idx,state) in enumerate(bundle):
                    terminal=[];extra=[]
                    for a,(key,small)in enumerate(state.items()):
                        x=pad(t,small)
                        if l<4:
                            if key in ('V0','K0','KV0'):
                                if l==0:
                                    # Change only what the last query reads from strictly preceding pieces.
                                    z=(target&~end)[:,None,:,None]
                                    otherK=t.where(z,k0[ii^1],k0) if 'K'in key else k0
                                    otherV=t.where(z,v0[ii^1],v0) if 'V'in key else v0
                                    tmp=masked_output(t,layer,q0,otherK,otherV,mask)
                                    out=t.where(end[:,None,:,None],tmp,o0)
                                    y=finish(t,layer,x,out)
                                else:y=old.apply(layer,x,mask,rot)
                            elif key in CUT and key not in ('F','C'):
                                y=old.apply(layer,x,ban if l in CUT[key]else mask,rot)
                            elif key in ('last','inside'):
                                y=old.apply(layer,x,last if key=='last'else inside,rot)
                            else:
                                q,h,v=net.qkv(layer,x,rot)
                                out=masked_output(t,layer,q,h,v,mask if key=='F'else ban)
                                if key in ('H','Hctrl'):
                                    out=t.where(which[key][None,:,None,None]&target[:,None,:,None],o0,out)
                                r,g,u=parts52(layer,x,out)
                                if key=='F':
                                    q0,k0,v0,o0,g0,u0=q,h,v,out,g,u
                                    extra.append(r[ii,k[:,5]])
                                if key=='gate':g=t.where(target[:,:,None],g0,g)
                                if key=='up':u=t.where(target[:,:,None],u0,u)
                                product=g*u
                                if key in ('unit','amp'):
                                    product=t.where(which[key][None,None,:]&target[:,:,None],g0*u0,product)
                                mlp=layer.mlp.down_proj(product)
                                if key=='F':m0=mlp
                                if key in ('M','M'+str(l),'endM','preM','wrongM'):
                                    use=end if key=='endM'else (target&~end if key=='preM'else target)
                                    mlp=t.where(use[...,None],m0[ii^1]if key=='wrongM'else m0,mlp)
                                y=r+mlp
                                if j==0 and key in ('F','C'):require(t.equal(y,old.apply(layer,x,mask if key=='F'else ban,rot)),'BF16')
                            if key in (['F','C','K0','V0','KV0']if l==0 else ['F','C']):extra.append(y[ii,k[:,5]])
                        elif l in grab:
                            out,g,_,_=diagnostics(t,net,layer,x,mask,rot,idx)
                            ids,which0=grab[l]
                            qk[8*j:8*j+8,a,ids,:]=g[:,which0,0,:]
                            y=finish(t,layer,x,out)
                        else:y=old.apply(layer,x,mask,rot)
                        if l==11:terminal.append(y[ii,k[:,5]])
                        state[key]=y[:,:small.shape[1]].contiguous()
                    if l<4:stage.append(t.stack(extra,1))
                    if l==11:
                        H=t.stack(terminal,1)
                        h12.append(H[:,0].clone())
                        z=H.float();diff=z-z[:,:1]
                        pair=z[::2]-z[1::2];gap=pair-pair[:,:1]
                        records.append(t.stack([diff[::2].square().sum(-1),diff[1::2].square().sum(-1),gap.square().sum(-1),pair.square().sum(-1)],-1))
                if l<4:traces.append(old.bits(t.cat(stage)))
                log('B'+str(l),l+1,41)
        result=dict(qk=qk.cpu().numpy(),local=t.cat(records).cpu().numpy(),h12=old.bits(t.cat(h12)))
        for l in range(4):result['B'+str(l)]=traces[l]
        for i,key in enumerate(['impact','mass','neurons','amplitude']):result[key]=np.stack([v[i]for v in stats])
        E=t.cat([t.stack([x[ii,k[:,-1]]for x in state.values()],1)for k,*_,state in bundle])
        result['score']=native_scores(t,net,E,log)
        result['fp']=np.concatenate([read8(t,net,x).cpu().numpy()for x in E.flatten(0,1).split(128)]).reshape(*E.shape[:2],11)
        size=sum(v.nbytes for v in result.values())
        require(size<225*2**20 and all(np.isfinite(v).all()for v in result.values()),'finite/size')
        log('saving',41,41);np.savez(d/'field.npz',**result)
        print('bytes',size,flush=True)
if __name__=='__main__':
    desc=dict(SPEC,cuda=True,arms=ARMS,heads=read(SRC51/'native/offline_plan.json')['design']['heads'],detail='B arrays contain F post-attention residual then F,C and additionally V0,K0,KV0 in B0 only. amplitude selected impact units masked -1. local h12 dimension2 stores pair squared error.')
    gpu(protocol('native',desc,['native']),collect,bench(),cases()['dev'])
