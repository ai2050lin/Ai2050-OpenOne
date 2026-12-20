"""Read natural B28 prefixes and change only the answering token in two native heads and one MLP unit."""
import numpy as np
import p4476_cuda as base
from p4479_paths import HEAD,need,check_write
ARMS=['base','self']+[u+v for u in ['N','P'] for v in ['A','B','','Z','G','U','roll','near','ZR','only']]+[
    'valN','keyN','bothN','bothNZ','valP','keyP','bothP','bothOther','whole','wholeZ','wholeZR','bothNZR']
I={a:i for i,a in enumerate(ARMS)}
L=len(I)
def alignment(rows):
    mate=(np.arange(680)+340)%680
    for i,u in enumerate(rows):
        v=rows[mate[i]]
        need(u['field']!=v['field'] and u['noun']==v['noun'] and u['spans']==v['spans'] and
          len(u['ids'])==len(v['ids']) and [j for j,(a,b) in enumerate(zip(u['ids'],v['ids'])) if a!=b]==u['spans']['P'],'alignment')
    return mate
def cuda(d,q,nd,rd):
    t,old,log=base.n.runner(d,2700,12)
    t.backends.cuda.matmul.allow_tf32=False
    rows=q['cases'];length=len(rows)
    need(length==680 and L==len(ARMS)<=64,'size')
    mate=alignment(rows)
    def bf(a):return t.from_numpy(np.array(a)).view(t.bfloat16).cuda()
    def pack(x):return t.nn.functional.pad(x.transpose(0,1).contiguous(),(0,0,0,64-L))
    def unpack(x):return x[:,:L].transpose(0,1).contiguous()
    with t.inference_mode():
        net=old.Stream(q['snapshot']);net.hues=q['design']['choices']
        prefix=np.load(rd/'prefix.npy',mmap_mode='r')
        states=[bf(prefix[i:i+8]) for i in range(0,length,8)];del prefix
        meta=[old.inputs(net,rows[i:i+8])[1:3] for i in range(0,length,8)]
        ends=[x[:,-1][None].expand(L,-1,-1).contiguous() for x in states]
        reg=t.from_numpy(np.load(rd/'roles.npy')).cuda()
        for l in range(28,40):
            check_write(d,2**30);keep={}
            def store(key,val):keep.setdefault(key,[]).append(val.clone().contiguous())
            with net.block(l) as layer:
                att=layer.self_attn;mlp=layer.mlp
                if l in HEAD:
                    h=HEAD[l];sub=slice(h*128,(h+1)*128)
                    fv=np.load(rd/f'qkv{l}.npz')
                    dk=bf(fv['k'][mate]);dv=bf(fv['v'][mate])
                    peer=bf(np.load(nd/f'main_{l}.npz')['head'][mate,:128])
                    W=att.o_proj.weight[:,(h+1)*128:(h+2)*128].float()
                for j,(mask,rot) in enumerate(meta):
                    ix=slice(8*j,8*j+8);raw=states[j];Y=ends[j]
                    if l<39:states[j]=old.apply(layer,raw,mask,rot)
                    Q,K,V=net.qkv(layer,raw,rot)
                    last=net.qkv(layer,pack(Y),tuple(v[:,-1:].expand(-1,64,-1) for v in rot))
                    q1,k1,v1=[x[:,:,:L].permute(2,0,1,3) for x in last]
                    if l in HEAD:
                        label='A' if l==28 else 'B';region=reg[ix]
                        N=region==2;P=region==3
                        patches={'valN':(N,'v'),'keyN':(N,'k'),'bothN':(N,'kv'),'bothNZ':(N,'kv'),
                            'bothNZR':(N,'kv'),'valP':(P,'v'),'keyP':(P,'k'),'bothP':(P,'kv'),'bothOther':(region==1,'kv')}
                    pieces=[]
                    for beg in range(0,L,8):
                        end=min(L,beg+8);size=end-beg;cut=slice(beg,end)
                        def kv(z,y,which):
                            buf=z[None].expand(size,-1,-1,-1,-1).clone()
                            buf[:,:,:,-1]=y[cut]
                            if l in HEAD:
                                donor=(dk if which=='k' else dv)[ix]
                                for bidx in range(beg,end):
                                    name=ARMS[bidx];target=buf[bidx-beg,:,h]
                                    if name in patches:
                                        region0,choice=patches[name]
                                        if which in choice:target.copy_(t.where(region0[:,:,None],donor,target))
                                    if which=='v':
                                        for u,sel in [('N',N),('P',P)]:
                                            if name in [u+label,u,u+'Z',u+'G',u+'U',u+'ZR']:
                                                target.masked_fill_(sel[:,:,None],0.)
                            return buf.flatten(0,1)
                        a=kv(K,k1,'k');v=kv(V,v1,'v')
                        qx=q1[cut].flatten(0,1)[:,:,None].expand(-1,-1,64,-1).contiguous()
                        o=t.nn.functional.scaled_dot_product_attention(qx,a,v,attn_mask=mask.repeat(size,1,1,1),scale=att.scaling)
                        pieces.append(o[:,:,-1].reshape(size,8,5120).contiguous())
                        del a,v,qx,o
                    heads=t.cat(pieces)
                    if l in HEAD:
                        for key in ['whole','wholeZ','wholeZR']:heads[I[key],:,sub]=peer[ix]
                        heads[I['self'],:,sub]=heads[0,:,sub]
                        store('heads',heads[:,:,sub].transpose(0,1))
                    O=att.o_proj(pack(heads))
                    if l in HEAD:
                        qk=(Q[:,h+1,-1:].float()@K[:,h+1].float().transpose(1,2))*att.scaling
                        prob=qk.masked_fill(region[:,None,:]==0,-t.inf).softmax(-1)
                        zO=O[:,:L].transpose(0,1)
                        for u,sel in [('N',N),('P',P)]:
                            ref=0 if l==28 else I[u+'A']
                            effect=zO[I[u]].float()-zO[ref].float()
                            near=-((prob*sel[:,None,:])@V[:,h+1].float())[:,0]@W.T
                            norm=effect.norm(dim=1,keepdim=True)
                            scale=near*norm/near.norm(dim=1,keepdim=True).clamp_min(1.e-15)
                            sizes=[norm[:,0]]
                            for tag,delta in [('roll',effect.roll(1,-1)),('near',scale)]:
                                cell=zO[I[u+tag]];orig=cell.float()
                                cell.copy_((orig+delta).to(cell.dtype))
                                sizes.append((cell.float()-orig).norm(dim=1))
                            store(u+'dose',t.stack(sizes,1))
                    mid=layer.post_attention_layernorm(pack(Y)+O)
                    if l==34:
                        G=mlp.gate_proj(mid);U=mlp.up_proj(mid);col=9998
                        for tag,x in [('gate',G),('up',U)]:store(tag,x[:,:L,col])
                        store('x',mid[:,:L])
                        for u in ['N','P']:
                            G[:,I[u+'G'],col]=G[:,0,col]
                            U[:,I[u+'U'],col]=U[:,0,col]
                        z=mlp.act_fn(G)*U;prod=z[:,:L,col]
                        for u in ['N','P','bothN','whole']:prod[:,I[u+'Z']]=prod[:,0]
                        for u in ['N','P']:prod[:,I[u+'only']]=prod[:,I[u]]
                        prod[:,I['self']]=prod[:,0]
                        store('z',prod)
                        M=mlp.down_proj(z)
                        for u in ['N','P','bothN','whole']:
                            v=M[:,I[u+'ZR']];start=v.float()
                            delta=M[:,I[u+'Z']].float()-M[:,I[u]].float()
                            v.copy_((start+delta.roll(1,-1)).to(v.dtype))
                            store(u+'dose',t.stack([delta.norm(dim=1),(v.float()-start).norm(dim=1)],1))
                    else:M=mlp(mid)
                    ends[j]=unpack(pack(Y)+O+M)
                out=t.cat(ends,1).transpose(0,1).contiguous()
                np.save(d/f'base{l+1}.npy',old.bits(out[:,:2]))
                if keep:np.savez(d/f'block{l}.npz',**{k:(t.cat(y).cpu().numpy() if k.endswith('dose') else old.bits(t.cat(y))) for k,y in keep.items()})
            log('B'+str(l),l-27,13)
        del states,ends
        np.save(d/'scores.npy',base.util.logits(t,net,out));log('done',13,13)
