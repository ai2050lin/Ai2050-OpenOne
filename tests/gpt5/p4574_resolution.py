"""Precision sensitivity. Exact same BF16 B12 state, FP32 B13 onward for all 42 arms."""
from p4574_single import *
def tail(t,net,L,x,angle,visible):
    # All arms share ONLY the causal prefix through name end. Keep 7 distinct suffix queries per arm.
    q,k,v=net.qkv(L,x,angle)
    pre=32
    def split(h):return h[:,:,pre:].reshape(8,40,42,7,128)
    scale=L.self_attn.scaling
    sp=(q[:,:,pre:]@k[:,:,:pre].transpose(-1,-2)).reshape(8,40,42,7,pre)
    ss=split(q)@split(k).transpose(-1,-2)
    alpha=(t.cat((sp,ss),-1)*scale).masked_fill(~visible,-t.inf).softmax(-1)
    prior=alpha[:,:,:,:,:pre].flatten(2,3)@v[:,:,:pre]
    suffix=(alpha[:,:,:,:,pre:]@split(v)).flatten(2,3)
    preout=t.nn.functional.scaled_dot_product_attention(q[:,:,:pre],k[:,:,:pre],v[:,:,:pre],is_causal=True,scale=scale)
    y=x+L.self_attn.o_proj(t.cat((preout,prior+suffix),2).transpose(1,2).reshape_as(x))
    return y+L.mlp(L.post_attention_layernorm(y))

def resolution(p,d):
    _,rows=b.inputs()
    ker=b.kernel();ids=np.flatnonzero(np.repeat(ker['fold']>=3,4))
    f=np.load(FIRST/'field.npz')
    sel=f['units'][12]
    t,old,log=b.entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        batches,m,rot=b.packed(t,net,old,[rows[i]for i in ids])
        heads=[net.net.lm_head.weight[g].float() for g in net.hues]
        net.net.model.embed_tokens.to_empty(device='meta')
        net.net.lm_head.to_empty(device='meta')
        t.cuda.empty_cache()
        log('ready',1,42)
        for l in range(40):
            with net.block(l) as L:
                if l>12:L.float()
                if l==12:
                    W=L.mlp.down_proj.weight[:,sel].float().T
                    rec=t.tensor(f['rec'][12],device='cuda')
                    z=rec[:,:,0];a=rec[ids,:16]
                    move=z[ids,:,None]*W
                    size=move.norm(dim=-1,keepdim=True)
                    single=move.clone()
                    single[:,16:]*=size[:,:16]/size[:,16:].clamp_min(1e-20)
                    off=z[ids,:16]@W[:16];ctrl=z[ids,16:]@W[16:]
                    ctrl*=off.norm(dim=1,keepdim=True)/ctrl.norm(dim=1,keepdim=True).clamp_min(1e-20)
                    pair=a[:,:,1:7].sum(-1).sigmoid()*a[:,:,3:5].sum(-1)*a[:,:,9:11].sum(-1)
                    wrong=ker['wrong'][ids//4]*4+ids%4
                    shifts=[off*0,-off,-ctrl,*[(z[j,:16]-z[ids,:16])@W[:16]for j in (ids^1,ids^2,wrong^2)],-move[:,0],-pair@W[:16],-off.roll(113,1)]
                    delta=t.cat([t.stack(shifts,1),-single,off[:,None]*0],1)
                for j,r in enumerate(batches):
                    s,k,ctx=r
                    if l>12:
                        r[0]=tail(t,net,L,s,*ctx)
                        continue
                    x=b.pad(t,s);q,K,V=net.qkv(L,x,rot)
                    att=b.masked_output(t,L,q,K,V,m)
                    post=x+L.self_attn.o_proj(att.transpose(1,2).reshape(8,64,5120))
                    n=L.post_attention_layernorm(post)
                    prod=L.mlp.act_fn(L.mlp.gate_proj(n))*L.mlp.up_proj(n)
                    y=post+L.mlp.down_proj(prod)
                    if l<12:r[0]=y[:,:s.shape[1]].contiguous();continue
                    at=k[:,6:7]+t.arange(7,device='cuda')
                    sl=slice(8*j,8*j+8)
                    need(t.equal(prod[ii,k[:,6]][:,sel].float(),z[ids[sl]]),'z')
                    suf=y[ii[:,None],at].float()[:,None].expand(-1,42,-1,-1).clone()
                    suf[:,:,0]+=delta[sl]
                    r[0]=t.cat((y[:,:32].float(),suf.flatten(1,2)),1)
                    ang=tuple(t.cat([v[:,:32],v[ii[:,None],at].repeat(1,42,1)],1).float()for v in rot)
                    vis=t.cat([(t.arange(32,device='cuda')<k[:,6:7])[:,None].expand(-1,7,-1),t.ones(7,7,device='cuda',dtype=t.bool).tril().expand(8,-1,-1)],-1)
                    r[2]=(ang,vis[:,None,None])
                if l==12:
                    del move,single,delta,shifts
                    t.cuda.empty_cache()
                log('B'+str(l),l+2,42)
        h=t.cat([r[0][:,38::7]for r in batches])
        del batches
        norm=net.net.model.norm.float()
        scores=t.stack([t.logsumexp(norm(h)@head.T,-1)for head in heads],2).cpu().numpy()
        np.savez(d/'resolution.npz',score=scores,ids=ids)
        need(np.isfinite(scores).all() and np.max(np.abs(scores[:,0]-scores[:,-1]))<1e-4 and np.max(np.abs(scores[:,6]-scores[:,9]))<1e-4,'replicate')
        log('saved',42,42)
if __name__=='__main__':
    p=plan74(sys.argv[-1])
    check(FIRST/'field.npz',jsonread(FIRST/'index.json')['files']['field.npz'])
    for name in ('p4574_single.py','p4574_resolution.py'):p['code'][name]=sha(Path(__file__).with_name(name))
    p['design'].update(arms=ARMS74+list(range(32))+['sham'],intervention='After flat BF16 damage, resolution diagnostic on same 704 evaluation prompts. Native BF16 through B12. Keep FP32 post-cut state and all following computation including projection using original BF16 parameter values. Same group and single criteria. Null and duplicate top1 score max error <1e-4. Report natural drift separately. Exploratory, never override native endpoint.',first=sha(FIRST/'index.json'))
    b.gpu.__globals__['D']=OUT
    b.gpu(p,resolution)
