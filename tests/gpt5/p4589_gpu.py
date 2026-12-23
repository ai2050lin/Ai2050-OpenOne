from p4589_pool import *
from p4582_dev import initial82
import torch as t
import torch.nn.functional as F
TAPS=[8,12,19]
AR=['full','plus','minus','noG','noS','cut','self','alias','wrong','near','roll']
def launch(stage):
    setup();p=initial82(stage);test=stage.startswith('test')
    need(ix['snapshot']==p['snapshot']and ix['choices']==p['choices'],'model')
    p.update(phase=4589,parent=sha(P/'p4588/final.json'))
    p['design']=dict(panel=sha(D/'panel.json'),protocol=sha(D/'protocol.md'),arms=AR if test else AR[:3],tap=TAPS,
        seal=sha(D/'seal.json')if test else None,offline=True,precision='FP32',step=.05)
    if test:
        for f,h in jsonread(D/'seal.json')['files'].items():check(D/f,h)
    for f in Path(__file__).parent.glob('p4589_*.py'):p['code'][f.name]=sha(f)
    p['environment'].update(remainingMiB=4096)
    b.gpu.__globals__['D']=D
    b.gpu(p,compute,test)
@t.inference_mode()
def compute(p,d,test):
    _,old,log=b.entry(d);doc=jsonread(D/'panel.json')
    check(D/'panel.json',p['design']['panel'])
    rows=doc['rows'][int(test)];n=len(rows)
    W=max(len(r['ids'])for r in rows)
    ten=lambda a:t.tensor(a,device='cuda')
    ids=ten([r['ids']+[0]*(W-len(r['ids']))for r in rows])
    a,e,split=ten([[r['start'],r['end'],r['split']]for r in rows]).T
    pos=t.arange(W,device='cuda')[None]
    G=(pos>=a[:,None])&(pos<(a+split)[:,None]);S=(pos>=(a+split)[:,None])&(pos<e[:,None])
    name=G|S;at=e[:,None]+t.arange(7,device='cuda')
    loc=a[:,None]+t.arange(11,device='cuda');valid=loc<e[:,None];loc=loc.clamp_max(W-1)
    need(bool((valid.sum(1)==name.sum(1)).all()),'span')
    I=t.arange(n,device='cuda')
    net=old.Stream(p['snapshot']);net.net.requires_grad_(False)
    t.set_float32_matmul_precision('highest')
    net.net.model.norm.float();hues=p['choices']
    colors=net.net.lm_head.weight[ten(sum(hues,[]))].float().contiguous()
    net.net.lm_head.to_empty(device='meta')
    x=net.net.model.embed_tokens(ids).float().contiguous()
    if not test:
        allids=sorted({k for rr in doc['rows']for r in rr for k in r['ids']})
        np.savez(d/'emb.npz',ids=allids,x=net.net.model.embed_tokens(ten(allids)).float().cpu().numpy())
    net.net.model.embed_tokens.to_empty(device='meta')
    angle=net.rope(x[:1],pos)
    states={'full':x}
    if test:
        rev={}
        for target,_,wrong in doc['triples']:
            rev[target]=wrong
            if wrong not in rev:rev[wrong]=target
        for target,_,wrong in doc['triples']:rev[target]=wrong
        keys={(r['id'],r['form'],r['frame']):i for i,r in enumerate(rows)}
        use=ten([i for i,r in enumerate(rows)if r['id']in rev])
        donors={}
        for arm in ['self','alias','wrong','near','roll']:
            donors[arm]=ten([keys[(rev[r['id']]if arm in ['wrong','near']else r['id'],r['form']^int(arm in ['alias','wrong']),r['frame'])]for r in rows if r['id']in rev])
        need(bool(t.equal(donors['self'],use)),'donor order')
        np.savez(d/'donors.npz',use=use.cpu().numpy(),**{k:v.cpu().numpy()for k,v in donors.items()})
    def qkv(L,h):
        u=L.input_layernorm(h);att=L.self_attn
        q=att.q_norm(att.q_proj(u).view(len(h),W,40,128))
        k=att.k_norm(att.k_proj(u).view(len(h),W,8,128))
        q,k=net.rotate(q.transpose(1,2),k.transpose(1,2),*angle)
        v=att.v_proj(u).view(len(h),W,8,128)
        return q,k,v
    def warp(v,idx,src,arm):
        if arm=='self':return v[idx]
        if arm=='roll':return v[idx].roll(37,-1)
        frac=(pos-a[idx,None]).float()/(e[idx]-a[idx]-1).clamp_min(1)[:,None]
        frac=t.where((e[idx]-a[idx])[:,None]==1,.5,frac).clamp(0,1)
        j=a[src,None]+frac*(e[src]-a[src]-1)[:,None]
        u=t.lerp(v[src[:,None],j.floor().long()],v[src[:,None],j.ceil().long()],(j-j.floor())[...,None,None])
        norm=lambda x:((x.square().sum((-2,-1))*name[idx]).sum(1)).sqrt()
        out=u*(norm(v[idx])/norm(u).clamp_min(1e-12))[:,None,None,None]
        need(bool(t.allclose(norm(out),norm(v[idx]),rtol=1e-5,atol=1e-5)),'energy')
        return out
    for l in range(40):
        if l==8:
            states.update(plus=x.clone(),minus=x.clone())
            if test:states.update({k:x[use]for k in AR[3:]})
        grab=l in TAPS
        if grab:V=[];A=[]
        with net.block(l)as L:
            L.float().requires_grad_(False)
            if test and 8<=l<20:
                vv=t.cat([qkv(L,h)[2]for h in x.split(32)])
            for arm,h in states.items():
                for i in range(0,len(h),32):
                    sl=slice(i,i+32);idx=(I if arm in AR[:3]else use)[sl]
                    u=h[sl];q,k,v=qkv(L,u)
                    k=k.repeat_interleave(5,1)
                    if grab and arm=='full':
                        raw=v[t.arange(len(u),device='cuda')[:,None],loc[idx]]
                        V.append((raw*valid[idx,:,None,None]).cpu().numpy())
                        qq=q.transpose(1,2)[t.arange(len(u),device='cuda')[:,None],at[idx]].transpose(1,2)
                        logits=(qq@k.transpose(2,3))*L.self_attn.scaling
                        alpha=logits.masked_fill(pos[:,None,None,:]>at[idx,None,:,None],-t.inf).softmax(-1)
                        A.append((alpha.gather(-1,loc[idx,None,None,:].expand(-1,40,7,-1))*valid[idx,None,None,:]).cpu().numpy())
                    def sd(w):return F.scaled_dot_product_attention(q,k,w.transpose(1,2).repeat_interleave(5,1),is_causal=True)
                    z=sd(v)
                    if 8<=l<20 and arm!='full':
                        if arm in ['plus','minus','noG','noS','cut']:
                            m={'noG':G,'noS':S}.get(arm,name)
                            w=v*(1+{'plus':.05,'minus':-.05}.get(arm,-1.)*m[idx,:,None,None])
                        else:
                            w=t.where(name[idx,:,None,None],warp(vv,idx,donors[arm][sl],arm),v)
                        z=t.where((pos>=e[idx,None])[:,None,:,None],sd(w),z)
                    z=u+L.self_attn.o_proj(z.transpose(1,2).reshape_as(u))
                    h[sl]=z+L.mlp(L.post_attention_layernorm(z))
        if grab:np.savez(d/f'B{l}.npz',v=np.concatenate(V),a=np.concatenate(A),valid=valid.cpu().numpy())
        if l%2==1:log(f'B{l}',l+1,41)
    out={}
    for arm,h in states.items():
        idx=I if arm in AR[:3]else use
        end=net.net.model.norm(h[I[:len(idx)],e[idx]+6])
        z=F.linear(end,colors)
        out[arm]=t.stack([u.logsumexp(-1)for u in z.split(list(map(len,hues)),dim=1)],1).cpu().numpy()
        if arm=='full':final=end
    if test:
        drift=abs(out['full'][use.cpu().numpy()]-out['self']).max();print('replay',drift)
        need(drift<.0002,'self')
    need(all(np.isfinite(z).all() for z in out.values()),'scores')
    net.load('lm_head')
    w=net.net.lm_head.weight.float()
    out['top']=t.cat([F.linear(z,w).argmax(1)for z in final.split(32)]).cpu().numpy()
    np.savez(d/'scores.npz',**out)
    log('done',41,41)
if __name__=='__main__':launch(sys.argv[-1])
