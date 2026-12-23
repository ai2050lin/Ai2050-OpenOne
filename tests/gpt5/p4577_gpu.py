"""P4577. Offline Qwen3 14B. Seven live suffix positions, two reference streams."""
from p4576_panel import *
HOME=P/'p4577'
PRE='54f70b29500d5eebaa7b006b2de727d953094cab6304f33f7f70f6193bdffea8'
ARMS=['self','span','late','K','V','KV','Q','QK','QKV','A','AV','rollV','newline','rest','final','prior','last','block']
def make():
    sub,rows,cases,*_=material()
    doc=jsonread(R/'causal1/offline_plan.json')['design']['selection']
    old=[]
    for a,c in zip(cases[::2],cases[1::2]):
        need(a['code']==c['code'] and a['form']==0 and c['form']==1,'pair')
        old.append(dict(id=a['code'],family=a['family'],genus=a['genus'],gold=a['gold'],
                        names=[a['name_text'],c['name_text']],token=[a['ids'][7:-7],c['ids'][7:-7]]))
    pl=old+doc['plants']
    tk=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    sets=[];frames=[]
    seen={tuple(x['ids'][18:-7])for x in rows[:1336]}
    need(len(pl)==len(set(x['id']for x in pl))==580 and len({tuple(t)for x in pl for t in x['token']})==1160,'unique')
    gg={x['genus']for x in sub}
    out=rows[0]['ids'][-7:]
    for frame,prefix in enumerate([[x['ids'][:18]for x in rows[:2]],[x['ids'][:7]for x in doc['rows'][:2]]]):
        start=len(prefix[0]);batch=[]
        for i,x in enumerate(pl):
            need((x['genus']in gg)==(i<142),'genus')
            for name in x['token']:
                need(tuple(name)not in seen and 2<=len(name)<=11,'holdout')
                end=start+len(name)
                for h in prefix:
                    ids=h+name+out
                    need(tk.encode(tk.decode(ids)).ids==ids and len(h)==start,'ids')
                    batch.append(dict(ids=ids,pos=[0]*4+[start,end-1,end,end+6]))
        sets.append(batch);frames.append([tk.decode(h)for h in prefix])
    need([x['ids']for x in sets[1][568:]]==[x['ids']for x in doc['rows']],'same panel')
    return dict(plants=pl,frames=frames,suffix=[tk.decode([i])for i in out],sets=sets)
def plan(tag):
    p=prepare(tag)
    check(R/'final.json',PRE)
    for name,h in jsonread(R/'final.json')['files'].items():
        if name.startswith('tests/gpt5/') and (name.endswith('.py') or '/causal1/' in name or '/analysis/mse.npy' in name):check(ROOT/name,h)
    check(ROOT75/'final.json',PARENT)
    for name,h in jsonread(ROOT75/'final.json')['files'].items():
        if name.endswith(('/state0.npy','/state7.npy')):check(ROOT/name,h)
    for name in ['p4570_gpu','p4574_gpu','p4574_forecast','p4575_gpu','p4576_panel','p4577_gpu']:
        f=Path(__file__).with_name(name+'.py');p['code'][f.name]=sha(f)
    p.update(phase=4577,parent=PRE)
    p['design']=dict(arms=ARMS,bank=make(),
       scope='Qwen3-14B BF16 CUDA single GPU <=1h offline. P4575 training 334, old genera held 142 species from earlier P4572, new genera 438 from P4576. Same 580 x 2 names x 2 focus x 2 prompts. New cells, exposed items. Ordered long then short. 11 centered color logits last position. No filtering. No permanent edits.',
       input='No refit on panel. Predict h8-E for each name token and sum, frozen P4575 kernel a/2+b/4+ab/4 vs own and .75a+.25b (old tuned), decay .65, ordinal and missing term, ridge 1. Require smaller whole name MSE than both in each form and panel, lower family bootstrap bound positive. Report within genus. Paired template x genus interaction, not causal for genus. New 438 short must replay P4576. Templates differ in length and context.',
       cause='Cut E removes previous name piece for name queries B0:7, F clean. Each arm takes 7 suffix states of E at hs8 and evolves, prefix stays E except intervention. For converse reverse F and E, measure loss of clean behavior toward E. span swaps name stream from hs8 onward, late B20:39 only. Others B8:19 only. Q donor all suffix Q. K and V donor only name positions. A donor Q and all donor K to replay exact selection. AV adds donor name V. rollV shifts V delta within head 37, compare dose. position arms KV to first, remaining six, final only. prior & last KV by source. block masks all name edges for 7 queries, renormalizes. No injection on B20+ except span or late.',
       gates='Both self arms replay reference through all blocks. Verify new short F and E exact. Primary G=1-SSE(arm,target)/SSE(F,E) and projection. V over K and rollV, KV over 0, first over other six, and span over KV require family paired pointwise 95% lower>0 across panels both directions. Full A vs V and signed factorial contrasts distinguish patterns vs source. Block reports damage, not identity. Report template dependence and disagreement. 4000 resamples by family, exposed confirmation only.',
       law='Under clean and cut actual QK weights and V at name, decompose W_O writes into selection delta, V delta, interaction on 7x12. Separate signed vector effects from G. Test linear response law yKV=yK+yV-yself and yQKV incl first order, errors vs single components. No advance claim using per-prompt interventions.')
    return p
def reference(t,net,L,x,m,rot):
    q,k,v=net.qkv(L,x,rot)
    att=masked_output(t,L,q,k,v,m)
    post=x+L.self_attn.o_proj(att.transpose(1,2).reshape_as(x))
    return post+L.mlp(L.post_attention_layernorm(post)),(q,k,v)
def tile(t,h):
    return h.reshape(8,9,7,40,128).permute(0,1,3,2,4)
def from_pos(h,ii,pos):
    return h.transpose(1,2)[ii[:,None],pos].transpose(1,2)
def decomp(t,L,refs,ii,at,name,cols):
    # Fixed-source algebra of name contribution only, includes softmax over all visible keys.
    def parts(pack):
        q,k,v=pack
        a=(from_pos(q,ii,at).float()@k.float().transpose(2,3))*L.self_attn.scaling
        a=a.masked_fill(cols>at[:,None,:,None],-t.inf).softmax(-1)*name
        return a,v.float()
    a,v=parts(refs[0]);e,w=parts(refs[1])
    da=a-e;dv=v-w
    x=da@w;y=e@dv;z=da@dv
    mass=t.stack([a.sum(-1),e.sum(-1)],-1).mean(1)
    terms=t.stack([x,y,z],1).transpose(2,3).reshape(8,3,7,5120)
    wo=terms@L.self_attn.o_proj.weight.float().T
    gram=wo.transpose(1,2)@wo.permute(0,2,3,1)
    return t.cat([mass,gram.flatten(2)],-1)
def path(t,net,L,h,angle,ctx,pack,l,ii,at,cols,mask,name,idx):
    x=pad(t,h.flatten(1,2))
    q,k,v=net.qkv(L,x,angle)
    def pieces(u):return tile(t,u[:,:,:63].transpose(1,2).contiguous())
    q,k,v=map(pieces,(q,k,v))
    locmask=name.transpose(-1,-2)
    rq,rk,rv=ctx[0];dq,dk,dv=ctx[1]
    # Fresh suffix K,V at every step. Neither future padding nor another arm is visible.
    def merge(src,patch):
        out=src[:,None].expand(-1,9,-1,-1,-1).clone()
        return out.scatter_(3,idx,patch)
    k=merge(rk,k);v=merge(rv,v)
    phase=l<20
    if pack==0:
        if phase:
            q[:,6:9]=from_pos(dq,ii,at)[:,None]
            for dest,src,arms in [(k,dk,[1,3,5,7,8]),(v,dv,[1,4,5,8])]:
                dest[:,arms]=t.where(locmask[:,None],src[:,None],dest[:,arms])
        else:
            k[:,1:3]=t.where(locmask[:,None],dk[:,None],k[:,1:3])
            v[:,1:3]=t.where(locmask[:,None],dv[:,None],v[:,1:3])
    elif phase:
        q[:,:2]=from_pos(dq,ii,at)[:,None]
        k[:,:2]=dk[:,None]
        v[:,1]=t.where(locmask,dv,v[:,1])
        v[:,2]=t.where(locmask,(rv.float()+(dv.float()-rv.float()).roll(37,-1)).bfloat16(),v[:,2])
        last=(cols==at[:,None,:1,None]-1).transpose(-1,-2)
        for dest,src in [(k,dk),(v,dv)]:
            dest[:,6]=t.where(locmask&~last,src,dest[:,6])
            dest[:,7]=t.where(last,src,dest[:,7])
    def att(q,k,v,m):
        # Force identical dense strides and SDPA lengths for all hybrids.
        def dense(z):return z.flatten(0,1).transpose(1,2).contiguous().transpose(1,2)
        return masked_output(t,L,dense(q),dense(k),dense(v),m.flatten(0,1)).reshape(8,-1,40,7,128)
    live=mask[:,None].expand(-1,9,-1,-1,-1)
    if pack and phase:
        live=live.clone()
        live[:,8]&=~name
    a=att(q,k,v,live)
    if pack and phase:
        for dest,src in [(k,dk),(v,dv)]:dest[:,3:6]=t.where(locmask[:,None],src[:,None],dest[:,3:6])
        mix=att(q[:,3:6],k[:,3:6],v[:,3:6],live[:,3:6])
        a[:,3,:,:1]=mix[:,0,:,:1]
        a[:,4,:,1:]=mix[:,1,:,1:]
        a[:,5,:,6:]=mix[:,2,:,6:]
    post=x+L.self_attn.o_proj(pad(t,a.transpose(2,3).reshape(8,63,5120)))
    return (post+L.mlp(L.post_attention_layernorm(post)))[:,:63].reshape_as(h).contiguous()

def compute(t,net,old,log,d,rows,frame):
    batches,m,rot=b.packed(t,net,old,rows)
    net.net.model.embed_tokens.to_empty(device='meta')
    ii=t.arange(8,device='cuda')
    start=rows[0]['pos'][4]
    cols=t.arange(64,device='cuda')[None,None,None]
    row=cols.transpose(-1,-2)
    ticks=[]
    for r in batches:r[2]=[r[0],r[0]];r[0]=None
    def bits(z):return z.contiguous().view(t.uint16).cpu().numpy()
    t.cuda.empty_cache()
    for l in range(40):
        with net.block(l)as L:
            fields=[];stats=[];checks=[];chain=[]
            for r in batches:
                _,k,ref=r
                at=k[:,6:7]+t.arange(7,device='cuda')
                name=(cols>=start)&(cols<k[:,6,None,None,None])
                off=m&~((row<=k[:,5,None,None,None])&(col_condition(cols,row,start))) if l<8 else m
                if l==8:
                    r[0]=[z[ii[:,None],at][:,None].expand(-1,9,-1,-1) for z in ref[::-1]for _ in range(2)]
                ctx=[]
                for i,h in enumerate(ref):
                    y,kv=reference(t,net,L,pad(t,h),m if i==0 else off,rot)
                    ref[i]=y[:,:h.shape[1]].contiguous()
                    ctx.append(kv)
                if l==7:
                    fields.append(bits(t.stack([v[:,start:start+11]for v in ref],1)))
                if l>=8:
                    mask=cols<=at[:,None,:,None]
                    idx=at[:,None,None,:,None].expand(-1,9,40,-1,128)
                    angle=tuple(t.nn.functional.pad(z[ii[:,None],at].repeat(1,9,1),(0,0,0,1))for z in rot)
                    if l<20:stats.append(decomp(t,L,ctx,ii,at,name,cols))
                    for j,u in enumerate(r[0]):
                        rc=j//2
                        r[0][j]=path(t,net,L,u,angle,[ctx[1-rc],ctx[rc]],j%2,l,ii,at,cols,mask,name,idx)
                    checks.append(t.stack([t.eq(r[0][2*i][:,0],ref[1-i][ii[:,None],at]).all()for i in range(2)]))
                    if l in (8,11,15,19,27,39):
                        a=t.cat(r[0],1).view(8,2,18,7,5120)
                        dst=t.stack([z[ii[:,None],at]for z in ref],1)
                        chain.append(((a.float()-dst[:,:,None].float())**2).mean(-1))
            if l==7:
                # Capture the two upstream query states for prediction without downstream probes.
                np.save(d/f'query_{frame}.npy',bits(t.cat([r[2][0][ii[:,None],r[1][:,6:8]]for r in batches])))
                np.save(d/f'h8_{frame}.npy',np.concatenate(fields))
                if frame==0:need(sha(d/'h8_0.npy')==sha(HOME/'cross1/local/h8_0.npy'),'replay B7')
            if stats:np.save(d/f'wo_{frame}_{l}.npy',t.cat(stats).cpu().numpy())
            if chain:np.save(d/f'chain_{frame}_{l}.npy',t.cat(chain).cpu().numpy())
            if checks:
                same=t.stack(checks)
                need(same.all().item(),f'self SDPA mismatch B{l} {same.sum(0)}')
        log(f'T{frame} B{l}',frame*41+l+1,82)
    h=t.cat([t.cat([v[:,:,-1]for v in r[0]],1)for r in batches])
    del batches
    score=b.p56.score56(t,net,h,lambda *args:None)[:,:,:11].reshape(-1,2,18,11)
    need(np.isfinite(score).all(),'score')
    np.save(d/f'score_{frame}.npy',score)
    if frame==1:
        prev=np.load(R/'causal1/local/bf.npz')['score']
        need(np.array_equal(score[568:,1,0],prev[:,0])and np.array_equal(score[568:,0,0],prev[:,9]),'P4576 scores')
    log(f'T{frame} done',frame*41+41,82)
def col_condition(cols,row,start):
    return (cols>=start)&(cols==row-1)
def execute(p,d):
    t,old,log=b.entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        for frame,rows in enumerate(p['design']['bank']['sets']):
            if frame:net.load('model.embed_tokens')
            compute(t,net,old,log,d,rows,frame)
            t.cuda.empty_cache()
if __name__=='__main__':
    p=plan(sys.argv[-1]);b.gpu.__globals__['D']=HOME
    b.gpu(p,execute)
