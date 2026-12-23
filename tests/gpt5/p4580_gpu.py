"""Single-block interventions on real B26 query edges, preserving the GQA map."""
from p4579_gpu import *
from safetensors import safe_open
ROOT80=P/'p4580'
PR79='9fa5fc192c7f1ad4a11b5e26c36e42c4247002ed7537d21858689168b7eb0312'
D79=HOME79/'split2/local'
def assignment():
    # In each ten-species batch assign 40 distinct rows to all heads, in triplicate.
    rng=np.random.default_rng(4580)
    ans=[]
    for i in range(58):
        seq=rng.permutation(40)
        loc=rng.permutation(40)
        ans.append(seq[(loc[:,None]+np.array([0,13,27]))%40])
    out=np.concatenate(ans)
    need((np.bincount(out.ravel())==174).all(),'assignment')
    return out
def plan80(tag):
    check_write(P,32*2**30)
    p=freeze79(tag)
    check(HOME79/'final.json',PR79)
    for f,h in jsonread(HOME79/'final.json')['files'].items():check(ROOT/f,h)
    for n in ['p4579_gpu.py',Path(__file__).name]:p['code'][n]=sha(Path(__file__).with_name(n))
    p.update(phase=4580,parent=PR79)
    p['design']=dict(bank=p['design']['bank'],heads=assignment().tolist(),
      scope='Offline Qwen3-14B native BF16, CUDA serial <1 h, no client or weight changes. Same 580 plants, 4640 exposed item-frame pairs as P4579. New question: single B26 routing, not six layers. All name pieces for both F normal and E B0:7 previous-name edge cut. Final centered 11 group scores. No outcome filtering.',
      source='For x at embedding and after each attention residual and block B0:25, store Wv26(gamma26*x) and RMS denominator in FP32. Full-name real positions only in sequence. Compare actual native V to predicted using terminal projection, telescoping normalized changes, fixed denominator decomposition, raw projection readout at earlier boundaries vs final. Resolve role, group, attention vs MLP. First name piece invariant in F-E. Retain all actual native B26 name K/V and seven Q, name probabilities, and per-head projected write delta squared norm for each arm.',
      causal='B26 alone. For 7 suffix queries exchange Q, name K, name V separately and jointly bitmask 1,2,4. Donor opposite native stream. Per-head interventions isolate one receiver after GQA expansion, never its four siblings. Order [row,direction E->F or F->E,36 arms,11]. Arms 0:8 all heads incl self. Next 4 x 7 conditions Q,K,QK,V,QV,KV,QKV. First three head ids fixed balanced by ten-plant block and reused across templates/directions. Fourth per-row max projected QKV write among 40, includes ties or duplicate. This oracle sees donor activation, no output. No downstream intervention. Calibration: exact P4579 self plus E/F hs26 and early first piece, duplicate arms exact.',
      threshold='4000 paired family resamples pointwise 95%. Positive lower bound in old/new, both frames/directions for max vs balanced QKV, and all-head V vs Q,K plus KV over V and QKV over KV. Compare signed G=1-SSE to F or E / SSE(F-E), top changes, amplitude. Rank individual heads on old long measured G only, test selected vs two matched arms within same rows new short both directions. Compare same GQA class vs unrelated where possible. No population claim from maxima. BF16 weak effects unresolved.',
      formula='Estimate V formation by stage and closure vs native. Compare pre-B26 predictors trained on 142 older plants for 438 new in same and opposite templates. Mean per role and centered similarities of current embedding, .65 causal name history, P4577 clean h8, separate residual vs identity, name and query vs prior for signed single B26 intervention effect. Within-genus and own form vs alternative names are diagnostics not proof of identity.')
    return p

def projectors(t,net):
    def weight(key):
        k='model.layers.26.'+key+'.weight'
        with safe_open(str(net.folder/net.index[k]),framework='pt') as sf:return sf.get_tensor(k).cuda().float()
    return weight('self_attn.v_proj')*weight('input_layernorm')[None]
def code(t,z,W):
    u=z.float()
    scale=(u.square().mean(-1,keepdim=True)+1.e-6).sqrt()
    return t.cat([u@W.T,scale],-1)
def core(t,net,L,h,rot,m):
    x=pad(t,h)
    q,k,v=net.qkv(L,x,rot)
    att=masked_output(t,L,q,k,v,m)
    post=x+L.self_attn.o_proj(att.transpose(1,2).reshape_as(x))
    return (post+L.mlp(L.post_attention_layernorm(post)))[:,:h.shape[1]].contiguous(),(q,k,v),post
def attention(t,L,q,k,v,mask):
    def dense(z):return z.flatten(0,1).transpose(1,2).contiguous().transpose(1,2)
    return masked_output(t,L,dense(q),dense(k),dense(v),mask.flatten(0,1)).reshape(8,-1,40,7,128)
def finish80(t,L,x,a):
    post=x+L.self_attn.o_proj(pad(t,a.transpose(2,3).reshape(8,63,5120)))
    return (post+L.mlp(L.post_attention_layernorm(post)))[:,:63].reshape(8,9,7,5120).contiguous()
def launch(t,L,r,ctx,ii,at,name,mask,balance,gram):
    # At the split all conditions share one state. Native attention is head separable.
    (rq,rk,rv),(dq,dk,dv)=ctx
    q0=from_pos(rq,ii,at);q1=from_pos(dq,ii,at)
    def mix(x,y,bit):
        src=t.where(name.transpose(-1,-2),y,x)
        return t.stack([src if j&bit else x for j in range(8)],1)
    q=t.stack([q1 if j&1 else q0 for j in range(8)],1)
    a=attention(t,L,q,mix(rk,dk,2),mix(rv,dv,4),mask[:,None].expand(-1,8,-1,-1,-1))
    delta=(a[:,1:].float()-a[:,:1].float()).permute(2,0,1,3,4).reshape(40,-1,128)
    mag=((delta@gram)*delta).sum(-1).view(40,8,7,7).permute(1,2,0,3)
    win=mag[:,6].sum(-1).argmax(-1)
    heads=t.cat([balance,win[:,None]],1)
    sel=t.arange(40,device='cuda')[None,None,:]==heads[:,:,None]
    full=t.where(sel[:,:,None,:,None,None],a[:,None,1:],a[:,None,:1])
    arms=t.cat([a,full.flatten(1,2)],1)
    x=pad(t,r[ii[:,None],at].repeat(1,9,1))
    return [finish80(t,L,x,b)for b in arms.split(9,1)],heads,mag
def later(t,net,L,h,angle,ctx,mask,idx):
    x=pad(t,h.flatten(1,2))
    def split(u):return tile(t,u[:,:,:63].transpose(1,2).contiguous())
    q,k,v=map(split,net.qkv(L,x,angle))
    def merge(z,p):return z[:,None].expand(-1,9,-1,-1,-1).clone().scatter_(3,idx,p)
    a=attention(t,L,q,merge(ctx[1],k),merge(ctx[2],v),mask[:,None].expand(-1,9,-1,-1,-1))
    return finish80(t,L,x,a)

def compute80(t,net,old,log,d,rows,f,c,W,bal):
    batches,m,rot=b.packed(t,net,old,rows)
    net.net.model.embed_tokens.to_empty(device='meta')
    ii=t.arange(8,device='cuda')
    start=rows[0]['pos'][4]
    valid=np.arange(11)<np.array([r['pos'][6]-start for r in rows])[:,None]
    def save(key,data):np.save(d/f'{key}_{f}_{c}.npy',data)
    cols=t.arange(64,device='cuda')[None,None,None]
    row=cols.transpose(-1,-2)
    for r in batches:r[2]=[r[0],r[0]];r[0]=[]
    t.cuda.empty_cache()
    prev=np.load(D79/f'hs26_{f}.npy',mmap_mode='r')[c*1160:(c+1)*1160]
    for l in range(40):
        with net.block(l)as L:
            checks=[];stats={};traces={}
            if l==26:
                o=L.self_attn.o_proj.weight.float().reshape(5120,40,128).permute(1,2,0)
                gram=o@o.transpose(1,2)
            for batch,(states,k,ref) in enumerate(batches):
                at=k[:,6:7]+t.arange(7,device='cuda')
                name=(cols>=start)&(cols<k[:,6,None,None,None])
                off=m&~((row<=k[:,5,None,None,None])&col_condition(cols,row,start)) if l<8 else m
                orig=ref.copy()
                ctx=[];posts=[]
                for i,h in enumerate(orig):
                    y,kv,post=core(t,net,L,h,rot,m if i==0 else off)
                    ref[i]=y
                    ctx.append(kv);posts.append(post)
                if l<26:
                    for key,part in ([(0,orig)] if l==0 else [])+[(2*l+1,posts),(2*l+2,ref)]:
                        u=t.stack([pad(t,x)[:,start:start+11]for x in part],2)
                        traces.setdefault(key,[]).append(code(t,u,W))
                    continue
                mask=cols<=at[:,None,:,None]
                if l==26:
                    z=t.stack([x[ii[:,None],at]for x in orig],1)
                    need(np.array_equal(z.view(t.uint16).cpu().numpy(),prev[8*batch:8*batch+8][:,[2,0]]),'hs26')
                    def store(key,x):
                        stats.setdefault(key,[]).append((x.view(t.uint16)if x.dtype==t.bfloat16 else x).cpu().numpy())
                    for ix,key in [(1,'K'),(2,'V')]:
                        u=t.stack([z[ix][:,::5,start:start+11].transpose(1,2)for z in ctx],2)
                        checks.append(t.eq(u[:,0,0],u[:,0,1]).all())
                        store(key,u)
                    q=t.stack([from_pos(x[0],ii,at)for x in ctx],1)
                    store('Q',q)
                    alpha=(q.float()@t.stack([x[1] for x in ctx],1).float().transpose(-1,-2))*L.self_attn.scaling
                    store('alpha',alpha.masked_fill(~mask[:,None],-t.inf).softmax(-1)[:,:,:,:,start:start+11])
                    heads=[];mags=[]
                    for src in (1,0):
                        blocks,ids,mag=launch(t,L,orig[src],[ctx[src],ctx[1-src]],ii,at,name,mask,bal[8*batch:8*batch+8],gram)
                        states.extend(blocks);heads.append(ids);mags.append(mag)
                    store('heads',t.stack(heads,1));store('mag',t.stack(mags,1))
                else:
                    idx=at[:,None,None,:,None].expand(-1,9,40,-1,128)
                    angle=tuple(t.nn.functional.pad(z[ii[:,None],at].repeat(1,9,1),(0,0,0,1))for z in rot)
                    for j,u in enumerate(states):
                        z=later(t,net,L,u,angle,ctx[1-j//4],mask,idx)
                        states[j]=z[:,:,-1:].contiguous().cpu() if l==39 else z
                for src in (1,0):
                    z=states[(1-src)*4][:,0].cuda()
                    checks.append(t.eq(z,ref[src][ii[:,None],at][:,-z.size(1):]).all())
            if checks:need(t.stack(checks).all().item(),f'native replay B{l}')
            for key,parts in traces.items():save(f'x{key}',t.cat(parts).cpu().numpy()[valid])
            for key,parts in stats.items():
                v=np.concatenate(parts)
                save(key,v[valid] if key in ('K','V') else v)
        t.cuda.empty_cache()
        log(f'T{f} C{c} B{l}',(2*f+c)*41+l+1,164)
    h=t.cat([t.cat([v[:,:,-1]for v in r[0]],1)for r in batches])
    del batches
    t.cuda.empty_cache()
    scores=[]
    for chunk in h.split(9,dim=1):
        scores.append(b.p56.score56(t,net,chunk.contiguous().cuda(),lambda *args:None)[:,:,:11])
        t.cuda.empty_cache()
    score=np.stack(scores,1).reshape(-1,2,36,11)
    save('score',score)
    prior=np.load(D79/f'score_{f}.npy')[c*1160:(c+1)*1160]
    need(np.isfinite(score).all() and np.array_equal(score[:,:,0],prior[:,[0,2],0]),'P4579')
    log(f'T{f} C{c} done',(2*f+c+1)*41,164)
def execute80(p,d):
    t,old,log=b.entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        W=projectors(t,net)
        bal=t.tensor(p['design']['heads'],device='cuda')
        for f,rows in enumerate(p['design']['bank']['sets']):
            for c in range(2):
                if f or c:net.load('model.embed_tokens')
                sl=slice(1160*c,1160*(c+1))
                compute80(t,net,old,log,d,rows[sl],f,c,W,bal[sl])
                t.cuda.empty_cache()
if __name__=='__main__':
    p=plan80(sys.argv[-1]);b.gpu.__globals__['D']=ROOT80
    b.gpu(p,execute80)
