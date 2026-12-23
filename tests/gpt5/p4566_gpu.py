"""P4566, CUDA Qwen3 native. Only the last query changes; replicate that query exactly downstream."""
import sys
sys.setrecursionlimit(5000)
import p4563_base as b
from p4566_material import *
from contextlib import contextmanager
import traceback,os
H=[3,17,6];C=[15,20,19]
arms=['F']+['cut'+str(i) for i in range(1,8)]+['ctrl'+str(i)for i in range(1,8)]+['zero3','zero17','zero6','zeroAll','restore3','restore17','restore6','self','otherForm','wrongObject','otherPart','dose','active','random','phaseFar','zeroSelf','phaseNear']
def config(tag):
    check(A/'final.json',PRE)
    raw=jsonread(DIR/'material.json')
    check(Path(__file__).with_name('p4566_material.py'),raw['script'])
    check(OLD/'material/local/bank.json',raw['bank'])
    check(P/'p4560/kernel/local/field.npz',KERNEL)
    p=jsonread(OLD/'capture/offline_plan.json')
    check(OLD/'capture/offline_plan.json',jsonread(OLD/'capture/local/index.json')['plan'])
    for f,h in p['code'].items():check(Path(__file__).parent/f,h)
    need(p['offline'] and not p['receipt'],'offline')
    p['stage']=tag;p['phase']=4566;p['parent']=PRE;p['dependencies']={'material':sha(DIR/'material.json')}
    p['code'][Path(__file__).name]=sha(Path(__file__))
    p['provenance']['git_sha']=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    p['environment'].update(remainingMiB=10000)
    p['design']=dict(arms=arms,heads=H,controls=C,mask='bit0 H3 bit1 H17 bit2 H6. Control H15 H20 H19 nearest unused log-geometric route,V,SDPA vector on P4563 historical non-flower rows, no labels.',
        scope='BF16 Qwen3. Offline CUDA only, no parameter changes. 3600 s per run, 3 h cumulative limit. Old panels, new within-item template rotations, descriptive, no independent blind holdout.',
        factorial='164 objects x 2 forms x 2 orders x 2 distances x 2 parts. For each part matched multiset of token IDs at fixed final position. Move a 5-token note from before the fields to after them, rotate part and equal length code around the name. Shorter part padded with dot lines. Unpadded sensitivity. Plants use historical prompts, not this factorial.',
        intervention='Only B12 final prompt token. cut removes attention to all name tokens in selected heads and renormalizes. zero removes the complete head. Joint cut with one or three restored clean heads; direct single rollback also checked before O. Donor restores cut at O by adding donor clean-minus-cut direction scaled to own joint norm. Cross-form same part, wrong object, other part. Flower other name same focus, matched wrong same color other name, same name opposite focus. No label input. Dose group post-O min norm with active and Gaussian negative, realized norm mismatch >3% ineligible. phaseFar offsets only selected B12 name K RoPE positions by -5 with fixed text, phaseNear +5. No change to other layers.',
        decision='Technical: native F, joint and 3 partial rescue identities, self and whole head restoration, bitwise old plant logits. Report actual drift and stop affected arm if invalid. Primary labeled 60 across all 16 per object; 16 fruit,40 bird,4 food, no pooling unlabeled. Need >50% natural reference color for behavioral interpretation per cell, all-row causal changes separately. At query evaluate H3 raw attention NP minus PN and near minus far averaged across parts, forms, 4000 object bootstrap, order by distance interaction. H17,6 and p-weighted descriptive. Paired centered 11-score squared shift vs active and Gaussian at matched dose with both lower bounds >0 required to prioritize. Report raw shifts, changed choice and unconditioned signed gold margin loss. Joint nonadditivity relative to sum of individual delta vectors, exact 3-way inclusion exclusion, no synergistic language from norms. Rescue G=1-SSE_after/SSE_cut. Nontrivial if both directions beat wrong object and beat zero recovery by 95% lower bound (210 matched plants by family). On failure narrow to observation. Single and pair screens exploratory; plots not significance tests.',
        budget='10 GiB output peak, check each layer. Beam of 32 causal continuations. Full BF16 natural gate,z,hs at both positions through B19 and all routing norms, raw B12 head/branch changes. Seed 4563 inherited.')
    return p
def norm(x):return x.float().norm(dim=-1)
def mlp(layer,x):
    h=layer.post_attention_layernorm(x)
    m=layer.mlp;g=m.gate_proj(h);z=m.act_fn(g)*m.up_proj(h)
    return x+m.down_proj(z),g,z
def observation(t,net,L,h,m,rot,k,ii,l):
    q,K,V=net.qkv(L,h,rot)
    att=b.masked_output(t,L,q,K,V,m)
    post=b.project(att,L);y,gate,z=mlp(L,h+post)
    loc=k[:,[5,7]];which=(ii[:,None],loc)
    c=t.arange(64,device='cuda')[None,None,None,:]
    src=(c>=k[:,None,None,4,None])&(c<=k[:,None,None,5,None])&(c<loc[:,None,:,None])
    Q=q.transpose(1,2)[which].transpose(1,2).float()
    def read(key):
        dot=Q@key.float().transpose(2,3)*L.self_attn.scaling
        pr=dot.masked_fill(c>loc[:,None,:,None],-t.inf).softmax(-1)*src
        return pr.sum(-1).transpose(1,2),norm(pr@V.float()).transpose(1,2)
    mass,value=read(K)
    route=t.stack([mass,value,norm(att.transpose(1,2)[which])],-1)
    obs=[h[which],gate[which],z[which]] if l<20 else []
    if l!=12:return y,route,obs,(q,K,V)
    tail=k[:,7];pick=(ii,tail)
    def get(a):return a.transpose(1,2)[pick]
    name=src[:,:,1:2]
    mask=m&~(name&(c.transpose(-2,-1)==tail[:,None,None,None]))
    cut=get(b.masked_output(t,L,q,K,V,mask))
    f=get(att)
    X=f[:,None].repeat(1,len(arms),1,1)
    for row,heads in [(0,H),(7,C)]:
        for flag in range(1,8):
            idx=[head for j,head in enumerate(heads) if flag&(1<<j)]
            X[:,row+flag,idx]=cut[:,idx]
    X[:,19:23]=X[:,7:8]
    for j,head in enumerate(H):
        X[:,15+j,head]=0;X[:,19+j,head]=f[:,head]
        X[:,22,head]=f[:,head]
    X[:,18,H]=0;X[:,30]=X[:,18];X[:,30,H]=f[:,H]
    phase=[]
    for a,delta in [(29,-5),(31,5)]:
        pos=c[:,0,0]+name[:,0,0].long()*delta
        _,kk,_=net.qkv(L,h,net.rope(h,pos))
        X[:,a,H]=get(b.masked_output(t,L,q,kk,V,m))[:,H]
        phase.append(read(kk)[0][:,1,H])
    rollback=X[:,[1,2,4]].clone()
    for j,head in enumerate(H):rollback[:,j,head]=f[:,head]
    need(t.equal(rollback,f[:,None].expand_as(rollback)),'single self')
    pre=L.self_attn.o_proj(b.pad(t,X.flatten(2)))[:,:len(arms)].contiguous()
    need(t.equal(pre[:,0],post[pick]),'O projection')
    return y,route,obs,(h[pick],pre,t.stack(phase,1),t.stack([f[:,H],cut[:,H]],1))
def edit(t,L,x,pre,own,donor):
    pre=pre.clone()
    base=pre[:,0].float()
    change=t.stack([pre[:,i].float()-base for i in (7,14)],1)
    def scale(v,d):return v*(d/norm(v).clamp_min(1.e-15))[...,None]
    target=norm(own)
    pre[:,23:26]=(pre[:,7:8].float()+scale(donor,target[:,None])).bfloat16()
    d=norm(change).amin(1)
    v=t.cat((change,t.randn_like(change[:,:1])),1)
    pre[:,26:29]=(base[:,None]+scale(v,d[:,None])).bfloat16()
    delta=pre.float()-base[:,None]
    power=t.cat([norm(delta),target[:,None],norm(pre[:,23:26].float()-pre[:,7:8].float()),d[:,None]],1)
    y,g,z=mlp(L,b.pad(t,x[:,None]+pre))
    def dis(u):return norm(u[:,:32].float()-u[:,:1].float())
    return y[:,:32].contiguous(),power,t.stack([dis(g),dis(z),dis(y)],-1)
def suffix(t,net,L,rot,k,ii,m,qkv,state):
    # 32 live continuations. Their prefix is invariant by decoder causality.
    # Keep the same per-head key layout and original SDPA row index.
    tail=k[:,7]
    cos=tuple(v[ii,tail][:,None].expand(-1,64,-1)for v in rot)
    q,k1,v1=net.qkv(L,b.pad(t,state),cos)
    _,K,V=qkv
    heads=t.arange(40,device='cuda')
    parts=[]
    for start in range(0,32,16):
        last=tail.repeat_interleave(16)
        ids=t.arange(128,device='cuda')
        def part(a):return a.transpose(1,2)[:,start:start+16].reshape(128,40,128)
        def replica(old,current):
            full=old.repeat_interleave(16,dim=0)
            full[ids[:,None],heads[None,:],last[:,None]]=part(current)
            return full
        ak=replica(K,k1);av=replica(V,v1)
        Q=part(q).unsqueeze(2).expand(-1,-1,64,-1)
        out=b.masked_output(t,L,Q,ak,av,m[:1])
        parts.append(out.transpose(1,2)[ids,last].reshape(8,16,5120))
        del ak,av,out
    change=L.self_attn.o_proj(b.pad(t,t.cat(parts,1)))
    a=b.pad(t,state)+change
    y,g,z=mlp(L,a)
    result=y[:,:32].contiguous()
    trace=t.stack([norm(u[:,:32].float()-u[:,:1].float())for u in (g,z,y)],-1) if L.self_attn.layer_idx in [13,16,19,28,34,39] else None
    return result,trace
def run(p,d):
    raw=jsonread(DIR/'material.json');rows=raw['rows'];n=len(rows)
    need(n==3960 and len(arms)==32,'material')
    t,old,log=b.entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        blocks,m,rot=b.packed(t,net,old,rows)
        ii=t.arange(8,device='cuda')
        for block in blocks:block[2]=None
        fields={};tailnorm=[];routes=[]
        previous=np.load(OLD/'view/local/route.npy',mmap_mode='r')
        log('ready',1,42)
        for l in range(40):
            check_write(d,max(256,520*(20-l))*2**20)
            with net.block(l) as L:
                records=[];obs=[];paths=[];tails=[];branch=[]
                for j,item in enumerate(blocks):
                    x,k,state=item
                    h=b.pad(t,x)
                    y,route,features,extra=observation(t,net,L,h,m,rot,k,ii,l)
                    if j==0:need(t.equal(y,old.apply(L,h,m,rot)),'native layer')
                    if l<20 and j<328:obs.append(features)
                    records.append(route)
                    item[0]=y[:,:x.shape[1]].contiguous()
                    if l==12:paths.append(extra)
                    if l>12:
                        result,trace=suffix(t,net,L,rot,k,ii,m,extra,state)
                        item[2]=result
                        if trace is not None:branch.append(trace)
                        tails.append(y[ii,k[:,7]])
                    if j==245 and l>=12:log('mid B'+str(l),l+1.5,42)
                route=t.cat(records).cpu().numpy()
                need(np.allclose(previous[:,l][:1336],route[2624:],rtol=2e-5,atol=1e-6),'old route')
                routes.append(route)
                if obs:
                    for name,col in zip(['hs','gate','z'],zip(*obs)):
                        np.save(d/(name+str(l)+'.npy'),b.freeze(t,t.cat(col)))
                    del obs,col
                if l==12:
                    fields['phase']=t.cat([v[2]for v in paths]).cpu().numpy()
                    fields['heads']=b.freeze(t,t.cat([v[3]for v in paths]))
                    own=t.cat([v[1][:,0].float()-v[1][:,7].float()for v in paths])
                    ref=t.tensor(raw['donors'],device='cuda')
                    power=[]
                    for j,(x,pre,*_)in enumerate(paths):
                        idx=slice(j*8,j*8+8)
                        state,E,trace=edit(t,L,x,pre,own[idx],own[ref[idx]])
                        blocks[j][2]=state
                        power.append(E);branch.append(trace)
                        tails.append(blocks[j][0][ii,blocks[j][1][:,7]])
                    fields['power']=t.cat(power).cpu().numpy()
                    del paths,own
                if branch:tailnorm.append(t.cat(branch).cpu().numpy())
                if l>=12:
                    natural=t.cat(tails)
                    for refidx,armidx in [(0,0),(0,22),(0,30),(6,19),(5,20),(3,21)]:
                        goal=natural if refidx==0 else t.cat([it[2][:,refidx]for it in blocks])
                        result=t.cat([it[2][:,armidx]for it in blocks])
                        if not t.equal(goal,result):
                            raise ValueError(('native tail mismatch',l,refidx,armidx,(goal!=result).sum().item()))
                log('B'+str(l),l+2,42)
        fields['trace']=np.stack(tailnorm,1)
        fields['route']=np.stack(routes,1)
        out=t.cat([z for x,k,z in blocks])
        del blocks
        scores=[]
        for arm in range(32):
            scores.append(b.native_scores(t,net,out[:,arm:arm+1].contiguous(),lambda *x:None)[:,0,:11])
            if arm%4==0:log('scores '+str(arm),41+arm/32,42)
        fields['score']=np.stack(scores,1)
        oldscore=np.load(OLD/'capture/local/field.npz')['score'][:1336,0,:11]
        need(np.array_equal(fields['score'][2624:,0],oldscore),'native logits')
        need(all(np.isfinite(v).all()for v in fields.values()),'finite')
        np.savez(d/'field.npz',**fields)
        log('saving',42,42)
if __name__=='__main__':
    tag=sys.argv[-1];need(tag.startswith('cuda')and tag.isalnum(),'tag')
    check_write(DIR,12*2**30)
    p=config(tag)
    b.D=DIR
    b.gpu(p,run)
