"""P4576 Qwen3-14B offline. Early history and controlled two-unit paths."""
from p4576_panel import *
EARLY=['F','cutPrev','distance4','alias1','alias4','other1','other4']
ARMS=['F','plus14495','minus14495','plus390','minus390','Froll','inject14495','inject390','injectBoth','E','Eroll','Eself','restore14495','restore390','restoreBoth']
def plan(tag):
    p=prepare(tag)
    check(ROOT75/'final.json',PARENT)
    for f,h in jsonread(ROOT75/'final.json')['files'].items():
        if f.startswith('frontend/'):
            dst=R/'prior'/f
            if not dst.exists():
                check(ROOT/f,h)
                dst.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(ROOT/f,dst)
            check(dst,h)
        elif f.endswith(('.py','/score.npy','/site.npz','/state0.npy','/state7.npy')):check(ROOT/f,h)
    a=panel()
    need(len(a['rows'])==1752,'selection')
    p.update(phase=4576,parent=PARENT)
    for f in ['p4570_gpu','p4574_gpu','p4574_forecast','p4575_gpu','p4576_panel','p4576_gpu']:
        p['code'][f+'.py']=sha(Path(__file__).with_name(f+'.py'))
    p['inputs']={v.relative_to(ROOT).as_posix():sha(v)for v in [PANEL,Q,GL/'p4572/plan/cases_meta.npy',P/'p4559/roster/local/bank.json']}
    p['design']=dict(arms=ARMS,early=EARLY,selection=a,
        scope='Offline Qwen3-14B BF16, new frames on 438 P4534 plants outside genera of P4575 train/test. No new blind claim for identity or old materials. Budget 1h single CUDA, 6GiB disk. Read all rows, never filter by correctness. English flower colors last token. Behavior check vs majority and chance. No editing.',
        kernel='P4575 334 training plants only, focus mean h8-E. Frozen 0.65 decay, 1/16 ordinal, unit ridge, a/2+b/4+ab/4, compare own, uniform, recent, best additive (a weights .25,.5,.75 chosen on previous 142) and interaction. Whole-name and within-genus MSE, require lower paired CI >0 vs recent and best additive in all 4 cells. No pooling for pass.',
        edge='B0:7 last name query to penultimate only. RoPE key position minus 3 vs actual, crossed with V self, opposite name same plant vs paired plant opposite name. V normalized to own norm per head; all earlier locations intact. Wrong control only same genus and color; strict no shared tokens both comparisons and same donor lengths. Compare hs8 last squared deviation to F, distance within donor, wrong minus alias within distance. Local causal contrast, not pure semantics.',
        effect='E cuts all previous-neighbor edges inside name B0..7. At B12 first newline intervene by adding back Wdown(zF-zE) singly and jointly on E and reverse on F, roll vector by 113 matched dose both directions. Eself null. Native BF16 primary, FP32 from write onward companion. Centered 11 candidate logits. 1-SSE(restored-F)/SSE(E-F), reverse toward E, compare roll. Require positive lower bound vs no change and roll both ways both forms both precisions for stable joint path. Nonlinear residual, not a mediation percentage.',
        predict='Prior 1336 only train. F signed response to +/-0.25 unit norm columns on newline. Predict both slopes before B12 using centered normalized cosine ridge lambda 1 with separate hs8, hs12 newline + last query, embedding sum, position length kernel, constant, zero. Require hs12 positive lower gain vs zero and smaller error vs all simple baselines both units, both forms and precisions. Report within-plant focus changes. No z or target intervention inputs. Family-cluster bootstrap 4000 pointwise, complete case only for specified contrasts.')
    return p
def step(t,net,L,x,rot,m,ii,k,branch):
    q,key,v=net.qkv(L,x,rot)
    if branch>=2:
        end=k[:,5];src=end-1
        kk=key.clone();vv=v.clone()
        if branch%2==0:
            # Recompute only the selected RoPE key, leaving every other edge unchanged.
            a=L.self_attn
            raw=a.k_norm(a.k_proj(L.input_layernorm(x)).view(8,64,-1,128)).transpose(1,2)
            shifted=net.rotate(raw,raw,*[a.roll(3,1)for a in rot])[1].repeat_interleave(net.G,1)
            kk[ii,:,src]=shifted[ii,:,src]
        if branch>=3:
            j=ii^(2 if branch<=4 else 6)
            own=v[ii,:,src].float()
            donor=v[j,:,src[j]].float()
            vv[ii,:,src]=(donor*(own.norm(dim=-1,keepdim=True)/donor.norm(dim=-1,keepdim=True).clamp_min(1e-9))).bfloat16()
        out=masked_output(t,L,q,key,v,m)
        tmp=masked_output(t,L,q,kk,vv,m)
        out[ii,:,end]=tmp[ii,:,end]
    else:out=masked_output(t,L,q,key,v,m)
    post=x+L.self_attn.o_proj(out.transpose(1,2).reshape_as(x))
    z=L.post_attention_layernorm(post)
    z=L.mlp.act_fn(L.mlp.gate_proj(z))*L.mlp.up_proj(z)
    return post+L.mlp.down_proj(z),z[ii,k[:,6]][:,[14495,390]].float()
def capture(t,net,old,log,d,rows):
    base=b.inputs()[1]
    batches,m,rot=b.packed(t,net,old,base+rows)
    ii=t.arange(8,device='cuda');col=t.arange(64,device='cuda')[None,None,None]
    row=col.transpose(-1,-2)
    for j,r in enumerate(batches):
        r[2]=[r[0]]*(1 if j<167 else 7)
    def bits(a):return a.contiguous().view(t.uint16).cpu().numpy()
    for l in range(13):
        with net.block(l)as L:
            states=[];feats=[];edge=[];units=[];save13=[]
            for j,r in enumerate(batches):
                _,k,arms=r;end=k[:,5]
                mask=m&~((col>=7)&(row<=end[:,None,None,None])&(col==row-1))
                zlist=[];heads=[]
                for u,h in enumerate(arms):
                    x=pad(t,h)
                    if l in [0,8,12]and u==0:
                        feats.append(bits(x[ii[:,None],k[:,6:8]]))
                    if l==0 and j>=167 and u==0:states.append(bits(x[:,7:18]))
                    y,z=step(t,net,L,x,rot,mask if u==1 and l<8 else m,ii,k,u if l<8 else 0)
                    if l==12:zlist.append(z)
                    if j>=167 and l<8:
                        heads.append(y[ii,end])
                        if l==7 and u==0:states.append(bits(y[:,7:18]))
                        if u>=2:need(t.equal(y[ii,end-1],arms[0][ii,end-1]),'edge isolation')
                    arms[u]=y[:,:h.shape[1]].contiguous()
                if l<8 and j>=167:edge.append(bits(t.stack(heads,1)))
                if l==7:r[2]=arms[:2]
                if l==12:
                    units.append(t.stack(zlist,1).cpu().numpy())
                    if j>=167:save13.append(bits(t.stack([pad(t,h)[:,:27] for h in arms],1)))
            if feats:np.save(d/f'up{l}.npy',np.concatenate(feats))
            if states:np.save(d/f'name{l}.npy',np.concatenate(states))
            if edge:np.save(d/f'edge{l}.npy',np.concatenate(edge))
            if l==12:
                z=np.concatenate(units[167:])
                w=L.mlp.down_proj.weight[:,[14495,390]].T.float()
                need(np.array_equal(np.concatenate(units[:167])[:,0],np.load(ROOT75/'native1/local/site.npz')['z'][:1336]),'old replay')
                np.savez(d/'site.npz',z=z,w=w.cpu().numpy())
                np.save(d/'branches.npy',np.concatenate(save13))
        log(f'capture B{l}',l+1,69)
    return m,rot,t.cat([r[1]for r in batches[167:]])
def doses(t,z,w):
    a,c=((z[:,0]-z[:,1])[:,:,None]*w).unbind(1)
    u,v=.25*w/w.norm(dim=1,keepdim=True)
    u=u.expand_as(a);v=v.expand_as(a)
    roll=(a+c).roll(113,1)
    return t.stack([a*0,u,-u,v,-v,-roll,-a,-c,-a-c,a*0,roll,a-a,a,c,a+c],1)

def tail76(t,net,L,x,angle,visible,n):
    q,k,v=net.qkv(L,x,angle)
    pre=18
    def split(h):return h[:,:,pre:].reshape(8,40,n,7,128)
    scale=L.self_attn.scaling
    sp=(q[:,:,pre:]@k[:,:,:pre].transpose(-1,-2)).reshape(8,40,n,7,pre)
    ss=split(q)@split(k).transpose(-1,-2)
    alpha=(t.cat((sp,ss),-1)*scale).masked_fill(~visible,-t.inf).softmax(-1)
    prior=alpha[:,:,:,:,:pre].flatten(2,3)@v[:,:,:pre]
    suffix=(alpha[:,:,:,:,pre:]@split(v)).flatten(2,3)
    preout=t.nn.functional.scaled_dot_product_attention(q[:,:,:pre],k[:,:,:pre],v[:,:,:pre],is_causal=True,scale=scale)
    y=x+L.self_attn.o_proj(t.cat((preout,prior+suffix),2).transpose(1,2).reshape_as(x))
    return y+L.mlp(L.post_attention_layernorm(y))
def downstream(t,net,m,rot,k,log,d,fp,heads):
    x=np.load(d/'branches.npy',mmap_mode='c')
    site=np.load(d/'site.npz')
    delta=doses(t,t.tensor(site['z'],device='cuda'),t.tensor(site['w'],device='cuda'))
    ii=t.arange(8,device='cuda')
    angle=tuple(t.nn.functional.pad(v[:,7:27].repeat(1,3,1),(0,0,0,4))for v in rot)
    base=[m[:,:,7:27].repeat_interleave(3,0)]
    batches=[];dose=[]
    for j,pos in enumerate(k.split(8)):
        sl=slice(8*j,8*j+8)
        y=t.from_numpy(x[sl]).view(t.bfloat16).cuda()
        groups=[];p=pos[:,6];at=p[:,None]+t.arange(7,device='cuda')
        if not fp:groups.append(y[:,0,:7].contiguous())
        for a,start,n in [(0,0,9),(1,9,6)]:
            change=delta[sl,start:start+n]
            if fp:
                suf=y[ii[:,None],a,at].float()[:,None].expand(-1,n,-1,-1).clone()
                suf[:,:,0]+=change
                h=t.cat((y[:,a,:18].float(),suf.flatten(1,2)),1)
                ang=tuple(t.cat([v[:,:18],v[ii[:,None],at].repeat(1,n,1)],1).float()for v in rot)
                vis=t.cat([(t.arange(18,device='cuda')<p[:,None])[:,None].expand(-1,7,-1),t.ones(7,7,device='cuda',dtype=t.bool).tril().expand(8,-1,-1)],-1)
                groups.append([h,ang,vis[:,None,None],n])
                dose.append(change.norm(dim=-1).cpu().numpy())
            else:
                val=y[:,a,None,7:27].expand(-1,n,-1,-1).clone()
                orig=val[ii,:,p-7].float()
                val[ii,:,p-7]=(orig+change).bfloat16()
                dose.append((val[ii,:,p-7].float()-orig).norm(dim=-1).cpu().numpy())
                groups.extend(v.contiguous()for v in val.split(3,1))
        batches.append(groups)
    for l in range(13,40):
        with net.block(l)as L:
            if fp:L.float()
            for r in batches:
                if fp:
                    for h in r:h[0]=tail76(t,net,L,*h)
                else:
                    s=pad(t,r[0])
                    q,K,V=net.qkv(L,s,rot)
                    att=masked_output(t,L,q,K,V,m)
                    post=s+L.self_attn.o_proj(att.transpose(1,2).reshape_as(s))
                    r[0]=(post+L.mlp(L.post_attention_layernorm(post)))[:,:7].contiguous()
                    ctx=(K.repeat_interleave(3,0),V.repeat_interleave(3,0))
                    for i in range(1,6):r[i]=forward(t,net,L,r[i],angle,base,ctx,7)
        log(('fp' if fp else 'bf')+str(l),l+1+28*int(fp),69)
    if fp:
        h=t.cat([t.cat([a[0][:,24::7]for a in r],1)for r in batches])
        norm=net.net.model.norm.float()
        scores=t.stack([t.logsumexp(norm(h)@head.T,-1)for head in heads],2).cpu().numpy()
    else:
        h=t.cat([t.cat([v[ii,:,p[:,7]-7]for v in r[1:]],1)for r,p in zip(batches,k.split(8))])
        del batches
        scores=b.p56.score56(t,net,h,log)[:,:,:11]
    need(np.isfinite(scores).all()and np.array_equal(scores[:,9],scores[:,11]),'null')
    np.savez(d/('fp.npz'if fp else 'bf.npz'),score=scores,dose=np.concatenate([np.column_stack(v)for v in zip(dose[::2],dose[1::2])]))
def main(p,d):
    t,old,log=b.entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        heads=[net.net.lm_head.weight[g].float() for g in net.hues]
        m,rot,k=capture(t,net,old,log,d,p['design']['selection']['rows'])
        net.net.model.embed_tokens.to_empty(device='meta')
        t.cuda.empty_cache()
        downstream(t,net,m,rot,k,log,d,False,heads)
        net.net.lm_head.to_empty(device='meta')
        t.cuda.empty_cache()
        downstream(t,net,m,rot,k,log,d,True,heads)
        log('done',69,69)
if __name__=='__main__':
    p=plan(sys.argv[-1]);b.gpu.__globals__['D']=R
    b.gpu(p,main)
