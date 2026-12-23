"""P4570. Activation-only 2x2 donor interventions, hs8 span and K/V path rescue."""
from p4569_gpu import *
ROOT70=P/'p4570'
H69='fad28b6d3f29896c9e2d1109be8bbdc3ef70331b03e65b64a803c7c943f3838b'
ARMS70=['F','E','own','ownG','ownU','focus','TT','TW','WT','WW','roll','wrongFocus','priorWrite','lastWrite','reverse',
        'span','prior','last','K','V','KV','b8','b12','b16','priorKV','lastKV','finalQ','otherQ','late','suffix']
def plan(tag):
    p=prepare(tag)
    check(U/'final.json',H69)
    for key,h in jsonread(U/'final.json')['files'].items():
        if key.startswith('frontend/'):
            dst=ROOT70/'prior'/key
            if not dst.exists():
                check(ROOT/key,h)
                dst.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(ROOT/key,dst)
            check(dst,h)
        elif 'clock2/local/score.npy' in key or key.endswith('.py'):check(ROOT/key,h)
    p['code'][Path(__file__).name]=sha(Path(__file__))
    p.update(phase=4570,parent=H69)
    p['design']=dict(arms=ARMS70,scope='Qwen3-14B BF16 offline CUDA. 334 previous plants x four questions, no weights, 1h. Exploratory. No freshly blind families. Exact P4569 F/E replay.',
        early='B0..7 on cut E, clamp at name positions after down to E + Wdown((gE+aligned deltaG)*(uE+aligned deltaU))-downE, rescaling the delta after down to own F-E name norm per layer. F and E frozen natural/cut teachers. delta post SiLU or up F-E. TT,TW,WT,WW: first letter gate, T same owner opposite register, W same genus and hue wrong opposite register. nearest relative position. reverse TT reverses source. ownG/U keep other branch E. roll own down delta by 113. focus changes only focus, wrongFocus changes owner too. prior/lastWrite split own unscaled. Freeze cross group if matched plus nonzero own dose somewhere per row, realized norm error <=3% each layer of 4 rows in TT TW WT WW. Also report all matched and exact equal length subgroup. No selection on outcomes.',
        middle='At hs8 substitute F at all name, prior, last or suffix positions into E. K/V arms hold E name stream, feed F name keys or values to 7 suffix queries B8-19 only, no direct F name from B20. KV also by 4-layer windows, source pre-last or last, destination final or preceding. late=normal name restored only from hs20 onwards. F attention name mass & local vector contributions before O by query/head. Compare KV with V and K within same graph, not independent Q estimates.',
        test='11 centered color logits. G=1-mean SSE to F/mean SSE(E,F), equal genus, paired 4000 family bootstrap, 95% pointwise. Primary directional test TT-WW and TT-TW-WT+WW must both have positive lower bounds in both forms for a selective synergy claim. Compare focus controls and reverse. All plants for middle and position tests. Span vs each fragment, KV vs K and V separately by form. Late/early and position interactions descriptive; joint gains on G can reflect quadratic scoring. Report raw counts, strict sensitivity, no claims of spontaneous identity from teacher signals.')
    return p

def project(t,net,L,x,angle,context):
    q,k,v=net.qkv(L,x,angle)
    def split(y):
        return y[:,:,:60].reshape(8,40,3,20,128).permute(0,2,3,1,4).contiguous().flatten(0,1).transpose(1,2)
    def merge(c,y):
        return t.cat([c[:,:,:18],split(y),c[:,:,38:]],2).transpose(1,2).contiguous().transpose(1,2)
    return split(q),merge(context[0],k),merge(context[1],v)

def post(t,L,x,a):
    return x+L.self_attn.o_proj(b.pad(t,a.transpose(1,2).reshape(8,60,5120)))

def early(t,net,L,x,angle,ctx,mask):
    a=b.masked_output(t,L,*project(t,net,L,x,angle,ctx),mask)
    y=post(t,L,x,a)
    z=L.post_attention_layernorm(y)
    g=L.mlp.act_fn(L.mlp.gate_proj(z));u=L.mlp.up_proj(z)
    return y,L.mlp.down_proj(g*u),g,u

def middle(t,net,L,x,angle,ctx,mask,pack,layer,k,slots,clean,ref):
    q,key,val=project(t,net,L,x,angle,ctx)
    full=t.nn.functional.pad(slots.squeeze(-1),(18,26))[:,None,:,None]
    final=(t.arange(20,device='cuda')[None,:]==k[:,7:8]-18)[:,None,:,None]
    last=(t.arange(64,device='cuda')[None,:]==k[:,5:6])[:,None,:,None]
    # Name states of all path arms are restored to E after each block.
    if pack==6:
        for j,c in [(key,clean[0]),(val,clean[1])]:
            patch=full[:,None]&t.tensor([j is key,j is val,True],device='cuda')[None,:,None,None,None]
            j.copy_(t.where(patch.flatten(0,1),c.repeat_interleave(3,0),j))
    if pack==7:
        i=(layer-8)//4
        for j,c in [(key,clean[0]),(val,clean[1])]:
            j[i::3].copy_(t.where(full,c,j[i::3]))
    if pack==8:
        for j,c in [(key,clean[0]),(val,clean[1])]:
            j[::3].copy_(t.where(full&~last,c,j[::3]))
            j[1::3].copy_(t.where(last,c,j[1::3]))
    result=b.masked_output(t,L,q,key,val,mask)
    if pack in [8,9]:
        # Same batch and strides for the conditional swap and the original SDPA.
        for j,c in [(key,clean[0]),(val,clean[1])]:
            j.copy_(t.where(full.repeat_interleave(3,0),c.repeat_interleave(3,0),j))
        alt=b.masked_output(t,L,q,key,val,mask)
        if pack==8:result[2::3].copy_(t.where(final,alt[2::3],result[2::3]))
        else:result[::3].copy_(t.where(~final,alt[::3],result[::3]))
    y=post(t,L,x,result)
    out=(y+L.mlp(L.post_attention_layernorm(y)))[:,:60].reshape(8,3,20,-1).contiguous()
    out[:,:(1 if pack==9 else 3)]=t.where(slots[:,None],ref[:,None],out[:,:(1 if pack==9 else 3)])
    return out

def observation(t,L,q,K,V,k):
    ix=k[:,6:7]+t.arange(7,device='cuda')
    query=q.gather(2,ix[:,None,:,None].expand(-1,40,-1,128)).float()
    cols=t.arange(64,device='cuda')
    att=(query@K.float().transpose(2,3)*L.self_attn.scaling).masked_fill(cols>ix[:,None,:,None],-t.inf).softmax(-1)
    name=(cols>=18)&(cols<=k[:,5:6])
    att=att*name[:,None,None]
    last=att*(cols==k[:,5:6])[:,None,None]
    vec=att@V.float()
    return t.stack([att.sum(-1),last.sum(-1),vec.norm(dim=-1),(last@V.float()).norm(dim=-1)],-1).cpu()

def run(p,d):
    _,rows=b.inputs()
    t,old,log=b.entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        batches,m,rot=b.packed(t,net,old,rows)
        angle=tuple(t.nn.functional.pad(z[:,18:38].repeat(1,3,1),(0,0,0,4))for z in rot)
        blocks=[]
        for x,k,_ in batches:
            cut=b.maskset(t,k,m)[1]
            masks=[t.stack([z[:,:,18:38]for z in arm],1).flatten(0,1) for arm in [(m,cut,cut),(cut,cut,cut),(m,m,m)]]
            tail=b.pad(t,x)[:,None,18:38].expand(-1,3,-1,-1)
            blocks.append([x,k,b.positions(t,k,38)[0][:,18:,None],masks,[tail]*5])
        del batches
        idx=np.arange(len(rows));other=b.kernel()['wrong'][idx//4]*4+idx%4
        lens=t.tensor([r['pos'][5]-18 for r in rows],device='cuda')
        need(int(lens.max())<=10 and all(r['pos'][7]==r['pos'][5]+7 for r in rows),'layout')
        donors=t.tensor(np.stack([idx,idx^1,idx^2,other^2,other^1,idx^2],1),device='cuda')
        dist=t.arange(11,device='cuda')[None,None,:]
        aligned=(dist*lens[donors][:,:,None]/lens[:,None,None].clamp_min(1)).round().long()
        aligned[:,5]=lens[donors[:,5],None]-aligned[:,5]
        aligned.clamp_(0,10)
        doses=[]; obs=[]; pixel=[]
        log('prepared',1,42)
        for l in range(40):
            with net.block(l)as L:
                if l<8:
                    cache=[t.empty((1336,11,h),device='cuda',dtype=t.bfloat16)for h in [17408]*4+[5120]*2]
                for step in range(2 if l<8 else 1):
                    for j,r in enumerate(blocks):
                        s,k,slots,ms,branches=r
                        x=b.pad(t,s);q,K,V=net.qkv(L,x,rot)
                        ctx=(K.repeat_interleave(3,0),V.repeat_interleave(3,0))
                        sl=slice(8*j,8*j+8)
                        if l<8 and step==0:
                            first=branches[0]
                            y,down,g,u=early(t,net,L,b.pad(t,first.flatten(1,2)),angle,ctx,ms[0])
                            for n,v in enumerate((g,u,down)):
                                for off in (0,1):cache[n*2+off][sl]=v[:,20*off:20*off+11]
                            down[:,40:51].copy_(t.where(slots[:,:11],down[:,:11],down[:,40:51]))
                            branches[0]=(y+down)[:,:60].reshape_as(first).contiguous()
                            continue
                        normal=b.finish(t,L,x,b.masked_output(t,L,q,K,V,m))
                        r[0]=normal[:,:s.shape[1]].contiguous()
                        if l<8:
                            on=slots[:,:11,None].transpose(1,2)
                            dg,du,df,dd=cache[1][sl],cache[3][sl],cache[4][sl],cache[5][sl]
                            raw=(df.float()-dd.float())*on[:,0]
                            dose=raw.flatten(1).norm(dim=-1)
                            amounts=[dose[:,None]]
                            pos=t.arange(11,device='cuda')[None,:]
                            last=pos==lens[sl,None]
                            pixel.append(raw.norm(dim=-1).cpu())
                            for pack,(gs,us) in enumerate([([0,-1,1],[-1,0,1]),([2,2,3],[2,3,2]),([3,0,4],[3,0,4]),([0,0,5],[0,0,5])],1):
                                state=branches[pack].to('cuda')
                                y,down,_,_=early(t,net,L,b.pad(t,state.flatten(1,2)),angle,ctx,ms[1])
                                def branch(n,keys,base):
                                    sel=t.tensor(keys,device='cuda')
                                    ix=(donors[sl,sel,None],aligned[sl,sel])
                                    move=cache[n][ix].float()-cache[n+1][ix].float()
                                    move[:,sel<0]=0
                                    return (base[:,None].float()+move).bfloat16()
                                z=branch(0,gs,dg)*branch(2,us,du)
                                moved=L.mlp.down_proj(b.pad(t,z.flatten(1,2)))[:,:33].reshape(8,3,11,-1)
                                diff=(moved.float()-dd[:,None].float())*on
                                if pack==3:diff[:,1]=raw.roll(113,-1)
                                norm=diff.flatten(2).norm(dim=-1)
                                val=(dd[:,None].float()+diff*(dose[:,None]/norm.clamp_min(1e-12))[:,:,None,None]).bfloat16()
                                if pack==4:
                                    val[:,0]=t.where(last[:,:,None],dd,df)
                                    val[:,1]=t.where(last[:,:,None],df,dd)
                                amounts.append(((val.float()-dd[:,None].float())*on).flatten(2).norm(dim=-1))
                                local=down[:,:60].view(8,3,20,-1)[:,:,:11]
                                local.copy_(t.where(on,val,local))
                                update=(y+down)[:,:60].reshape_as(state).contiguous()
                                branches[pack]=update if pack<3 else update.cpu()
                            doses.append(t.cat(amounts,1).cpu())
                        else:
                            if l<20:obs.append(observation(t,L,q,K,V,k))
                            if l==8:
                                f,e=branches[0][:,0],branches[0][:,1]
                                last=t.arange(20,device='cuda')[None,:,None]==k[:,5,None,None]-18
                                span=t.stack([t.where(v,f,e)for v in [slots,slots&~last,last]],1)
                                branches.extend([span.cpu()]+[e[:,None].expand(-1,3,-1,-1).contiguous().cpu()]*3+[t.stack([e,e,t.where(slots,e,f)],1).cpu()])
                            if l==20:
                                branches[9][:,1]=t.where(slots,branches[0][:,0],branches[0][:,1]).cpu()
                            for i in range(10):
                                h=branches[i].to('cuda')
                                if l<20 and i>=6:
                                    update=middle(t,net,L,b.pad(t,h.flatten(1,2)),angle,ctx,ms[2],i,l,k,slots,(K,V),branches[0][:,1])
                                else:update=b.forward(t,net,L,h,angle,[ms[2]],ctx,None)
                                branches[i]=update if i<5 else update.cpu()
                        visible=t.arange(18,38,device='cuda')[None,:,None]<=k[:,7,None,None]
                        need(not ((branches[0][:,0]!=normal[:,18:38])&visible).any().item(),'natural')
                if l<8:del cache
                if l==7:
                    states=t.cat([t.cat([(v.to('cuda').float()*r[2][:,None]).sum(2) for v in r[4]],1).cpu()for r in blocks]).numpy()
                    np.save(d/'arms.npy',states)
                    del states
                log('B'+str(l),l+2,42)
        h=t.cat([t.cat([q.to('cuda')[ii,:,r[1][:,7]-18]for q in r[4]],1)for r in blocks])
        del blocks,branches,r
        score=b.p56.score56(t,net,h,log)
        need(np.isfinite(score).all() and np.array_equal(score[:,:2],np.load(U/'clock2/local/score.npy')[:,:2]),'replay')
        np.savez(d/'field.npz',score=score,dose=t.cat(doses).reshape(8,1336,-1).numpy(),donors=donors.cpu().numpy(),
            attention=t.cat(obs).reshape(12,1336,40,7,4).numpy(),position=t.cat(pixel).reshape(8,1336,11).numpy(),lens=lens.cpu().numpy()+1)
        log('saving',42,42)
if __name__=='__main__':
    p=plan(sys.argv[-1])
    b.gpu.__globals__['D']=ROOT70
    b.gpu(p,run)
