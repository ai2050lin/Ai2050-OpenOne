"""Within-name causal clock, Qwen3-14B. No answer or alias in any patch."""
import sys
sys.setrecursionlimit(5000)
import p4561_heads as b
from p4565_base import *
import shutil

U=P/'p4569'
B=P/'p4560'
LAST=P/'p4566'
PRIOR='9d476256bd3b837526ff30c2fa540cbbf3cdf05d7c251ffd7f6d1e39d1c02824'
V61='3cfa3846079fa12ad3471275ac0015e1440f8d5ac8f79f9ad21f4ed484fc8166'
ARMS=['F','E','prefix','gate','up','both','rollGate','rollUp']+['cut'+str(i)for i in range(8)]+['save'+str(i)for i in range(8)]
def prepare(tag):
    check_write(P,6*2**30)
    check(LAST/'final.json',PRIOR)
    check(P/'p4561/final.json',V61)
    check(B/'final.json',b.PREV)
    check(P/'p4568/audit.json','e35a9a3a916becc348fad901500711cae1f9fac57daf1ea14fbb27117092aafd')
    for f,h in jsonread(P/'p4568/audit.json')['sources'].items():check(ROOT/f,h)
    doc=jsonread(P/'p4561/final.json')
    check(P/'p4561/heads/local/index.json',doc['success']['heads'])
    pl=P/'p4561/heads/offline_plan.json'
    check(pl,jsonread(pl.parent/'local/index.json')['plan'])
    plan=jsonread(pl)
    for f,h in plan['code'].items():check(Path(__file__).with_name(f),h)
    for stage in ('kernel','retrieve','early'):
        root=B/stage/'local'
        check(root/'index.json',jsonread(B/'final.json')['success'][stage])
        for f,h in jsonread(root/'index.json')['files'].items():check(root/f,h)
    need(plan['offline'] and not plan['receipt']and plan['snapshot']==jsonread(OLD/'capture/offline_plan.json')['snapshot'],'offline')
    plan.update(stage=tag,phase=4569,parent=V61,dependencies=dict(phase66=PRIOR,phase60=b.PREV))
    plan['code'][Path(__file__).name]=sha(Path(__file__))
    plan['environment'].update(remainingMiB=5400)
    plan['provenance']['git_sha']=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    plan['design']=dict(arms=ARMS,budgetMiB=5400,cuda=True,
        scope='334 previously exposed plants x 2 names x 2 focus. Qwen3-14B BF16 offline, labelling only for scoring. 1h GPU cap. row=4*owner+2*form+focus, arms distinct. No training, blind claims, or parameter edits.',
        method='E cuts all earlier name edges at name queries in B0..7 only. prefix cuts equal edge counts from prefix instead. cutj removes B j alone; savej allows B j alone. gate/up/both start on E and clamp post-SiLU gate, up or both to same-prompt clean value at all name positions in B0..7. rollGate and rollUp add the same incoming component delta cyclically shifted by 113 neurons, pre-product dose only, off-manifold controls. No other-name donor. Other queries evolve. Natural and E replay bitwise outputs vs P4560; F gate products vs P4563. Measure pooled name after attention and after MLP. Keep E and F last product BF16 for comparison. All other links flow freely.',
        primary='P4560 strict 42, 13 genera, 10 families, competing same genus/hue. Compare both-sides retrained centering as prior F/E replication then fixed natural gallery, native F training-fold means for isolated source intervention. Other name and opposite focus xor3. Equal genus top1 fractional ties and true-minus-best wrong cosine, 4000 family bootstrap; both forms. Preselected early B0 necessity F-cut0 and rescue save0-E, compare with mean of 7 other windows on fixed-gallery top1, require positive lower bounds for both directions for priority. Gate and up rescue vs E and rolled counterpart need positive bounds both ways. Additional layer and intermediate contrasts descriptive. No color mechanism claim from retrieval alone. Report unselected 179 and 11-class behavior all 1336, no filtering on model answer. Extra baselines embedding, length, spelling, fixed head controls P4561. No extrapolation.')
    if not U.exists():
        U.mkdir()
        for f,h in jsonread(LAST/'final.json')['files'].items():
            if f.startswith('frontend/'):
                check(ROOT/f,h)
                dst=U/'prior'/f
                dst.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(ROOT/f,dst)
    return plan

def early(t,net,L,x,rot,context,mask,group,slots,teacher,ii,last):
    # Pack three independent 20-position branches, preserving original RoPE and prefix K/V.
    h=b.pad(t,x.flatten(1,2))
    def split(y):
        return y[:,:,:60].reshape(8,40,3,20,128).permute(0,2,3,1,4).contiguous().flatten(0,1).transpose(1,2)
    def merge(c,y):
        return t.cat([c[:,:,:18],split(y),c[:,:,38:]],2).transpose(1,2).contiguous().transpose(1,2)
    q,k,v=net.qkv(L,h,rot)
    a=b.masked_output(t,L,split(q),merge(context[0],k),merge(context[1],v),mask)
    post=h+L.self_attn.o_proj(b.pad(t,a.transpose(1,2).reshape(8,60,5120)))
    if group>2:
        return (post+L.mlp(L.post_attention_layernorm(post)))[:,:60].reshape_as(x).contiguous()
    m=L.mlp
    inp=L.post_attention_layernorm(post)
    g=m.act_fn(m.gate_proj(inp));u=m.up_proj(inp)
    if group==0:
        teacher.extend([g[:,:20],u[:,:20]])
    else:
        for offset,source,target in [(0,teacher[0],g),(1,teacher[1],u)]:
            local=target[:,20*offset:20*(offset+1)]
            patch=source if group==1 else (local.float()+(source.float()-local.float()).roll(113,-1)).to(local.dtype)
            local.copy_(t.where(slots,patch,local))
            if group==1:
                local=target[:,40:60]
                local.copy_(t.where(slots,source,local))
    z=g*u
    if group==0:
        teacher.extend([post[:,:60].reshape_as(x),z[ii,last],z[ii,last+20]])
    return (post+m.down_proj(z))[:,:60].reshape_as(x).contiguous()

def run(p,d):
    _,rows=b.inputs()
    t,old,log=b.entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        batches,m,rot=b.packed(t,net,old,rows)
        angle=tuple(t.nn.functional.pad(z[:,18:38].repeat(1,3,1),(0,0,0,4))for z in rot)
        blocks=[]
        for x,k,_ in batches:
            mm=b.maskset(t,k,m)
            masks=t.stack([mm[i][:,:,18:38]for i in [0,1,4]],1)
            tail=b.pad(t,x)[:,None,18:38].expand(-1,3,-1,-1)
            blocks.append([x,k,b.positions(t,k,38)[0][:,18:,None],masks,[tail]*8])
        del batches
        log('prepared',1,41)
        for l in range(40):
            trace=[];products=[]
            types=[0,1,2,1,1,1,1,1]+[int(j==l) for j in range(8)]+[int(j!=l)for j in range(8)]
            with net.block(l)as L:
                for j,r in enumerate(blocks):
                    s,k,slots,ms,branches=r
                    x=b.pad(t,s)
                    q,K,V=net.qkv(L,x,rot)
                    y=b.finish(t,L,x,b.masked_output(t,L,q,K,V,m))
                    r[0]=y[:,:s.shape[1]].contiguous()
                    context=(K.repeat_interleave(3,0),V.repeat_interleave(3,0))
                    teacher=[]
                    for i in range(8):
                        # Stage three packs on host in native BF16 between blocks.
                        if i>=5:branches[i]=branches[i].to('cuda')
                        if l<8:
                            mask=t.stack([ms[:,a]for a in types[3*i:3*i+3]],1).flatten(0,1)
                            branches[i]=early(t,net,L,branches[i],angle,context,mask,i,slots,teacher,ii,k[:,5]-18)
                        else:branches[i]=b.forward(t,net,L,branches[i],angle,[ms[:,0].repeat_interleave(3,0)],context,None)
                        if i>=5:branches[i]=branches[i].cpu()
                    visible=t.arange(18,38,device='cuda')[None,:,None]<=k[:,7,None,None]
                    need(not ((branches[0][:,0]!=y[:,18:38])&visible).any().item(),'replay B'+str(l))
                    if l<8:
                        sums=lambda v:(v.float()*slots[:,None]).sum(2)
                        trace.append(t.stack([sums(teacher[2]),sums(branches[0])],1).cpu())
                        products.append(t.stack(teacher[3:],1).cpu())
                if l<8:
                    prod=b.freeze(t,t.cat(products))
                    oldz=np.load(OLD/'capture/local'/('z%d.npy'%l),mmap_mode='r')
                    need(np.array_equal(prod[:,0],oldz[:1336,0]),'native product')
                    np.save(d/('cutZ%d.npy'%l),prod[:,1])
                    np.save(d/('steps%d.npy'%l),t.cat(trace).numpy())
                if l==7:
                    pool=np.lib.format.open_memmap(d/'arms.npy',mode='w+',dtype='float32',shape=(1336,24,5120))
                    for j,r in enumerate(blocks):
                        for i,v in enumerate(r[4]):
                            pool[8*j:8*j+8,3*i:3*i+3]=(v.to('cuda').float()*r[2][:,None]).sum(2).cpu().numpy()
                    pool.flush()
                    need(np.allclose(pool[:,:2],np.load(B/'early/local/pool8.npy')[:,:2],atol=1e-5,rtol=1e-6),'name sums')
                    del pool
                log('B'+str(l),l+2,42)
        h=t.cat([t.cat([q.to('cuda')[ii,:,r[1][:,7]-18] for q in r[4]],1)for r in blocks])
        del blocks,branches,r
        score=b.p56.score56(t,net,h,log)
        need(np.array_equal(score[:,:2],b.orig()[:,:2]),'old BF16 scores')
        mono=np.array([r['pos'][4]==r['pos'][5] for r in rows])
        need(np.isfinite(score).all()and (score[mono]==score[mono,:1]).all(),'one piece')
        np.save(d/'score.npy',score)
        log('saving',42,42)

if __name__=='__main__':
    plan=prepare(sys.argv[-1])
    b.gpu.__globals__['D']=U
    b.gpu(plan,run)
