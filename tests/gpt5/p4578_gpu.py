"""P4578. Fixed-query factorial and hard attention masks, native BF16."""
from p4577_gpu import *
ROOT78=P/'p4578'
PR77='785cdbea9664eed7910bf4b90bd48d4899905835f076fcaab02a4a1259e90bfa'
OLD77=HOME/'cross2/local'
def protocol(tag):
    p=plan(tag)
    check(HOME/'final.json',PR77)
    for f,h in jsonread(HOME/'final.json')['files'].items():
        if f.endswith('.py') or '/cross2/' in f or f.endswith('/analysis/input.npz'):check(ROOT/f,h)
    bank=p['design']['bank']
    need(bank==jsonread(OLD77.parent/'offline_plan.json')['design']['bank'] and bank['suffix'][3]==' flower','material')
    p.update(phase=4578,parent=PR77)
    p['code'][Path(__file__).name]=sha(Path(__file__))
    p['design']=dict(bank=bank,
      scope='Offline Qwen3-14B BF16 single GPU <=1h. No client, weights, upload. Exposed paired 580 species x 2 forms x 2 focus x 2 templates. No filtering. Reuse P4577 endpoints and predictors. New joint interventions require fresh native reference K/V. No independent replication.',
      reference='F intact. E cut B0:7 name previous piece for name queries only. Branches start from all seven suffix tokens. Live query, suffix keys and values renewed at each block. Earlier prefix identical, source name all pieces only. Compare 11 centered color scores at last suffix, native class ties first.',
      packs=['E to F late swaps','E to F B13 swaps','F to E late swaps','F to E B13 swaps','F hard masks late'],
      order='Rows [2320,5,9,11]. Late 0..7 bitmask A=1 B20:25 B=2 B26:31 C=4 B32:39 use opposite K,V only on named windows. Arm 8 hard mask all windows. B13 start hs12, bits N=1 newline W=2 flower R=4 other five, K,V exchange to specified queries only in B13, arm8 B12 entire as adjacent control. Hard F pack 0..7 active bits remove name keys for all suffix queries and renormalize, 8 B14 entire exchange. Hard mask may change task. Hold hs20 fixed within each late pack, compare across packs at identical later name content by complement. No layerwise resetting.',
      checks='All pack arm0 native equality at each active block. F/E self, all late swaps replay P4577 exactly both frames. Hard duplicate, B13 per-position recombination exact after B13. Abort on mismatch.',
      gates='G=1-SSE(arm,target)/SSE(E,F). 4000 family resamples pointwise 95% paired. For both frames, old/new genera and directions require lower bound >0 for full late vs hs20 inheritance alone, each leave-one loss, and B13 full vs B12, newline vs flower and rest. B14 F sensitivity. No pooled-only universal claim. Compare total effects of hs20 and rereading averaged over all other source settings. Hard mask recovery vs all masked F. Track state errors independently through B40 input before last normalization.',
      law='Predict signed triple response by single sum, second order inclusion-exclusion, vs single or pair. Require G on signed delta >=.80 and improvement over best single for all groups and directions, same threshold for pair reconstruction vs best pair. Diagnostic given observed components only. Walsh orthogonal decomposition across 16 late state+name source combinations. Ahead train old 142 genera-panel plants -> new 438 plants using frozen P4577 embedding, name and h8 queries kernel ridge1 to predict signed window, B13 and combined changes, test transfer and focus. Within-genus diagnostic only.')
    return p

def intervene(t,net,L,h,angle,ctx,kind,l,mask,name,idx):
    x=pad(t,h.flatten(1,2))
    def pieces(u):return tile(t,u[:,:,:63].transpose(1,2).contiguous())
    q,k,v=map(pieces,net.qkv(L,x,angle))
    (_,rk,rv),(_,dk,dv)=ctx
    def merge(src,patch):
        out=src[:,None].expand(-1,9,-1,-1,-1).clone()
        return out.scatter_(3,idx,patch)
    k=merge(rk,k);v=merge(rv,v)
    def att(m):
        def dense(z):return z.flatten(0,1).transpose(1,2).contiguous().transpose(1,2)
        return masked_output(t,L,dense(q),dense(k),dense(v),m.flatten(0,1)).reshape(8,9,40,7,128)
    def replace(arms):
        loc=name.transpose(-1,-2)[:,None]
        for dest,src in [(k,dk),(v,dv)]:
            dest[:,arms]=t.where(loc,src[:,None],dest[:,arms])
    live=mask[:,None].expand(-1,9,-1,-1,-1)
    if kind==1 and l==13:
        a=att(live)
        replace(slice(1,8))
        mix=att(live)
        for j in range(1,8):
            for pos,bit in enumerate((1,4,4,2,4,4,4)):
                if j&bit:a[:,j,:,pos]=mix[:,j,:,pos]
    else:
        if kind==1 and l==12 or kind==2 and l==14:replace(slice(8,9))
        if kind!=1 and l>=20:
            bit=1 if l<26 else 2 if l<32 else 4
            arms=[j for j in range(8)if j&bit]
            live=live.clone()
            if kind==0:
                replace(arms)
                live[:,8]&=~name
            else:live[:,arms]&=~name[:,None]
        a=att(live)
    post=x+L.self_attn.o_proj(pad(t,a.transpose(2,3).reshape(8,63,5120)))
    return (post+L.mlp(L.post_attention_layernorm(post)))[:,:63].reshape_as(h).contiguous()

def compute78(t,net,old,log,d,rows,frame):
    batches,m,rot=b.packed(t,net,old,rows)
    net.net.model.embed_tokens.to_empty(device='meta')
    ii=t.arange(8,device='cuda')
    start=rows[0]['pos'][4]
    cols=t.arange(64,device='cuda')[None,None,None]
    row=cols.transpose(-1,-2)
    for r in batches:r[2]=[r[0],r[0]];r[0]=[None]*5
    t.cuda.empty_cache()
    for l in range(40):
        with net.block(l)as L:
            checks=[];chain=[];init=[]
            for states,k,ref in batches:
                at=k[:,6:7]+t.arange(7,device='cuda')
                name=(cols>=start)&(cols<k[:,6,None,None,None])
                off=m&~((row<=k[:,5,None,None,None])&col_condition(cols,row,start)) if l<8 else m
                if l in (12,14,20):
                    if l==20:init.append(t.stack([z[ii[:,None],at]for z in ref],1).view(t.uint16).cpu().numpy())
                    for j in ({12:[1,3],14:[4],20:[0,2]}[l]):
                        states[j]=ref[int(j<2)][ii[:,None],at][:,None].expand(-1,9,-1,-1)
                ctx=[]
                for i,h in enumerate(ref):
                    y,kv=reference(t,net,L,pad(t,h),m if i==0 else off,rot)
                    ref[i]=y[:,:h.shape[1]].contiguous()
                    ctx.append(kv)
                if l<12:continue
                mask=cols<=at[:,None,:,None]
                idx=at[:,None,None,:,None].expand(-1,9,40,-1,128)
                angle=tuple(t.nn.functional.pad(z[ii[:,None],at].repeat(1,9,1),(0,0,0,1))for z in rot)
                dst=[z[ii[:,None],at]for z in ref]
                errs=[]
                for j,u in enumerate(states):
                    if u is None:continue
                    src=int(j<2)
                    z=intervene(t,net,L,u.to('cuda'),angle,[ctx[src],ctx[1-src]],2 if j==4 else j%2,l,mask,name,idx)
                    checks.append(t.eq(z[:,0],dst[src]).all())
                    if l==13:
                        solo=t.stack([z[:,bit,pos] for pos,bit in enumerate((1,4,4,2,4,4,4))],1)
                        checks.append(t.eq(solo,z[:,7]).all())
                        for maskid in range(1,7):
                            expected=t.stack([z[:,7 if maskid&bit else 0,pos]for pos,bit in enumerate((1,4,4,2,4,4,4))],1)
                            checks.append(t.eq(expected,z[:,maskid]).all())
                    if j==4 and l>=20:checks.append(t.eq(z[:,7],states[2][:,8]).all())
                    if l in (13,19,25,31,39):
                        diff=z.float()-dst[src][:,None].float()
                        goal=(dst[1-src].float()-dst[src].float())[:,None]
                        errs.append(t.stack([diff.square().mean(-1),(diff-goal).square().mean(-1)],-1))
                    states[j]=z.cpu() if j==4 and l<39 else z
                    if j==4 and l==39:states[j]=z[:,:,-1:].clone()
                if errs:chain.append(t.stack(errs,1).cpu().numpy())
            if init:np.save(d/f'hs20_{frame}.npy',np.concatenate(init))
            if chain:np.save(d/f'trace_{frame}_{l}.npy',np.concatenate(chain))
            if checks:need(t.stack(checks).all().item(),f'replay at B{l}')
        log(f'T{frame} B{l}',frame*41+l+1,82)
    h=t.cat([t.cat([v[:,:,-1]for v in r[0]],1)for r in batches])
    del batches
    score=b.p56.score56(t,net,h,lambda *args:None)[:,:,:11].reshape(-1,5,9,11)
    np.save(d/f'score_{frame}.npy',score)
    prior=np.load(OLD77/f'score_{frame}.npy')
    need(np.isfinite(score).all() and np.array_equal(score[:,[0,2],0],prior[:,:,0]) and
         np.array_equal(score[:,[0,2],7],prior[:,:,2]) and np.array_equal(score[:,4,7],score[:,2,8]),'score replay')
    log(f'T{frame} done',frame*41+41,82)
def execute78(p,d):
    t,old,log=b.entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        for frame,rows in enumerate(p['design']['bank']['sets']):
            if frame:net.load('model.embed_tokens')
            compute78(t,net,old,log,d,rows,frame)
            t.cuda.empty_cache()
if __name__=='__main__':
    p=protocol(sys.argv[-1]);b.gpu.__globals__['D']=ROOT78
    b.gpu(p,execute78)
