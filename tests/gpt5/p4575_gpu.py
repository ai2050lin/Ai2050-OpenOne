"""P4575. Position-specific causal cuts and B12 unit replay at two precisions."""
from p4574_forecast import *
from collections import defaultdict
ROOT75=P/'p4575'
BASE74='99dc7ced5c9ae129e64afdfbf5638746be5357332806f7f069d2cff0735c401a'
NAMES=['F','self','off14495','off390','both','focus14495','focus390','alias14495','alias390','wrong14495','wrong390','plus14495','minus14495','plus390','minus390']
T=20
pad=b.pad
masked_output=b.masked_output
def material():
    sub,rows=b.inputs()
    cases=[json.loads(v)for v in np.load(GL/'p4572/plan/cases_meta.npy',allow_pickle=True)]
    need(len(cases)==284,'new panel')
    test=[dict(ids=c['ids'],pos=[0]*4+[c['name0'],c['name1'],c['name1']+1,c['last']])for c in cases]
    rows=rows+test
    need(all(r['ids'][r['pos'][6]]==198 and r['pos'][7]==r['pos'][6]+6 and r['pos'][5]-r['pos'][4]<11 for r in rows),'suffix')
    idx=np.arange(len(rows));alt=idx^2;alt[1336:]=idx[1336:]^1
    focus=idx^1;focus[1336:]=idx[1336:]
    wrong=idx.copy();k=b.kernel()
    wrong[:1336]=k['wrong'][idx[:1336]//4]*4+idx[:1336]%4
    groups=defaultdict(list)
    for j,c in enumerate(cases[::2]):groups[c['genus'],c['gold']].append(j)
    for group in groups.values():
        for i,j in zip(group,group[1:]+group[:1]):wrong[1336+i*2:1338+i*2]=[1336+j*2,1337+j*2]
    return sub,rows,cases,np.stack([idx,focus,alt,alt[wrong]],1),wrong!=idx
def plan75(tag):
    p=plan74(tag)
    check(OUT/'final.json',BASE74)
    for key,h in jsonread(OUT/'final.json')['files'].items():
        if key.startswith('frontend/'):
            dst=ROOT75/'prior'/key
            if not dst.exists():
                check(ROOT/key,h)
                dst.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(ROOT/key,dst)
            check(dst,h)
        elif 'neuron1/local/field.npz' in key or 'unit1/local/single' in key or 'forecast/protocol' in key:check(ROOT/key,h)
    for k,h in jsonread(D74/'protocol.json')['inputs'].items():check(ROOT/k,h)
    p.update(phase=4575,parent=BASE74)
    for name in ('p4574_forecast.py','p4575_gpu.py'):p['code'][name]=sha(Path(__file__).with_name(name))
    p['design']=dict(arms=NAMES,scope='Qwen3-14B fixed local BF16, 1336 P4560 and 284 P4572 previously exposed flower prompts. No archive. Single GPU 1h cap per stage. Evaluation folds 3+4 and separate new template. Neither blind. Entire name to first newline, 11 centered last position scores.',
      early='B0..7 cut at name queries: previous piece only, first piece only with same edge budget, all earlier pieces. Retain all later computation through B12. Compare per-token hs8 change, propagated unit products. First and previous must coincide on <=2 pieces. Full trajectories pre/post attention and MLP. Compare held name D sums, token MSE, no teacher vs pooled fixed 5120 ridge, local token and position-only vs ordered prefix kernel with shared weights, teacher diagnostic separate. Need better than fixed, spelling, token and position budget on both forms including within genus, plus actual cut predictions before mechanism claim.',
      units='B12 first newline at native BF16 state. 14495 and 390 own write ablations and joint. Self subtract and restore. Donor from same name other focus (old only), other name same focus, wrong name same genus/color same focus when available. Unmatched rows excluded. Plus/minus 0.25 along unit norm down columns separate downstream gain from activation size. Compare primary native vs FP32 from B12 addition onward with identical stored weights. No donor used in advance forecast.',
      criteria='Old evaluation whole families and separately new-template families 4000 resamples. Require both forms positive lower bounds for cut minus rescue and wrong minus alias; superiority vs 390 reported separately. Centered 11 score MSE; no comparison by success filtering. Equal fixed pulses, directional derivative and signed cross-focus effects, predict against constant, static z and conditional predictions without target effects. Descriptive intervals. Numerical checks self vs F, P4574 old BF16 F and candidate cuts exactly; BF16 test panel drift from alternate runner reported separately. X: held names only, no gold. Novel template no focus donor.')
    return p
def forward(t,net,layer,state,rot,mask,context,START,capture=None):
    # [8,3,20,d] row, branch, local time; before SDPA restore original 64 source positions.
    x=pad(t,state.flatten(1,2));q,k,v=net.qkv(layer,x,rot)
    def split(y):return y[:,:,:60].reshape(8,40,3,T,128).transpose(1,2).transpose(2,3).contiguous().flatten(0,1).transpose(1,2)
    def merge(c,y):return t.cat([c[:,:,:START],split(y),c[:,:,START+T:]],2).transpose(1,2).contiguous().transpose(1,2)
    q=split(q);k=merge(context[0],k);v=merge(context[1],v)
    f=masked_output(t,layer,q,k,v,mask[0])
    h=f.transpose(1,2).reshape(8,60,5120)
    y=x+layer.self_attn.o_proj(pad(t,h))
    z=y+layer.mlp(layer.post_attention_layernorm(y))
    result=z[:,:60].reshape(8,3,T,5120).contiguous()
    if capture is not None:
        e=layer.post_attention_layernorm(y)
        prod=layer.mlp.act_fn(layer.mlp.gate_proj(e))*layer.mlp.up_proj(e)
        ii=t.arange(8,device='cuda')
        capture[0].append(prod[ii[:,None],capture[1][:,6:7]-START+20*t.arange(3,device='cuda')][:,:,[14495,390]].float())
    return result

def tail(t,net,L,x,angle,visible):
    # All arms share ONLY the causal prefix through name end. Keep 7 distinct suffix queries per arm.
    q,k,v=net.qkv(L,x,angle)
    pre=32
    def split(h):return h[:,:,pre:].reshape(8,40,15,7,128)
    scale=L.self_attn.scaling
    sp=(q[:,:,pre:]@k[:,:,:pre].transpose(-1,-2)).reshape(8,40,15,7,pre)
    ss=split(q)@split(k).transpose(-1,-2)
    alpha=(t.cat((sp,ss),-1)*scale).masked_fill(~visible,-t.inf).softmax(-1)
    prior=alpha[:,:,:,:,:pre].flatten(2,3)@v[:,:,:pre]
    suffix=(alpha[:,:,:,:,pre:]@split(v)).flatten(2,3)
    preout=t.nn.functional.scaled_dot_product_attention(q[:,:,:pre],k[:,:,:pre],v[:,:,:pre],is_causal=True,scale=scale)
    y=x+L.self_attn.o_proj(t.cat((preout,prior+suffix),2).transpose(1,2).reshape_as(x))
    return y+L.mlp(L.post_attention_layernorm(y))


def patches(t,L,z,donors):
    w=L.mlp.down_proj.weight[:,[14495,390]].T.float()
    unit=w/w.norm(dim=1,keepdim=True)
    off=z[:,:,None]*w
    a,c=off.unbind(1)
    args=[a*0,(-a+a),-a,-c,-a-c]
    for ix in donors.T[1:]:
        args.extend(((z[ix]-z)[:,:,None]*w).unbind(1))
    for u in unit:args.extend([(0.25*u).expand_as(a),(-0.25*u).expand_as(a)])
    return t.stack(args,1)
def masks(t,k,m,start):
    row=t.arange(64,device='cuda')[None,None,:,None];col=row.transpose(-1,-2)
    earlier=(row<=k[:,5,None,None,None])&(col>=start)&(col<row)
    off=[earlier&(col==row-1),earlier&(col==start),earlier]
    return t.stack([(m&~x)[:,:,start:start+20]for x in off],1).flatten(0,1)

def run(p,d):
    fp=p['stage'].startswith('float')
    _,rows,cases,donors,matched=material()
    t,old,log=b.entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices'];ii=t.arange(8,device='cuda')
        batches,m,rot=b.packed(t,net,old,rows)
        heads=[net.net.lm_head.weight[g].float() for g in net.hues]
        net.net.model.embed_tokens.to_empty(device='meta')
        if fp:net.net.lm_head.to_empty(device='meta')
        t.cuda.empty_cache()
        angle={s:tuple(t.nn.functional.pad(v[:,s:s+20].repeat(1,3,1),(0,0,0,4))for v in rot)for s in [7,18]}
        base={s:[m[:,:,s:s+20].repeat_interleave(3,0)]for s in [7,18]}
        lengths=np.array([r['pos'][6]-r['pos'][4]for r in rows])
        log('ready',1,42)
        if not fp:
            for j,r in enumerate(batches):
                start=18 if j<167 else 7
                r[2]=[b.pad(t,r[0])[:,None,start:start+20].expand(-1,3,-1,-1),masks(t,r[1],m,start)]
        for l in range(40):
            with net.block(l)as L:
                natural=[];ablated=[];parts=[];cuts=[]
                if fp and l>12:L.float()
                for j,r in enumerate(batches):
                    s,k,branches=r
                    start=18 if j<167 else 7
                    if l>12 and fp:
                        r[0]=tail(t,net,L,s,*branches)
                        continue
                    x=b.pad(t,s);q,K,V=net.qkv(L,x,rot)
                    att=b.masked_output(t,L,q,K,V,m)
                    post=x+L.self_attn.o_proj(att.transpose(1,2).reshape(8,64,5120))
                    n=L.post_attention_layernorm(post)
                    z=L.mlp.act_fn(L.mlp.gate_proj(n))*L.mlp.up_proj(n)
                    y=post+L.mlp.down_proj(z)
                    r[0]=y[:,:s.shape[1]].contiguous()
                    if l==12:natural.append(z[ii,k[:,6]][:,[14495,390]].float())
                    if fp:continue
                    ctx=(K.repeat_interleave(3,0),V.repeat_interleave(3,0))
                    if l>12:
                        for i,h in enumerate(branches):
                            branches[i]=forward(t,net,L,h,angle[start],base[start],ctx,start)
                        continue
                    alt=forward(t,net,L,branches[0],angle[start],[branches[1]] if l<8 else base[start],ctx,start,(ablated,k) if l==12 else None)
                    branches[0]=alt
                    if l<8:
                        npos=t.arange(11,device='cuda')[None,:]<(k[:,6:7]-start)
                        if j==len(batches)-1:npos[4:]=False
                        states=[x,post,y]if l==0 else [post,y]
                        parts.append(t.stack([h[:,start:start+11][npos]for h in states],1).contiguous().view(t.uint16).cpu())
                        cuts.append(alt[:,:,:11].transpose(1,2)[npos].contiguous().view(t.uint16).cpu())
                if l<8 and not fp:
                    for label,arr in [('state',parts),('cut',cuts)]:
                        v=t.cat(arr).numpy()
                        need(len(v)==lengths.sum(),'packed lengths')
                        np.save(d/f'{label}{l}.npy',v)
                if l==12:
                    clean=t.cat(natural)[:1620]
                    ref=np.load(OUT/'neuron1/local/field.npz')['rec'][12][:,[14,30],0]
                    need(np.array_equal(clean[:1336].cpu().numpy(),ref),'natural z')
                    delta=patches(t,L,clean,donors)
                    delta=t.cat([delta,delta[-1:].expand(4,-1,-1)],0)
                    dose=[]
                    for j,r in enumerate(batches):
                        s,k,_=r;sl=slice(8*j,8*j+8);start=18 if j<167 else 7
                        y=b.pad(t,s);at=k[:,6:7]+t.arange(7,device='cuda')
                        if fp:
                            suf=y[ii[:,None],at].float()[:,None].expand(-1,15,-1,-1).clone()
                            suf[:,:,0]+=delta[sl]
                            r[0]=t.cat((y[:,:32].float(),suf.flatten(1,2)),1)
                            ang=tuple(t.cat([v[:,:32],v[ii[:,None],at].repeat(1,15,1)],1).float()for v in rot)
                            vis=t.cat([(t.arange(32,device='cuda')<k[:,6:7])[:,None].expand(-1,7,-1),t.ones(7,7,device='cuda',dtype=t.bool).tril().expand(8,-1,-1)],-1)
                            r[2]=(ang,vis[:,None,None])
                            dose.append(delta[sl].norm(dim=-1).cpu())
                        else:
                            val=y[:,start:start+20,None].expand(-1,-1,15,-1).clone()
                            orig=val[ii,k[:,6]-start].float()
                            val[ii,k[:,6]-start]=(orig+delta[sl]).bfloat16()
                            dose.append((val[ii,k[:,6]-start].float()-orig).norm(dim=-1).cpu())
                            r[2]=[v.contiguous()for v in val.transpose(1,2).split(3,1)]
                    np.savez(d/'site.npz',z=clean.cpu().numpy(),dose=t.cat(dose)[:1620].numpy(),matched=matched,donors=donors,lengths=lengths,
                        cut=t.cat(ablated)[:1620].cpu().numpy() if not fp else np.empty(0))
                    del delta
                    t.cuda.empty_cache()
                log('B'+str(l),l+2,42)
        if fp:
            h=t.cat([r[0][:,38::7]for r in batches])
            norm=net.net.model.norm.float()
            scores=t.stack([t.logsumexp(norm(h)@head.T,-1)for head in heads],2).cpu().numpy()
        else:
            h=t.cat([t.cat([v[ii,:,r[1][:,7]-(18 if j<167 else 7)]for v in r[2]],1)for j,r in enumerate(batches)])
            del batches
            scores=b.p56.score56(t,net,h,log)[:,:,:11]
        scores=scores[:1620]
        np.save(d/'score.npy',scores)
        need(np.isfinite(scores).all()and np.array_equal(scores[:,0],scores[:,1]),'null')
        if not fp:
            old1=np.load(OUT/'unit1/local/single.npz')
            need(np.array_equal(scores[:1336,0],np.load(OUT/'neuron1/local/field.npz')['score'][:,0,:11])and np.array_equal(scores[old1['ids'],2],old1['score'][:,15,:11]),'replay')
        log('done',42,42)
if __name__=='__main__':
    p=plan75(sys.argv[-1])
    b.gpu.__globals__['D']=ROOT75
    b.gpu(p,run)
