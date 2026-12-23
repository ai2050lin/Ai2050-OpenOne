"""P4579 QKV and controlled history mediation. All data local."""
from p4578_gpu import *
HOME79=P/'p4579'
OLD78=ROOT78/'fixed1/local'
PRE78='b90e3264608e13610daf044b774dd2bbd5de0d5554fe8d388cb89b087c6b6262'
FEATURE=['Q','attention','write','gate','up','product','MLP','residual']
def freeze79(tag):
    p=protocol(tag)
    check(ROOT78/'final.json',PRE78)
    for fn,h in jsonread(ROOT78/'final.json')['files'].items():check(ROOT/fn,h)
    need(p['design']['bank']==jsonread(OLD78.parent/'offline_plan.json')['design']['bank'],'panel')
    for n in ('p4578_gpu.py',Path(__file__).name):p['code'][n]=sha(Path(__file__).with_name(n))
    p.update(phase=4579,parent=PRE78)
    p['design']=dict(bank=p['design']['bank'],scope='Frozen local Qwen3-14B BF16 implicit flowers. <1 h per GPU job, offline, no client. P4578 exposed 580 plants x 2 names x 2 focus x 2 frames. New subarms require live K,V, Q and MLP. All questions retained. E and F previous name edge cut or normal as P4578.',
      packs='0 E,1 E with A restored,2 F,3 F with A damaged. Seven query slots fixed within pack at hs26 only. A changes name K/V B20..25. On B26..31 bit1=Q all 7 queries opposite full native donor, 2=K name only and 4=V name only opposite donor. 0..7 factorial, 8 rotated V delta within head by 37. Non-name K,V live. All stop at B32. C original recipient.',
      clamp='4 E and 5 F. Slots 0:4 from A native, 4:8 from A changed. Replay Q, SiLU(gate), up or gate and up jointly from opposite A history arm0, same B name source, all 7 queries B26..31. Slot 8 blocks name edges on B of native A. Not permanent edits. No claim of mediation exclusivity.',
      check='Exact native self, A and B plus AB endpoints identical to P4578. hs20 exact, native unclamped streams checked at every step. No future inputs. Same final 11 centered scores. Abort on drift.',
      stats='G=1-SSE(arm,opposite native)/SSE(F,E), deltaG vs own history. R=1-SSE(predicted change,actual)/SSE(actual). A replay uses opposite A as target and A difference as denominator. 4000 paired family bootstrap pointwise 95%. Require lower>0 for V over K,Q,rotated, KV over V, QKV over KV, paired A clamp over zero and both vs each branch across old/new, directions, histories and frames. Compare actual QKV response to sum of singles, and pair inclusion exclusion vs best measured single/pair. Require R>=.8 plus improvement lower>0. A x B interaction vs additive. No selection on test.',
      dynamics='Relative energy of changes to Q, selection distribution, O write, SiLU, up, product, MLP and residual under A swap at each block. Recompute FP32 softmax diagnostic. Symmetric product decomposition. Secondary kernel ridge1 old 142 to new 438 signed B effects before intervention. Compare clean hs8, hs20, hs26 plus name vs query vs length, form, focus, embedding. Distinguish within genus and change with focus.')
    return p
def step(t,net,L,h,angle,ctx,l,mask,name,idx,ii,at,donors=None):
    x=pad(t,h.flatten(1,2))
    def pieces(u):return tile(t,u[:,:,:63].transpose(1,2).contiguous())
    q,k,v=map(pieces,net.qkv(L,x,angle))
    (_,rk,rv),(dq,dk,dv)=ctx
    def merge(src,patch):
        return src[:,None].expand(-1,9,-1,-1,-1).clone().scatter_(3,idx,patch)
    k=merge(rk,k);v=merge(rv,v)
    live=mask[:,None].expand(-1,9,-1,-1,-1)
    base=None
    if l<32:
        if donors is None:
            q[:,1:8:2]=from_pos(dq,ii,at)[:,None]
            loc=name.transpose(-1,-2)
            for dest,src,arms in [(k,dk,[2,3,6,7]),(v,dv,[4,5,6,7])]:
                dest[:,arms]=t.where(loc[:,None],src[:,None],dest[:,arms])
            v[:,8]=t.where(loc,(rv.float()+(dv.float()-rv.float()).roll(37,-1)).bfloat16(),v[:,8])
            alpha=(q[:,0].float()@k[:,0].float().transpose(2,3))*L.self_attn.scaling
            alpha=alpha.masked_fill(~mask,-t.inf).softmax(-1)
        else:
            for i in range(2):q[:,4*i]=donors[1-i][0]
            live=live.clone();live[:,8]&=~name
    def dense(z):return z.flatten(0,1).transpose(1,2).contiguous().transpose(1,2)
    a=masked_output(t,L,dense(q),dense(k),dense(v),live.flatten(0,1)).reshape(8,9,40,7,128)
    w=L.self_attn.o_proj(pad(t,a.transpose(2,3).reshape(8,63,5120)))
    post=x+w
    r=L.post_attention_layernorm(post)
    if l<32:
        g=L.mlp.act_fn(L.mlp.gate_proj(r));u=L.mlp.up_proj(r)
        if donors is not None:
            for i in range(2):
                other=donors[1-i]
                for off in (1,3):g[:,7*(4*i+off):7*(4*i+off+1)]=other[3]
                for off in (2,3):u[:,7*(4*i+off):7*(4*i+off+1)]=other[4]
        p=g*u
        m=L.mlp.down_proj(p)
        if donors is None:
            base=(q[:,0].clone(),alpha,w[:,:7].clone(),g[:,:7].clone(),u[:,:7].clone(),p[:,:7].clone(),m[:,:7].clone(),(post[:,:7]+m[:,:7]))
    else:m=L.mlp(r)
    return (post+m)[:,:63].reshape_as(h).contiguous(),base

def measure(t,a,b0,name):
    def sq(z):return z.square().mean(-1)
    def flat(z):return z.transpose(1,2).flatten(2) if z.ndim==4 else z
    out=[]
    for x,y in zip(a,b0):
        x=flat(x.float());y=flat(y.float())
        out.extend([sq(x),sq(y-x)])
    for v in (a,b0):out.append((v[1]*name).sum(-1).mean(1))
    g,u=a[3].float(),a[4].float()
    h,v=b0[3].float(),b0[4].float()
    dg=(h-g)*(v+u)*.5;du=(v-u)*(g+h)*.5
    out.extend([sq(dg),sq(du),(dg*du).mean(-1),sq(h*v-g*u),((g>0)!=(h>0)).float().mean(-1)])
    return t.stack(out,-1)

def compute79(t,net,old,log,d,rows,f):
    batches,m,rot=b.packed(t,net,old,rows)
    net.net.model.embed_tokens.to_empty(device='meta')
    ii=t.arange(8,device='cuda')
    start=rows[0]['pos'][4]
    cols=t.arange(64,device='cuda')[None,None,None]
    row=cols.transpose(-1,-2)
    for r in batches:r[2]=[r[0],r[0]];r[0]=[]
    t.cuda.empty_cache()
    prev=np.load(OLD78/f'hs20_{f}.npy',mmap_mode='r')
    for l in range(40):
        with net.block(l)as L:
            checks=[];stats=[];init=[]
            for batch,(states,k,ref) in enumerate(batches):
                at=k[:,6:7]+t.arange(7,device='cuda')
                name=(cols>=start)&(cols<k[:,6,None,None,None])
                off=m&~((row<=k[:,5,None,None,None])&col_condition(cols,row,start)) if l<8 else m
                if l==20:
                    z=t.stack([x[ii[:,None],at]for x in ref],1)
                    need(np.array_equal(z.view(t.uint16).cpu().numpy(),prev[8*batch:8*batch+8]),'hs20')
                    states.extend([z[:,j:j+1].expand(-1,9,-1,-1)for j in (1,0)])
                if l==26:
                    z=t.cat([a[:,:2]for a in states],1)
                    init.append(z.view(t.uint16).cpu().numpy())
                    states[:]=[z[:,j:j+1].expand(-1,9,-1,-1)for j in range(4)]
                    states.extend([z[:,[j]*4+[j+1]*4+[j]]for j in (0,2)])
                ctx=[]
                for i,h in enumerate(ref):
                    y,kv=reference(t,net,L,pad(t,h),m if i==0 else off,rot)
                    ref[i]=y[:,:h.shape[1]].contiguous()
                    ctx.append(kv)
                if l<20:continue
                mask=cols<=at[:,None,:,None]
                idx=at[:,None,None,:,None].expand(-1,9,40,-1,128)
                angle=tuple(t.nn.functional.pad(z[ii[:,None],at].repeat(1,9,1),(0,0,0,1))for z in rot)
                buf=[]
                for j,u in enumerate(states):
                    src=1-(j if l<26 else j//2 if j<4 else j-4)
                    pair=[ctx[src],ctx[1-src]]
                    if l<26:
                        z=intervene(t,net,L,u,angle,pair,0,l,mask,name,idx)
                    else:
                        z,obs=step(t,net,L,u.to('cuda'),angle,pair,l,mask,name,idx,ii,at,None if j<4 else buf[(j-4)*2:(j-3)*2])
                        if j<4:buf.append(obs)
                    if l<26 or j in (0,2):checks.append(t.eq(z[:,0],ref[src][ii[:,None],at]).all())
                    if l==39:states[j]=z[:,:,-1:].contiguous().cpu()
                    else:states[j]=z.cpu() if j>=4 else z
                if 26<=l<32:
                    stats.append(t.stack([measure(t,buf[j],buf[j+1],name) for j in (0,2)],1))
            if checks:need(t.stack(checks).all().item(),f'native replay B{l}')
            if stats:np.save(d/f'dynamics_{f}_{l}.npy',t.cat(stats).cpu().numpy())
            if init:np.save(d/f'hs26_{f}.npy',np.concatenate(init))
        if l>=26:t.cuda.empty_cache()
        log(f'T{f} B{l}',f*41+l+1,82)
    h=t.cat([t.cat([v[:,:,-1]for v in r[0]],1)for r in batches])
    del batches
    t.cuda.empty_cache()
    scores=[]
    for chunk in h.split(9,dim=1):
        scores.append(b.p56.score56(t,net,chunk.contiguous().cuda(),lambda *args:None)[:,:,:11])
        t.cuda.empty_cache()
    score=np.stack(scores,axis=1)
    np.save(d/f'score_{f}.npy',score)
    prior=np.load(OLD78/f'score_{f}.npy')
    need(np.isfinite(score).all(),'finite')
    for j in range(4):
        for bit in range(2):
            need(np.array_equal(score[:,j,6*bit],prior[:,j//2*2,j%2+2*bit]),f'P4578 {j} {bit}')
    log(f'T{f} done',f*41+41,82)
def execute79(p,d):
    t,old,log=b.entry(d)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        for f,rows in enumerate(p['design']['bank']['sets']):
            if f:net.load('model.embed_tokens')
            compute79(t,net,old,log,d,rows,f)
            t.cuda.empty_cache()
if __name__=='__main__':
    p=freeze79(sys.argv[-1]);b.gpu.__globals__['D']=HOME79
    b.gpu(p,execute79)
