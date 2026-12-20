"""Approximate previous-name scores only. Restore estimated gated products from P. Absolute variants start from embeddings."""
from p4544_driver import *
from p4544_learn import LEARN
METHODS=['frame','lag','top','random','otherK','last','exact']
NAMES=['F','W','P','restore']+METHODS+['topB','topC','topAll','topState','lastState']
DESIGN=dict(SCOPE44,learn=LEARN,cuda=True,seconds=3000,arms=NAMES,
 test='Disjoint dev families select 16 of 128 native q_i[r]*k_j[r] products per head to estimate previous-name attention logits, intercept by lag. Keep actual frame and self scores, relative positions, earlier V, O, RMS and MLP. Compare lag intercept alone, random 16, wrong earlier K (from recipient), only one preceding name token (last, exact logit), no preceding name tokens (frame), oracle support and amplitude (exact). Use same P4543 frame prediction at A across sparse comparisons, edit B,C only, topB/topC restrict to one group; topAll also covers A. At each position select 256 by predicted |zD-zP| times down norm; add predicted differences to P at those units. Full hidden variants topState/lastState reconstruct B0 for all positions from A onwards using estimated attention and full MLP. Before A untouched. No labels. Retain actual O and V for controls. Frozen score bases for prompt and self.',
 gate='Primary alias 382 pairs, paired gain over frame, lag, random, otherK must have positive lower 95% on both orders native and FP32 read, and for B and C MLP recovery measured on raw gated products vs W-P. Report last and absolute states separately. Also condition on >=2 earlier tokens to isolate trivial one-edge agreement for last. Compare top with last in both, prefer lower-cost law only if its point errors no worse in all. Control F/W/P/restore, frame must reproduce P4543. Compare same-color damage, cross-name limitations. No external validation.',
 files='hs12,h40 store arms 4: only. units names in design, quality for B0 before route-specific group masking, feat=[logZ squared error,true logZ increment squared,previous mass abs error,true previous mass, edge squared error,edge signal vs lag,edges]; feat against FP32 explicit QK and softmax, omitted edges have no logit metric. top IDs and aggregate z errors relative to donor orientation.')
def initial(t,net,layer,x,mask,rot,kk,ii,fit,abc,span):
    if 'coef' not in fit:
        with np.load(D/'fit/local/qk.npz') as w:
            for n in ['coef','bias']:fit[n]=t.tensor(w[n],device='cuda',dtype=t.float32)
    q,k,v,h,b,op,fn=parts(t,net,layer,x,mask,rot)
    F=x+op(h);_,_,z,m=fn(F);F=F+m
    require(t.equal(F,layer(x,attention_mask=mask,position_embeddings=rot,use_cache=False)),'baseline')
    peer=ii^1;loc=ii[:,None];sub=kk[:,:-1];width=sub.shape[1]
    def get(y):return y[peer[:,None],sub]
    y=x+op(b);_,_,zp,mp=fn(y)
    base=get(zp);P=get(y);truth=get(z).float()-base.float()
    sa=layer.self_attn;scale=sa.scaling
    ar=t.arange(64,device=x.device)
    gaps=ar[:,None]-ar[None,:]
    prev=span[:,None,None,:]&(gaps>0)
    within=mask&~prev
    nearest=mask&(~prev|(gaps==1))
    bins=(gaps-1).clamp(0,3)
    real=(q.float()@k.float().transpose(-1,-2))*scale
    def approx(i,keys):
        return ((q.float()*fit['coef'][None,:,i,None,:])@keys.float().transpose(-1,-2))*scale+fit['bias'][:,i,:][:,bins][None]
    lag=fit['bias'][:,0,:][:,bins][None].expand_as(real)
    values=[real,lag,approx(1,k),approx(2,k),approx(1,k[peer]),real,real]
    def summarize(a):
        s=a.logsumexp(-1)
        mass=(a.softmax(-1)*prev).sum(-1)
        return s,mass
    def natural(vv,allowed):
        return t.nn.functional.scaled_dot_product_attention(q,k,vv,attn_mask=allowed,scale=scale)
    def after(out):
        r=x+op(out);_,_,zz,mm=fn(r)
        return get(zz).float(),get(r+mm)
    def take(score):
        return (score.abs()*fit['down']).topk(2048,-1).indices[:,:,:256]
    def score(zz,ind):
        u=truth.gather(2,ind);v0=zz.gather(2,ind)
        return t.stack([sq(truth),sq(truth-zz),sq(u),sq(u-v0),sq(v0)],-1)
    r=real.masked_fill(~mask,-t.inf);orig,pr=summarize(r)
    without=r.masked_fill(prev,-t.inf).logsumexp(-1)
    stats=[];quality=[];est=[];answers=[];states=[];pick=None
    flag=[q0.gather(1,sub)[...,None] for q0 in abc]
    a1,b1,c1=flag
    for i,(name,s)in enumerate(zip(METHODS,values)):
        allow=within if name=='frame' else nearest if name=='last' else mask
        logits=t.where(prev,s,real).masked_fill(~allow,-t.inf)
        pred,pmass=summarize(logits)
        edge=(allow&prev).expand_as(s)
        record=t.stack([(pred-orig).square(),(orig-without).square(),(pmass-pr).abs(),pr,((s-real).square()*edge).sum(-1),
                    ((lag-real).square()*edge).sum(-1),edge.sum(-1)],-1).sum(1)
        stats.append(get(record))
        if name=='exact':
            dz=truth;state=get(F)
        else:
            if name in ('frame','last'):
                def use(vv):return natural(vv,allow)
            else:
                # Estimate only previous-name scores. Replace the earlier logits using FP32 softmax.
                # Keep exact SDPA if the prefix contains no name edges.
                weights=logits.softmax(-1)
                def use(vv):
                    hh=(weights@vv.float()).to(x.dtype)
                    return t.where(prev.any(-1,keepdim=True),hh,natural(vv,within))
            e,state=after(use(v));e0,_=after(use(v[peer]));dz=e-e0
        ind=take(dz)
        if name=='top':pick=ind
        quality.append(score(dz,ind))
        # Only the 256 predicted changes are used, never donor activations for fitted estimates.
        routed=base.scatter(2,ind,(base.gather(2,ind).float()+dz.gather(2,ind)).to(base.dtype))
        answer=P+layer.mlp.down_proj(pad(t,routed))[:,:width]
        answers.append(answer)
        states.append(t.where(a1|b1|c1,state,F[loc,sub]))
    rows=[F[loc,sub],get(F),get(y+mp),P+get(m)]
    fr,top=answers[0],answers[2]
    rows.extend([t.where(b1|c1,s,fr)for s in answers])
    rows.extend([t.where(b1,top,fr),t.where(c1,top,fr),top,states[2],states[5]])
    final=F[ii,kk[:,-1]][:,None,None].expand(-1,len(NAMES),-1,-1)
    return t.cat([t.stack(rows,1),final],2),dict(feat=t.stack(stats,2),quality=t.stack(quality,2),top=pick.int())
def noop(*args):pass
if __name__=='__main__':
    p=protocol('predict',DESIGN,['driver','learn','fit','predict'],['fit','routes'])
    layout=layout42()
    p.update(rows=layout[1].tolist(),nominal=check_phase(.05,len(set(layout[0]['meta']['subject'][layout[2]])),.10))
    require(p['nominal']['pass'] and len(NAMES)==16,'power')
    execute(p,layout,initial,noop)
