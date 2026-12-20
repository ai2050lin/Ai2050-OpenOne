"""Source addressing accuracy vs amplitude accuracy and the role of the pre-name frame."""
from p4543_heads import runner
from p4543_resume import *
NAMES='F W P restore pred256 predSupport oracleSupport frame256 frameSupport frameOracle frameFull frameState scalar frameOwn frame64 reverse'.split()
SPEC=dict(SCOPE,arms=NAMES,followup='Exploratory after replay. Separate candidate selection from amplitude accuracy. Dynamic supports selected by abs(delta-z) times down column norm. Fixed alpha predictor reproduced. Across all 256-unit predicted models actual rescue equals zP + estimated delta at selected positions. predSupport means use the predicted location but insert the observed true value. oracleSupport selects by observed location but uses estimated amplitude. Repeat for frame prediction. frameOracle uses frame amplitudes on observed support. No observed values in frame predictions.',
 frame='At B0 let the changed token read only its own key and the non-name prompt tokens strictly before the first name token. No earlier plant-name token available for predicted zD and zP. Use actual rotary position. Contrast self V from donor and recipient with same donor Q,K. frameFull unrestricted MLP count. frameState is absolute predicted block at changed positions, F elsewhere. frameOwn additionally uses previous recipient name tokens as intact K,V, donor Q,K on current token. scalar predicts the single strongest unit on frame score. frame64 and opposite paired predicted estimate as controls.',
 decision='Only retain frame256 as stronger than constant pred256 if on both primary orders, native and read-FP32 R lower>.5 and paired gain lower>0. Report support and amplitude substitutions against P, oracle256 and unconditional predictions. No claim of a pure embedding solution for frame conditions. Recipient and donor identities and slot positions are known by design. 3000 s; same scales and dose count. No new blind data.')
def factory(t,net,layer,x,mask,rot,kk,ii,fit):
    loc=ii[:,None];sub=kk[:,:-1];w=sub.shape[1];peer=ii^1
    q,k,v,h,b,op,fn=parts(t,net,layer,x,mask,rot)
    def get(e):return e[peer[:,None],sub]
    def own(e):return e[loc,sub]
    F=x+op(h);_,_,zd,md=fn(F);F=F+md
    require(t.equal(F,layer(x,attention_mask=mask,position_embeddings=rot,use_cache=False)),'native')
    p=x+op(b);_,_,zp,mp=fn(p)
    z0=get(zp);z1=get(zd);P=get(p)
    truth=z1.float()-z0.float()
    def static(val):
        return get(fn(x+op((fit['beta']+fit['alpha']*val.float()).to(x.dtype)))[2]).float()
    pred=static(v)-static(v[peer])
    # Restrict the name queries to the pre-name frame and their own key.
    start=next(factory.iteration)
    r=t.arange(64,device=x.device);prior=(r[None,:]<t.tensor(start,device=x.device)[:,None])
    allowed=prior[:,None,None,:]|t.eye(64,dtype=t.bool,device=x.device)[None,None]
    def frame(value):
        y=t.nn.functional.scaled_dot_product_attention(q,k,value,attn_mask=mask&allowed,scale=layer.self_attn.scaling)
        z=x+op(y);_,_,u,m=fn(z)
        return get(u).float(),get(z+m)
    fd,fstate=frame(v);fp,_=frame(v[peer]);f=fd-fp
    # Keep earlier recipient tokens in place. Only current donor Q,K and its own V are allowed to differ.
    def keep(value):
        keys=k[peer].clone();vals=v[peer].clone();lst=[]
        for j in range(w):
            s=sub[:,j];before=keys[ii,:,s].clone();beforeV=vals[ii,:,s].clone()
            keys[ii,:,s]=k[ii,:,s];vals[ii,:,s]=value[ii,:,s]
            out=t.nn.functional.scaled_dot_product_attention(q,keys,vals,attn_mask=mask,scale=layer.self_attn.scaling)
            lst.append(out[ii,:,s]);keys[ii,:,s]=before;vals[ii,:,s]=beforeV
        y=t.zeros_like(h);y[loc,:,sub]=t.stack(lst,1)
        return get(fn(x+op(y))[2]).float()
    withPast=keep(v)-keep(v[peer])
    def top(change):return (change.abs()*fit['down']).topk(2048,-1).indices[:,:,:256]
    oracle=top(truth);chosen=top(pred);fr=top(f)
    cf=top(withPast)
    def estimate(c,ind):
        return z0.scatter(2,ind,(z0.gather(2,ind).float()+c.gather(2,ind)).to(x.dtype))
    def exact(ind):return z0.scatter(2,ind,z1.gather(2,ind))
    switched=(own(x)!=get(x)).any(-1,keepdim=True)
    estimates=[estimate(pred,chosen),exact(chosen),estimate(pred,oracle),estimate(f,fr),exact(fr),estimate(f,oracle),
               (z0.float()+f).to(x.dtype),None,estimate(f,fr[:,:,:1]),estimate(withPast,cf),estimate(f,fr[:,:,:64]),
               estimate(f[peer],fr[peer])]
    base=own(F);states=[base,get(F),get(p+mp),P+get(md)]
    for est in estimates:
        if est is None:states.append(t.where(switched,fstate,base))
        else:states.append(P+layer.mlp.down_proj(pad(t,est))[:,:w])
    endpoint=F[ii,kk[:,-1]][:,None,None].expand(-1,len(NAMES),-1,-1)
    def quality(c,ind):
        correct=truth.gather(2,ind);amount=c.gather(2,ind)
        return t.stack([sq(truth),sq(c-truth),sq(correct),sq(correct-amount),sq(amount),sq(truth.gather(2,oracle))],-1)
    return t.cat([t.stack(states,1),endpoint],2),dict(frame=fr.int(),prior=cf.int(),quality=t.stack([quality(c,s)for c,s in [(pred,chosen),(f,fr),(withPast,cf)]],2))
if __name__=='__main__':
    layout=layout42()
    diff,same=layout[7:9];starts=(diff|same).argmax(1)
    require(np.array_equal(starts[::2],starts[1::2]),'starts')
    factory.iteration=iter(starts.reshape(-1,8))
    p=protocol(sys.argv[1],SPEC,['intervene','replay','frame'],['replay','effects','unit'])
    p.update(rows=layout[1].tolist(),starts=starts.tolist(),nominal=check_phase(.05,len(set(layout[0]['meta']['subject'][layout[2]])),.10))
    require(p['nominal']['pass'],'power')
    before=runner.ARMS,runner.initial
    try:
        runner.ARMS,runner.initial=NAMES,factory
        gpu(p,runner.run,layout)
    finally:runner.ARMS,runner.initial=before
