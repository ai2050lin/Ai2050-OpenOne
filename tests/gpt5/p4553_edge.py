"""Qwen B0/B1 within-name edge deletion. Forecast native SwiGLU changes without the deleted state."""
from p4553_base import *
from p4553_natural import entry,choose,diagnostics,packed
from p4552_native import masked_output
KEYS='F cut ref list both local jac flat near fixed amplitude oracle neutral ctrlNeutral'.split()
PRED='jac flat near fixed amplitude oracle'.split()
def select53(items):
    out=[]
    for eq in [False,True]:
        a=[i for i,v in enumerate(items)if v['changed']and v['same']==eq]
        out.extend([a[i]for i in choose([items[k]for k in a],64)])
    require(len(set(out))==128,'sample')
    return out
def middle(t,key,out,raw,v,idx,heads):
    ii,loc,a,b,allow=idx
    h=heads
    prob=raw[:,h,0,:].masked_fill(~allow[:,0,:1],-t.inf).softmax(-1)
    p,q=prob*a[:,0],prob*b[:,0]
    da=p.sum(-1,keepdim=True);db=q.sum(-1,keepdim=True)
    ratio=da/(da+db)
    mean=.5*(ratio+ratio[ii^1])
    delta=(mean-ratio)*(da+db)*((p/da-q/db).unsqueeze(2)@v[:,h].float()).squeeze(2)
    target=loc[:,0:1]
    out[ii[:,None],h,target]=(out[ii[:,None],h,target].float()+delta).bfloat16()
    return out
def probes(t,layer,ids,device):
    m=layer.mlp
    return dict(ids=ids,wo=layer.self_attn.o_proj.weight.float().reshape(5120,40,128)[:,ids].flatten(1),
        g=m.gate_proj.weight.float(),u=m.up_proj.weight.float(),down=m.down_proj.weight.float().square().sum(0),
        rms=layer.post_attention_layernorm.weight.float(),eps=layer.post_attention_layernorm.variance_epsilon,**device)
def product(layer,res):
    m=layer.mlp;h=layer.post_attention_layernorm(res)
    g=m.gate_proj(h);u=m.up_proj(h)
    return g,u,m.act_fn(g)*u
def residual(layer,x,out):
    return x+layer.self_attn.o_proj(out.transpose(1,2).reshape(8,64,5120))
def predict(t,layer,dev,q,k,v,loc,r,g,u,p,method):
    # r,g,u,p are the uncut within-block working point. No masked forward input.
    ids=dev['ids'];i,j=loc
    if method=='fixed':return dev['fixed'].expand(len(i),-1),None
    if method=='amplitude':return (p.float().square()*dev['down']).topk(256,1).indices,None
    pos=t.arange(64,device='cuda')
    earlier=(pos[None,:]>=dev['start'][i,None])&(pos[None,:]<j[:,None])
    score=(q[i[:,None],ids,j[:,None]].float().unsqueeze(-2)@k[i][:,ids].float().transpose(-1,-2)).squeeze(2)*layer.self_attn.scaling
    raw=score.masked_fill(pos[None,None,:]>j[:,None,None],-t.inf)
    a=raw.softmax(-1)*earlier[:,None,:]
    outside=raw.masked_fill(earlier[:,None,:],-t.inf).softmax(-1)
    mass=a.sum(-1,keepdim=True)
    if method=='flat':a=mass*earlier[:,None,:]/earlier.sum(-1)[:,None,None]
    if method=='near':a=mass*(pos[None,None,:]==j[:,None,None]-1)
    # Equivalent to a weighted sum of individual source displacements, incl. re-normalization.
    weights=mass*outside-a
    do=(weights.unsqueeze(-2)@v[i][:,ids].float()).squeeze(-2)
    dr=do.flatten(1)@dev['wo'].T
    norm=r.float().square().mean(-1,keepdim=True)+dev['eps']
    dh=dev['rms']*(dr-r.float()*(r.float()*dr).mean(-1,keepdim=True)/norm)*norm.rsqrt()
    dg=dh@dev['g'].T;du=dh@dev['u'].T
    s=g.float().sigmoid()
    dp=u.float()*s*(1+g.float()*(1-s))*dg+g.float()*s*du
    chosen=(dp.square()*dev['down']).topk(256,1).indices
    return chosen,(dr,dg,du,dp,mass.squeeze(2),a)
def one(t,layer,net,dev,mask,rot,x,key,stats=None):
    q,k,v=net.qkv(layer,x,rot)
    clean=masked_output(t,layer,q,k,v,mask)
    which=dev['J']if key=='ref'else dev['H']
    what='list'if key=='list'else 'both'if key=='both'else 'cut'
    measure=stats is not None
    if not measure and key in ['cut','ref','list','both']:
        oc=t.where(which,masked_output(t,layer,q,k,v,dev[what]),clean)
        return finish(t,layer,x,oc)
    loc=dev['loc'];i,j=loc
    r=residual(layer,x,clean);g,u,p=product(layer,r)
    pred={}
    for method in (PRED[:-1]if measure else [key]):
        if method in PRED[:-1]:pred[method]=predict(t,layer,dev,q,k,v,loc,r[loc],g[loc],u[loc],p[loc],method)
    oc=t.where(which,masked_output(t,layer,q,k,v,dev[what]),clean)
    a=residual(layer,x,oc);b,c,d=product(layer,a)
    if measure or key=='oracle':
        truth=(d[loc].float()-p[loc].float())
        energy=truth.square()*dev['down']
        actual=energy.topk(256,1).indices
        pred['oracle']=(actual,None)
    if measure:
        actualSet=t.zeros_like(energy,dtype=t.bool).scatter_(1,actual,True)
        changes=[v0[loc].float()-v1[loc].float()for v0,v1 in [(a,r),(b,g),(c,u),(d,p)]]
        def ss(z):return z.square().sum(-1)
        metrics=[];den=t.stack([ss(y)for y in changes],1)
        for method in PRED:
            sel,est=pred[method]
            err=t.stack([ss(w-y)for w,y in zip(est,changes)],1)if est is not None else den
            metrics.append(t.cat([err,actualSet.gather(1,sel).sum(1,keepdim=True),energy.gather(1,sel).sum(1,keepdim=True)],1))
        dr,dg,du,dp,mass,att=pred['jac'][1]
        top=pred['jac'][0]
        # Sparse replay support plus the true energy cutoff, indexed by pair, row and target position.
        rec=dict(coord=t.stack([i,j,dev['start'][i],dev['end'][i]],1).int(),den=den,score=t.stack(metrics,1),
            total=energy.sum(1),m=mass,source=att.argmax(-1).short(),alpha=att.max(-1).values,
            unit=top.short(),oracle=actual.short(),pred=dp.gather(1,top),truth=truth.gather(1,top),
            selectEnergy=energy.gather(1,top))
        stats.append(rec)
        return r+layer.mlp.down_proj(p)
    if key=='local':return a+layer.mlp.down_proj(p)
    sel=pred[key][0]
    d[loc]=d[loc].scatter_(1,sel,p[loc].gather(1,sel))
    return a+layer.mlp.down_proj(d)
def collect(p0,d,docs,keep):
    t,old,log=entry(d);heads=p0['design']['heads'];oldF=np.load(D/'natural/local/field.npz')
    grab={l:([i for i,(b,h,s)in enumerate(heads)if b==l],[h for b,h,s in heads if b==l])for l,h,s in heads}
    rows=[v for j in keep for v in docs['pairs'][8*j:8*j+8]]
    save(d/'sample.json',keep)
    with t.inference_mode():
        net=old.Stream(p0['snapshot']);net.hues=p0['choices'];ii=t.arange(8,device='cuda')
        chunk,mask,rot=packed(t,net,old,rows);bundle=[];ar=t.arange(64,device='cuda')[None,:]
        for x,k,idx in chunk:
            masks=make(t,mask,k)[0]
            loc=t.where((ar>k[:,4,None])&(ar<=k[:,5,None]))
            attr=dict(cut=masks['inCue'],list=masks['inList'],both=masks['inCue']&masks['inList'],loc=loc,start=k[:,4],end=k[:,5])
            bundle.append((k,idx,attr,dict.fromkeys(KEYS,x)))
        del chunk
        raw=t.full((len(bundle)*8,len(KEYS),16,2),t.nan,device='cuda')
        log('prepared',1,41);result={}
        for l in range(40):
            with net.block(l)as layer:
                if l<2:
                    sel=read(SRC52/f'native/local/B{l}.json')
                    def flag(name):
                        w=t.zeros(40,dtype=t.bool,device='cuda');w[sel[name]]=True
                        return w[None,:,None,None]
                    params=probes(t,layer,sel['H'],dict(H=flag('H'),J=flag('Hctrl'),fixed=t.tensor(sel['unit'],device='cuda')[None,:]))
                    stats=[]
                for j,(k,idx,attr,state)in enumerate(bundle):
                    for a,(key,small)in enumerate(state.items()):
                        if l<min(grab)and key in ['neutral','ctrlNeutral']:
                            state[key]=state['F'];continue
                        x=pad(t,small)
                        if l<2:
                            y=one(t,layer,net,dict(params,**attr),mask,rot,x,key,stats if key=='F'else None)
                            if j==0 and key=='F':require(t.equal(y,old.apply(layer,x,mask,rot)),'exact factorization')
                        elif l in grab:
                            out,g,score,v=diagnostics(t,net,layer,x,mask,rot,idx)
                            nums,ids=grab[l];raw[j*8:j*8+8,a,nums]=g[:,ids,0,:]
                            if key in ['neutral','ctrlNeutral']:
                                active=[h for z,h in zip(nums,ids)if (z<8)==(key=='neutral')]
                                if active:out=middle(t,key,out,score,v,idx,active)
                            y=finish(t,layer,x,out)
                        else:y=old.apply(layer,x,mask,rot)
                        state[key]=y[:,:small.shape[1]].contiguous()
                if l<2:
                    result['down'+str(l)]=params['down'].cpu().numpy()
                    result['idx'+str(l)]=np.repeat(np.arange(len(stats)),[len(s['coord'])for s in stats])
                    for name in stats[0]:result[name+str(l)]=t.cat([s[name]for s in stats]).cpu().numpy()
                    del params,stats
                log('B'+str(l),l+1,41)
        E=t.cat([t.stack([x[ii,k[:,-1]]for x in state.values()],1)for k,_,_,state in bundle])
        result['score']=native_scores(t,net,E,log);result['qk']=raw.cpu().numpy()
        result['fp']=np.concatenate([read8(t,net,x).cpu().numpy()for x in E.flatten(0,1).split(128)]).reshape(*E.shape[:2],11)
        require(np.array_equal(result['score'][:,0],oldF['pairs'].reshape(-1,8,15)[keep].reshape(-1,15)),'same F')
        require(np.array_equal(result['qk'][:,0],oldF['qk'][keep].reshape(-1,16,2)),'odds replay')
        size=sum(v.nbytes for v in result.values())
        require(size<188*2**20 and all(np.isfinite(v).all()for v in result.values()),'finite')
        log('saving',41,41);np.savez(d/'field.npz',**result);print('bytes',size)
if __name__=='__main__':
    docs=read(D/'natural/local/inputs.json');keep=select53(docs['test'])
    spec=dict(SPEC53,cuda=True,heads=read(D/'natural/offline_plan.json')['design']['heads'],arms=KEYS,predictors=PRED,
      selection='Historical epithet changed in both, choose() 4549 by genus 64 different + 64 same. No output filter. 4 frozen heads per B0,B1 from P4552. Early interventions cut only earlier pieces within target name or within each candidate separately, all other reads and all other heads retained. Mid intervention only at cue end B17..22, average candidate share across subjects with original within span and total mass in each layer. Inspect score change separately from selection.',
      unit='Forecast product change for every noninitial target piece from uncut local working point using attention, O and analytic RMS and SiLU JVP. Compare mass matched uniform and previous-only, fixed 256, highest natural energy, post-hoc oracle. Select per position down-weighted 256 then restore local natural product entries. No target labels or deleted values for selection except oracle. B1 forecasts evaluated separately on clean B1 input and, for repairs, recomputed on that branch input. Positive paired family bootstrap lower over all nonoracle alternatives for unit energy and both list forms for output. G reference B0-1 selected target cuts. No changing stored weights.')
    gpu(protocol('edge',spec,['natural','edge'],['material','natural']),collect,docs,keep)
