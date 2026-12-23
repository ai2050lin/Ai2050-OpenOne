"""Amplitude rescue from the damaged working point. No clean branch values enter the intervention."""
from p4554_base import *
from p4553_natural import packed
from p4553_edge import probes,residual,product,predict
ARMS='F cut lin nonlinear near uniform reverse only0 only1'.split()
def correction(t,layer,dev,q,k,v,r,g,u,p,mode):
    loc=dev['loc']
    alg={'uniform':'flat','near':'near'}.get(mode,'jac')
    _,(dr,dg,du,dp,mass,a)=predict(t,layer,dev,q,k,v,loc,r,g,u,p,alg)
    if mode=='lin':change=-dp
    else:
        a0=r.float()
        def rms(x):
            return x*(x.square().mean(-1,keepdim=True)+dev['eps']).rsqrt()
        dh=(rms(a0-dr)-rms(a0))*dev['rms']
        g0,u0=g.float(),u.float()
        g1=g0+dh@dev['g'].T;u1=u0+dh@dev['u'].T
        change=g1*g1.sigmoid()*u1-g0*g0.sigmoid()*u0
    ids=(change.square()*dev['down']).topk(256,1).indices
    amp=change.gather(1,ids)
    return ids,-amp if mode=='reverse'else amp
def repair(t,net,layer,x,mask,rot,dev,arm,l,detail):
    q,k,v=net.qkv(layer,x,rot)
    out=masked_output(t,layer,q,k,v,dev['cut'])
    # Only nonselected heads see ordinary attention. The estimate uses Q,K,V, not clean MLP.
    out=t.where(dev['flag'],out,masked_output(t,layer,q,k,v,mask))
    if arm=='cut'or arm==('only1'if l==0 else 'only0'):return finish(t,layer,x,out)
    loc=dev['loc']
    a=residual(layer,x,out)
    g,u,z=product(layer,a)
    ids,amp=correction(t,layer,dev,q,k,v,a[loc],g[loc],u[loc],z[loc],arm)
    original=z[loc].gather(1,ids).float()
    z[loc]=z[loc].scatter_(1,ids,(original+amp).bfloat16())
    y=a+layer.mlp.down_proj(z)
    if detail is not None:
        # Only after all decisions: score local error at this branch input. Never pass reference to correction.
        _,_,ref=product(layer,residual(layer,x,masked_output(t,layer,q,k,v,mask)))
        true=ref[loc].gather(1,ids).float()-original
        w=dev['down'][ids]
        detail.append(t.stack([(w*true.square()).sum(1),(w*(amp-true).square()).sum(1),
            (w*amp.square()).sum(1),ids[:,0].float(),amp[:,0],true[:,0]],1))
    return y
def collect(p,d):
    t,old,log=entry(d)
    sel,_,rows=cases54()
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        chunk,mask,rot=packed(t,net,old,rows);bundle=[]
        ar=t.arange(64,device='cuda')[None,:];ii=t.arange(8,device='cuda')
        for x,k,_ in chunk:
            loc=t.where((ar>k[:,4,None])&(ar<=k[:,5,None]))
            attr=dict(cut=make(t,mask,k)[0]['inCue'],start=k[:,4],loc=loc)
            bundle.append((k,attr,dict.fromkeys(ARMS,x)))
        del chunk
        data=dict(sel=np.array(sel));log('prepared',1,41)
        for l in range(40):
            with net.block(l)as layer:
                if l<2:
                    ids=read(SRC52/f'native/local/B{l}.json')['H']
                    flag=t.zeros(40,dtype=t.bool,device='cuda');flag[ids]=True
                    params=probes(t,layer,ids,dict(flag=flag[None,:,None,None]))
                    rec={a:[] for a in ARMS[2:6]}
                for j,(k,attrs,state)in enumerate(bundle):
                    for key,s in state.items():
                        x=pad(t,s)
                        if l>=2 or key=='F':y=old.apply(layer,x,mask,rot)
                        else:y=repair(t,net,layer,x,mask,rot,dict(params,**attrs),key,l,rec.get(key))
                        state[key]=y[:,:s.shape[1]].contiguous()
                if l<2:
                    data['local'+str(l)]=t.stack([t.cat(x)for x in rec.values()],1).cpu().numpy()
                    data['pos'+str(l)]=t.cat([t.stack([a['loc'][0]+8*j,a['loc'][1]],1)for j,(_,a,_)in enumerate(bundle)]).cpu().numpy()
                    del params,rec
                log('B'+str(l),l+1,41)
        E=t.cat([t.stack([x[ii,k[:,-1]]for x in state.values()],1)for k,_,state in bundle])
        data['score']=native_scores(t,net,E,log)
        data['fp']=np.concatenate([read8(t,net,x).cpu().numpy()for x in E.flatten(0,1).split(128)]).reshape(*E.shape[:2],11)
        prior=np.load(SRC53/'edge/local/field.npz')
        for a in ['score','fp']:
            require(np.array_equal(data[a][:,:2],prior[a][:,:2]),'replay '+a)
        require(all(np.isfinite(v).all()for v in data.values()),'finite')
        log('saving',41,41);np.savez(d/'field.npz',**data)
if __name__=='__main__':
    spec=dict(SPEC,cuda=True,arms=ARMS,method="P4553 frozen early 4+4 heads, block earlier pieces inside target, repair 256 down-weighted units from damaged branch QKV and MLP only. FP32 linear reverse JVP at cut vs RMS nonlinear difference and updated gates. Preserve each head mass when replacing prior pieces by nearest or uniform. Reverse sign and separate layers. Per-arm reference computed after decisions for local errors. No uncut product values used. No fitting on evaluation data.",
        gates="Require both list forms G lower >.50 relative to early cut, incremental lower >0 vs nearest, uniform, linear and fixed P4553 true-value control to claim best. Report sign reverse, one-block, true oracle, FP and correctness separately, four disjoint family units minimum. Not evidence of general downstream retrieval.")
    gpu(protocol('repair',spec,['repair']),collect)
