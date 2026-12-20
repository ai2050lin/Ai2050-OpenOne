"""Single-column perturbation with post-B34 prefix isolation and native replay."""
from p4465_trial import D,p,np,read,r,u,save,ARMS,UNIT,SCALES,need,file_sha
from p4465_tangent import startup,full34
from p4465_rank import package
def run(q,s):
    import os
    os.environ.update(CUDA_CACHE_DISABLE='1',USE_PYTORCH_KERNEL_CACHE='0')
    import torch as t
    rows=q['cases']
    ids=sum(q['design']['choices'],[])
    hashes=read(D.parent/'plan.json')['analysis']['selection']['extra']['sealed']
    need(all(file_sha(p.D/k)==v for k,v in hashes.items()),'unsealed')
    save(D/'seal_before.json',dict(time=p.parent.now(),hashes=hashes))
    obs={};states={};coeff={}
    natural=np.load(p.D/'natural35.npy',mmap_mode='r')
    with np.load(p.D/'origin.npz') as f:x0=f['column']
    with t.no_grad():
        old,net,log=startup(q,D,2700)
        for n in range(0,len(rows),256):
            block=slice(n,n+256)
            def run_layer(layer,xs):
                return [old.apply(layer,x,mask,rot) for x,(mask,rot,_) in zip(xs,meta,strict=True)]
            meta=[old.inputs(net,rows[i:i+8])[1:] for i in range(n,n+256,8)]
            hs=list(t.from_numpy(full34(s,range(n,n+256))).view(t.bfloat16).cuda().split(8))
            with net.block(34) as layer:
                col=layer.mlp.down_proj.weight[:,UNIT]
                frozen=col.clone()
                need(np.array_equal(col.float().cpu().numpy(),x0),'column')
                clean=run_layer(layer,hs)
                need(np.array_equal(old.bits(t.cat(clean)),natural[block]),'replay all positions')
                active={'base':clean}
                coeff['base']=old.bits(frozen)
                for key,delta in SCALES.items():
                    try:
                        col.copy_((frozen.float()*(1+delta)).bfloat16())
                        coeff[key]=old.bits(col)
                        active[key]=run_layer(layer,hs)
                    finally:col.copy_(frozen)
                    need(t.equal(col,frozen),'restore')
                    if abs(delta)==.5:
                        last=[];pre=[]
                        for z,v in zip(clean,active[key],strict=True):
                            last.append(t.cat([z[:,:-1],v[:,-1:]],1))
                            pre.append(t.cat([v[:,:-1],z[:,-1:]],1))
                        active['last'+key.capitalize()]=last
                        active['pre'+key.capitalize()]=pre
                need(set(active)=={'base',*ARMS},'coverage')
            del hs,clean,last,pre
            for i in range(35,41):
                for key,h in active.items():
                    y=old.bits(t.cat([v[:,-1] for v in h]))
                    states.setdefault(key+str(i),[]).append(y)
                    if key=='base':need(np.array_equal(y,u.state(i)[block,1]),'replay '+str(i))
                if i==40:break
                with net.block(i) as layer:
                    for key in active:
                        active[key]=run_layer(layer,active[key])
                        if key.startswith('last'):
                            need(all(t.equal(a[:,:-1],b[:,:-1]) for a,b in zip(active[key],active['base'],strict=True)),'prefix')
                        if key.startswith('pre'):
                            full=active[key[3:].lower()]
                            need(all(t.equal(a[:,:-1],b[:,:-1]) for a,b in zip(active[key],full,strict=True)),'full prefix')
                if i in (36,39):log('B'+str(i)+'_'+str(n),6*(n//256)+(i-34),48)
            for key,h in active.items():
                for v in t.cat([a[:,-1] for a in h]).split(64):
                    obs.setdefault(key,[]).append(package(net.logits(v).float(),ids))
            del active,h
            log('items_'+str(n+256),6*(1+n//256),48)
        np.savez(D/'states.npz',**{k:np.concatenate(v) for k,v in states.items()})
        np.savez(D/'weights.npz',**coeff)
        result={k:np.concatenate(v) for k,v in obs.items()}
        with np.load(p.D/'prediction.npz') as f:need(np.array_equal(result['base'],f['base']),'full head replay')
        need(all(file_sha(p.D/k)==v for k,v in hashes.items()),'seal drift')
        np.savez(D/'observed.npz',**result)
        log('done',48,48)
