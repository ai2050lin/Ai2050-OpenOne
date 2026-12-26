"""Feature construction never uses new-object logits, late states or interventions."""
from p4659_geometry import *
def views(tag,items,training):
    root=O58 if training else B
    path=root/(tag[0]+('1' if training else '2'))
    rows=read(root/(tag+'.json'))
    if training:rows=rows[376:]
    index=np.arange(len(rows)).reshape(2,-1,2)[:,[a['index']for a in items]]
    names=[rows[i]for i in index[:,:,0].ravel()]
    words=[r['ids'][r['start']:r['end']]for r in names]
    layers=[]
    for k in [0,4,8]:
        z=np.load(path/f'h{k}.npy',mmap_mode='r')
        if training and k<8:z=z[376:]
        assert len(z)==len(rows)
        feats=[z[index[:,:,0],0]]
        if k:
            for pos in [slice(1,3),slice(3,5)]:
                h=z[index,pos].reshape(2,len(items),2,-1)
                feats.extend([h[:,:,0],h[:,:,1]-h[:,:,0]])
        layers.append(feats)
    return words,layers
def signatures(x):
    other=x[:,np.arange(x.shape[1])^1]
    diff=x-other
    def lognorm(v):return np.log(np.linalg.norm(v,axis=-1).clip(1e-9))
    def cos(a,b):return (unit(a)*unit(b)).sum(-1)
    return np.stack([cos(x,other),cos(x,x[::-1]),cos(diff,diff[::-1]),
        lognorm(x),lognorm(diff),lognorm(diff[::-1])-lognorm(diff),
        lognorm(x)-lognorm(other),cos(diff,x),cos(diff,other[::-1])],axis=-1)
def kernels(tag,new):
    old=read(O58/'pairs.json')
    n=len(old)
    w0,f0=views(tag,old,True)
    w1,f1=views(tag,new,False)
    vocab=sorted(set(sum(w0+w1,[])))
    blocks=[]
    form=[]
    for w in [w0,w1]:
        bow=np.array([[t in name for t in vocab]for name in w],float)
        form.append(bow.reshape(2,len(w)//2,-1))
    blocks.append(signatures(np.concatenate(form,axis=1)))
    for oldlayer,newlayer in zip(f0,f1):
        cols=[]
        for a,b in zip(oldlayer,newlayer):
            x=np.concatenate([a,b],axis=1).astype(float)
            cols.append(signatures(x))
        blocks.append(np.concatenate(cols,axis=-1))
    for depth in range(4):
        X=np.concatenate(blocks[:depth+1],axis=-1)
        tr=X[:,:n]
        scale=tr.std(1,keepdims=True)
        z=(X-tr.mean(1,keepdims=True))/np.maximum(scale,1e-5)
        z=np.where(scale<1e-5,0,z)
        # Reduce extrapolation for samples outside the training range.
        excursion=np.sqrt(np.mean(np.minimum(z*z,25),axis=-1))
        shrink=1/np.maximum(1,excursion[:,n:]/1.25)
        h=np.clip(z,-3,3)
        yield (h@h[:,:n].transpose(0,2,1))/h.shape[-1],shrink
def fit(tag,new):
    measured_old=measured(tag,1)
    design=list(kernels(tag,new))
    output=[]
    for mode in modes:
        x,_,v=local(measured_old,mode)
        truth=geometric(x,v)
        gain=np.sqrt(truth[:,:,1])
        cosine=truth[:,:,0]/gain.clip(1.e-12)
        fields=np.concatenate([cosine[...,None],np.log(gain.clip(1e-8))[...,None],truth[:,:,2:3],x,v],axis=-1)
        by_side=[]
        for j in range(2):
            n=x.shape[1]
            w=energy(x[j])
            w=w/w.mean()
            mu=np.average(fields[j],axis=0,weights=w)
            estimates=[np.tile(mu,(len(new),1))]
            for kernel,scale in design:
                train=kernel[j,:n]+np.diag(1/w)
                coef=np.linalg.solve(train,fields[j]-mu)
                estimates.append(mu+scale[j,:,None]*(kernel[j,n:]@coef))
            est=np.array(estimates)
            gain_hat=np.exp(est[...,1].clip(-np.log(4),np.log(4)))
            a=est[...,0].clip(-1,1)*gain_hat
            b=gain_hat**2
            candidate=np.stack([a,b,np.clip(a/b,0,1)],axis=-1)
            direct=candidate[-1].copy()
            direct[:,2]=np.clip(est[-1,:,2],0,1)
            vector=geometric(est[-1,:,3:14],est[-1,:,14:])
            by_side.append(np.concatenate([candidate,direct[None],vector[None]]))
        output.append(np.stack(by_side,axis=1))
    z=np.stack(output)
    assert np.isfinite(z).all()and z.shape==(3,len(methods),2,len(new),3)
    np.save(B/(tag+'_modes.npy'),z)
    np.save(B/(tag+'_forecast.npy'),z[0])
if __name__=='__main__':
    assert not (B/'forecast.json').exists()and not (B/'q3').exists()
    new=select_pairs()
    write(B/'methods.json',methods)
    files=[B/k for k in ['pairs.json','screen.json','methods.json','seal.json','material.json']]
    files.extend([Path(__file__),code/'p4659_geometry.py'])
    for tag in tags:
        fit(tag,new)
        files.extend([B/(tag+'_modes.npy'),B/(tag+'_forecast.npy'),B/(tag[0]+'1/done.json'),B/(tag[0]+'2/done.json')])
    write(B/'forecast.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
    print(time.strftime('%F %T'),sha(B/'forecast.json'))
