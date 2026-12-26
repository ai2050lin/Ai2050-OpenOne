"""Matched, bidirectional source replacement. All donor projections are natural and detached."""
from p4654_cross import *
def spec():
    # rows 0..3 are natural. Control copies and swaps both stop gradients at exactly the replaced projections.
    return [(i,i,-1,'',False)for i in range(4)]+[(to,3-to if other else to,start,which,other)
        for start in [8,26]for to in [0,3]for which in ['q','kv','qkv']for other in [False,True]]
def run():
    rows,dirs=start54();r=spec();count=len(r);n=len(dirs)
    rr=[rows[o['a']*12+v[0]] for o in dirs for v in r]
    x,last,im=tensors(rr);mask=s.span(rr)
    suffix=(t.arange(s.W,device=C)[None,:]>=(last-4)[:,None])&(t.arange(s.W,device=C)[None,:]<=last[:,None])
    assert not (suffix&mask).any()
    assert (suffix.sum(-1)==5).all()
    ix=t.tensor([v[1] for v in r],device=C)
    write(s.out/'spec.json',r)
    def block(l,h,k,offset,grab=None):
        hooks=[]
        try:
            if 8<=k<14 or 26<=k<32:
                for ch,mod in zip('qkv',triple(l)):
                    active=t.tensor([v[2]<=k<v[2]+6 and ch in v[3] for v in r],device=C)
                    role=suffix if ch=='q'else mask
                    selected=active[:,None]&role[offset:offset+count]
                    def hook(module,args,out,sel=selected):
                        return t.where(sel[:,:,None],out.detach()[ix],out)
                    hooks.append(mod.register_forward_hook(hook))
            if k==0 and grab is not None:
                def add(m,args,out):grab.append((args[0],out))
                for mod in triple(l):hooks.append(mod.register_forward_hook(add))
            return s.block(l,h)
        finally:
            for hh in hooks:hh.remove()
    bank=[];rep=[]
    span=t.arange(s.W,device=C)[None,:]<=last[:,None]
    def save(name,y):
        np.save(s.out/(name+'.npy'),arr(y).reshape(n,count,*y.shape[1:]))
    save('mask',t.stack([span,mask,suffix],-1));save('ids',im)
    chunks=[slice(i,i+count)for i in range(0,len(x),count)]
    with t.no_grad():
        for k in range(40):
            bank.append(x.clone()if k<20 else x.cpu())
            with s.layers(k)as (l,):
                for a in chunks:x[a]=block(l,x[a],k,a.start)
            if k in [7,13,19,31]:
                save('h'+str(k+1),t.stack([s.pool(x,mask),x[t.arange(len(x),device=C),last]],1))
            if k%4==3:s.log('forward B'+str(k),int((k+1)*40/40))
    target=t.ones(len(x),device=C,dtype=t.long)
    Y=s.score(x.requires_grad_(),last)
    loss=f(Y,target)
    grad=t.autograd.grad(loss.sum(),x)[0]
    save('scores',Y);save('blue',loss)
    gold=arr(Y).reshape(n,count,-1)
    errors={'clamp':max(float(abs(gold[:,j]-gold[:,v[0]]).max())for j,v in enumerate(r)if j>=4 and not v[-1])}
    stage=read(D54/'inputs.json')[s.tag]
    for nm,digest in read(D54/stage/'done.json').items():assert sha(D54/stage/nm)==digest
    old_y=np.load(O53/(s.tag[0]+'1')/'y.npy')[:-2].reshape(-1,3,2,11)
    new_y=np.load(D54/stage/'result.npz')['base'][:-2].reshape(-1,3,2,11)
    sel=[o['a']for o in dirs]
    errors['natural']=float(abs(gold[:,:4]-np.stack([old_y[sel,0,0],new_y[sel,0,0],new_y[sel,0,1],old_y[sel,0,1]],1)).max())
    s.log(str(errors),41)
    assert max(errors.values())<.002
    del x,Y
    storeU=[];storeD=[];signature=[]
    for k in reversed(range(40)):
        states=bank.pop().cuda()
        with s.layers(k)as (l,):
            for a in chunks:
                val=states[a].detach().requires_grad_()
                grab=[]
                y=block(l,val,k,a.start,grab)
                if k in [8,13,26,31]:
                    rep.append(float((y.detach()-nextx[a]).abs().max()))
                gradients=t.autograd.grad(y,[val]+[p[1]for p in grab],grad[a])
                grad[a]=gradients[0]
                if not k:
                    storeU.append(grab[0][0].detach())
                    storeD.append(t.cat(gradients[1:],-1))
                    signature=[v.shape[-1] for v in gradients[1:]]
                del val,y,grab,gradients
        nextx=states
        if k in [8,14,20,26,32]:
            save('grad'+str(k),t.stack([s.pool(grad,mask),grad[t.arange(len(grad),device=C),last]],1))
        if k%4==0:s.log('back B'+str(k),41+int((40-k)*54/40))
    assert max(rep)<.002,max(rep)
    errors['states']=max(rep)
    u=cat(storeU);d=cat(storeD)
    assert t.isfinite(grad).all()and t.isfinite(d).all()
    errors['pad']=float(d[~span].abs().max())if (~span).any()else 0.
    # Step zero English gradients compared with P4653, before any updates.
    label=np.load(O53/(s.tag[0]+'3')/'learn.npz')
    for name,v in zip('qkv',d.split(signature,-1)):
        est=arr(s.pool(v,mask))[::count]
        base=label[name+'0']
        errors[name]=float(np.linalg.norm(est-base)/np.linalg.norm(base))
    write(s.out/'audit.json',dict(errors=errors,sizes=signature))
    s.log(str(errors),97)
    save('U',u);save('D',d);save('E',grad)
    assert max(errors.values())<.002,errors
if __name__=='__main__':launch(run)
