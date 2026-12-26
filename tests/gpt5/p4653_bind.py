"""Name-only learning via hs8 contrast. Receiver provides no colour supervision."""
from p4653_learn import *
def align(rr,ii):
    rows=[rr[i*6+2]for i in ii]
    token=tokens(rows)
    x,last,im=tensors(rows);mask=s.span(rows)
    mp=mapping(im,token,1)
    init=x.clone()
    bank=[]
    for k in range(8):
        bank.append(x.clone())
        s.fwd(x,k,48)
    h=t.tensor(np.load(Z/(s.tag[0]+'1')/'h8.npy')[:-2,0],device=C)
    en=h[0::6];zh=h[2::6];centre=zh.mean(0)
    A=(en-en.mean(0))[ii]
    perm=t.arange(len(ii),device=C)^1
    def sim(a,b):return t.nn.functional.cosine_similarity(a,b)
    anchor=s.pool(x,mask)
    err=float((anchor-zh[ii]).abs().max())
    assert err<.002,err
    y=x.detach().requires_grad_()
    z=s.pool(y,mask)-centre
    g=cat([t.autograd.grad(sim(z,b).sum(),y,retain_graph=True)[0]for b in [A,A[perm]]])
    for k in reversed(range(8)):
        v=bank.pop().repeat(2,1,1).requires_grad_()
        with s.layers(k)as (l,):
            g=t.autograd.grad(s.block(l,v),v,g)[0]
    grads=mp.repeat(2,1,1).mT@g
    values=(mp.mT@init)/mp.sum(1).clamp_min(1)[:,:,None]
    delta=mul(unit(grads),.25*norm(values).repeat(2))
    assert (norm(grads)>0).all()
    states=init.repeat(2,1,1)+mp.repeat(2,1,1)@delta
    for k in range(8):s.fwd(states,k,48)
    measure=t.stack([anchor,*s.pool(states,mask.repeat(2,1)).chunk(2)],0)-centre
    return token,delta.chunk(2),arr(t.stack([sim(measure,A),sim(measure,A[perm])],-1)),err
def run():
    rr=init()
    p=Z/(s.tag[0]+'3')
    for k,h in read(p/'done.json').items():assert sha(p/k)==h
    q=read(Z/'qualification.json');ds=q['dirs']
    w=np.load(p/'learn.npz');ii=w['ii'];n=len(ii);pair=t.arange(n,device=C)^1
    assert all(ii[i^1]==o['b']for i,o in enumerate(ds))
    cal=np.load(p/'cal.npz');doses=cal['doses'][cal['pick']]
    s.log('name-only backprop',1)
    tid,move,alignment,err=align(rr,ii)
    s.log('aligned',14)
    base=np.load(Z/(s.tag[0]+'1')/'y.npy')[:-2].reshape(-1,6,11)
    idx=np.array([[o[k]for k in 'abc']for o in ds])
    panel=[rr[i*6+j]for i in idx.flatten()for j in range(6)]
    x,last,im=tensors(panel)
    en,u,d=[t.tensor(w[k],device=C)for k in ['e','u','d']]
    orig=t.tensor(w['ids'],device=C)
    union=[]
    for i in range(n):
        j=i^1
        assert not set(tid[i][tid[i]>=0].tolist()) & set(tid[j][tid[j]>=0].tolist())
        union.append(sorted(set(cat([orig[i],orig[j],tid[i],tid[j]]).tolist())-{-1}))
    width=max(map(len,union))
    tok=t.tensor([v+[-1]*(width-len(v))for v in union],device=C)
    def expand(values,rows):
        return ((tok[:,:,None]==rows[:,None,:])&(tok[:,:,None]>=0)).float()@values
    e=expand(en,orig)
    assert t.equal(tok,tok[pair])
    # Canonical row alignment and composition, then a single global read on every prompt.
    mp=mapping(im,tok,18)
    v=unit(e)-.25*unit(e[pair]);q0=t.cat([u,u[pair]],1)
    unitd=mul(d,1/gram(u,d))
    z=t.cat([unitd,-.25*unitd[pair]],1)
    subtract=scale((mul(unit(v),norm(e)),q0,mul(z,gram(u,d)/gram(q0,z))),doses)
    a,b,c=scale((e,u,d),doses)
    models=[(a,b,c),subtract]
    updates=[]
    for delta in move:
        change=expand(delta,tid)
        total=change+change[pair];updates.append(arr(total))
        models.extend([(total,b,c*0),(a+total,b,c)])
    # Do not mix other conditions into gradients. Save row factors for exact reconstruction.
    np.savez(s.out/'steps.npz',ids=arr(tok),align=alignment,err=err,updates=updates,doses=doses,base=base[idx].reshape(n,18,11))
    y=evaluate(x,last,mp,models,18,14,99)
    ref=np.load(p/'effects.npz')['y'][cal['pick'],np.arange(n)]
    gap=float(abs(y[0]-ref).max())
    np.savez(s.out/'binding.npz',y=y,err=gap)
    assert gap<.002,gap
if __name__=='__main__':runjob(run)
