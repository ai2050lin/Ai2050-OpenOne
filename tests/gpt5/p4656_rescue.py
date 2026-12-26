"""Exploratory B13 write ablation with counterfactual and prospectively predicted repairs."""
from p4656_early import *
@t.no_grad()
def run():
    rr=begin();_,last,im=tensors(rr)
    p=cache('1');obs=cache('2')
    write(s.out/'control.json',dict(protocol=sha(home/'extension.md')))
    x=t.tensor(np.load(p/'in7.npy'),device=C)
    for k in range(7,13):
        s.fwd(x,k,40)
        if k%2==0:s.log('B%d'%k,k)
    y=x.clone();s.fwd(y,13,40)
    d=select(y-x,last)[:,2:]
    obj=np.load(obs/'g13_4.npz')['G'][2:]
    h=d.transpose(0,1).double()
    e=float(np.linalg.norm(arr(h@h.mT)-obj)/np.linalg.norm(obj))
    assert e<.002
    W=t.tensor(np.load(home/(s.tag+'_W.npy')),device=C,dtype=t.float64)
    A=d.reshape(166,4,2*s.H)
    pred=(W@A[:90].double().transpose(0,1)[None]).transpose(1,2).float()
    def diff(z):return t.stack([z[...,b,:]-z[...,a,:]for a,b in edges],-2)
    delta=diff(A[90:]);pred_delta=diff(pred)
    cross=t.arange(76,device=C).roll(38)
    true=delta[cross];wrong=delta[cross^1]
    scale=true.norm(dim=-1)/wrong.norm(dim=-1).clamp_min(1e-15)
    # Keep all other loci at the changed-recipient natural trajectory.
    choices=['native','erase','alias','wrong','sameNorm','mean','hs8','form']
    repairs=t.stack([delta,delta*0,true,wrong,wrong*scale[...,None],pred_delta[0],pred_delta[4],pred_delta[1]])
    write(s.out/'spec.json',choices)
    np.save(s.out/'scale.npy',arr(scale))
    # Direct full-vector score to check kernel reconstruction in the native basis.
    np.save(s.out/'square.npy',arr((repairs.double()-delta.double()).square().mean(-1)))
    i=t.tensor([b for a,b in edges],device=C)[None,:]+t.arange(90,166,device=C)[:,None]*4
    u=i.flatten()
    R=y[u].repeat(len(choices),1,1)
    ends=last[u].repeat(len(choices))
    row=t.arange(len(R),device=C)
    R[row[:,None],ends[:,None]+t.arange(-1,1,device=C)]+=(repairs-delta).reshape(len(R),2,-1)
    del x,y
    for k in range(14,40):
        s.fwd(R,k,40)
        if k%4==3:s.log('rescue B%d'%k,14+int(83*(k-13)/26))
    result=arr(s.score(R,ends)).reshape(len(choices),2,38,4,11)
    ref=np.load(obs/'y.npy')[90:][:,[b for a,b in edges]]
    replay=float(abs(result[0].reshape(ref.shape)-ref).max())
    assert replay<.002 and np.isfinite(result).all()
    np.save(s.out/'scores.npy',result)
    write(s.out/'errors.json',dict(gram=e,replay=replay))
    s.log(str([e,replay]),99)
if __name__=='__main__':launch56(run)
