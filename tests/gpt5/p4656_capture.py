"""Raw native-space Gram statistics; a direct B7 bridge is retained for each branch."""
from p4656_early import *
@t.no_grad()
def tap(l,x,last):
    seen={}
    def hook(key):return lambda m,a,b:seen.__setitem__(key,select(b,last))
    hs=[l.self_attn.o_proj.register_forward_hook(hook('att'))]
    if s.tag=='glm':hs.append(l.mlp.gate_up_proj.register_forward_hook(hook('gu')))
    else:
        hs+=[l.mlp.gate_proj.register_forward_hook(hook('g')),l.mlp.up_proj.register_forward_hook(hook('u'))]
    hs.append(l.mlp.down_proj.register_forward_pre_hook(lambda m,a:seen.__setitem__('prod',select(a[0],last))))
    try:y=s.block(l,x)
    finally:
        for h in hs:h.remove()
    if 'gu'in seen:seen['g'],seen['u']=seen['gu'].chunk(2,-1)
    gate=t.nn.functional.silu(seen['g'])
    error=(gate*seen['u']-seen['prod']).abs().max()
    return y,(gate,seen['u'],seen['prod'],seen['att'],select(y-x,last)),error
def movements(x,last):
    a=select(x,last).reshape(166,4,4,-1).double()
    dif=t.stack([a[:,j]-a[:,i]for i,j in edges],1)
    scale=a.norm(dim=-1).mean(1)
    return arr(dif.norm(dim=-1)/scale[:,None,:].clamp_min(1e-12))
@t.no_grad()
def run():
    rows=begin();x,last,im=tensors(rows);p=cache('1')
    steps={0:movements(x,last)}
    for k in [4,8]:
        z=t.tensor(np.load(p/f'h{k}.npy')[:,:,1:],device=C)
        a=z.double()
        steps[k]=arr(t.stack([(a[:,j]-a[:,i]).norm(dim=-1)for i,j in edges],1)/a.norm(dim=-1).mean(1)[:,None,:])
    x=t.tensor(np.load(p/'in7.npy'),device=C)
    errors=[];old=None;steps[7]=movements(x,last)
    for k in range(7,40):
        if k in blocks:
            chunks=[]
            with s.layers(k)as (l,):
                for i in range(0,len(x),32):
                    a=slice(i,i+32);y,vals,err=tap(l,x[a],last[a])
                    x[a]=y;chunks.append(vals);errors.append(float(err))
            cur=[t.cat(v)for v in zip(*chunks)];del chunks
            if k==7:
                errors.append(float((select(x,last).reshape(166,4,4,-1)-z).abs().max()))
                old=cur
            for j,b in enumerate(cur):
                # d rows [object,frame] kept separate by position.
                def mat(v):return v.transpose(0,1).contiguous().double()
                A=mat(b)
                G=A@A.mT
                if k==7:np.save(s.out/f'g{k}_{j}.npy',arr(G))
                else:np.savez(s.out/f'g{k}_{j}.npz',G=arr(G),cross=arr(A@mat(old[j]).mT))
                del A,G
            del cur
        else:s.fwd(x,k,32)
        steps[k+1]=movements(x,last)
        if k in blocks or k%4==3:s.log('measure B'+str(k),int(97*(k-6)/33))
    err=readout(s.score(x,last))
    leak=max(float(max(m[:,2:,0].max(),0))for m in steps.values())
    assert max(errors+[err,leak])<.002
    np.savez(s.out/'movement.npz',**{str(k):v for k,v in steps.items()})
    write(s.out/'errors.json',dict(old=err,activation=max(errors),unseen=leak))
    s.log(str([err,max(errors),leak]),99)
if __name__=='__main__':launch56(run)
