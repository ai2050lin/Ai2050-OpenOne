"""Cross three sources at hs14 after swapping the entire name at hs8."""
from p4658_rescue import *
@t.no_grad()
def run():
    rows,ix,folder,last=selected()
    n=len(rows)
    name=s.span(rows)
    positions=t.arange(s.W,device=C)[None,:]
    end=(positions>=last[:,None]-1)&(positions<=last[:,None])
    other=(positions>=(last[:,None]-4)) & (positions<last[:,None]-1)
    donor=t.arange(n,device=C)^2
    assert t.equal(last,last[donor]) and t.equal(name,name[donor])
    assert not (name&(end|other)).any()
    original=t.tensor(readfield(folder,'in8',ix),device=C)
    hybrid=t.where(name[:,:,None],original[donor],original)
    for layer in range(8,14):
        if layer==13:prior=select(hybrid,last)[:,2:]
        s.fwd(hybrid,layer,40)
        s.log('name swap B'+str(layer),2*(layer-7))
    swap_write=arr(select(hybrid,last)[:,2:]-prior)
    orig_write=readfield(folder,'write',ix)
    def change(w):
        a=w.reshape(n//2,2,-1).astype(float)
        return a[:,1]-a[:,0]
    full=change(swap_write)-change(orig_write)
    shift=projection(full)
    rnd=projection(np.random.default_rng(4658).normal(size=shift.shape))
    rnd*=np.linalg.norm(shift,axis=1,keepdims=True)/np.linalg.norm(rnd,axis=1,keepdims=True)
    fix={'clamp':-shift,'random':-rnd,'full':-full,'double':shift}
    np.save(s.out/'swap_write.npy',swap_write)
    write(s.out/'spec.json',list(fix))
    native=t.tensor(readfield(folder,'in14',ix),device=C)
    live=(positions<=last[:,None])
    prefix=live&~(end|other|name)
    err=float((hybrid-native)[prefix].abs().max())
    lexical=float((hybrid-native[donor])[name].abs().max())
    assert max(err,lexical)<.002,(err,lexical)
    del original
    batch=t.empty((8*n+len(fix)*n//2,s.W,s.H),device=C)
    for state in range(8):
        mask=t.zeros_like(name)
        for bit,zone in [(1,end),(2,other),(4,name)]:
            if state&bit:mask|=zone
        batch[state*n:(state+1)*n]=t.where(mask[:,:,None],hybrid,native)
    extra=batch[8*n:]
    extra.copy_(hybrid[1::2].repeat(len(fix),1,1))
    extra_last=last[1::2].repeat(len(fix))
    patch(extra,extra_last,np.stack(list(fix.values())))
    s.log('hs14 crossed and clamped',19)
    y=roll(batch,t.cat([last.repeat(8),extra_last]))
    native_score=np.load(folder/'scores.npy').reshape(-1,11)[ix]
    replay=float(abs(y[:n]-native_score).max())
    assert replay<.002
    np.savez(s.out/'paths.npz',cube=y[:8*n].reshape(8,2,-1,2,11),clamp=y[8*n:].reshape(len(fix),2,-1,11))
    write(s.out/'errors.json',dict(prefix=err,donor=lexical,replay=replay))
    s.log(str(replay),99)
if __name__=='__main__':launch58(run)
