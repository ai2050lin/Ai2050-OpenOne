"""Matched-angle controls and crossing the direct name-value path with suffix components."""
from p4691_run import *

def with_angle(original,donor,wrong):
    def unit(x):
        return x/x.norm(dim=-1,keepdim=True).clamp_min(1e-12)
    def inner(u,v):
        return (u*v).sum(-1,keepdim=True)
    size=original.norm(dim=-1,keepdim=True)
    axis=unit(original)
    along=inner(axis,donor)
    length=(donor-along*axis).norm(dim=-1,keepdim=True)
    out=along*axis+length*unit(wrong-inner(wrong,axis)*axis)
    error=max(float((out.norm(dim=-1,keepdim=True)/size-1).abs().max()),
              float(((inner(out,axis)-along)/size).abs().max()))
    assert error<.0001
    return out,error

@t.no_grad()
def run():
    source=runner.verify(s.tag[0])
    train=runner.verify(s.tag[0]+'t')
    rows=read(B/f'{s.tag}_test.json')
    s.init_scores()
    x,p=runner.inputs([r['ids']for r in rows])
    n=len(rows)
    idx=ar(n)
    slots=p[:,None]+ar(4)-3
    pos=ar(s.W)[None,:]
    mask=pos[:,None,None,:]<=slots[:,None,:,None]
    lo,hi=(t.tensor([r[key]for r in rows],device='cuda')for key in ['lo','hi'])
    name=(pos>=lo[:,None])&(pos<hi[:,None])
    rot=tuple(a[0,slots]for a in s.rot)
    errs={}
    s.log('start',1)
    prior=np.load(source/'arms.npz')
    for k in range(40):
        if k==14:
            h=x[idx[:,None],slots]
            check(errs,'state',array(h)-np.load(source/'f14.npy')[:,2:])
            # Reconstruct the exact original interventions from the locked implementation.
            initial=intervene(h,train,14)
            live={'open':h.clone(),'off':h.clone()}
            for r in range(3):
                prefix=f'14_{r}_'
                for label in ['noC','noD','neither','ownC','ownD']:
                    live['off'+prefix+label]=initial[prefix+label].clone()
                for comp in ['C','D']:
                    stripped=initial[prefix+'no'+comp]
                    orig=(h-stripped).reshape(n,-1)
                    donor=(initial[prefix+'own'+comp]-stripped).reshape(n,-1)
                    # Adjacent 24-object test block preserves class, token count and opposite prompt.
                    wrong=orig[(idx+48)%n ^ 1]
                    aligned,error=with_angle(orig,donor,wrong)
                    errs['angle']=max(error,errs.get('angle',0))
                    replacement=stripped+aligned.reshape_as(h)
                    live['open'+prefix+'angle'+comp]=replacement
                    live['off'+prefix+'angle'+comp]=replacement.clone()
                    live['open'+prefix+'own'+comp]=initial[prefix+'own'+comp]
            del initial
        with s.layers(k)as (block,):
            mem=[]
            for start in range(0,n,32):
                batch=x[start:start+32]
                cache=Cache()
                batch.copy_(block(batch,position_embeddings=s.rot,past_key_values=cache,use_cache=False))
                if k>=14:mem.append(cache.full)
            if k>=14:
                key,val=tuple(t.cat(v)for v in zip(*mem))
                masked=val*~name[:,None,:,None]
                for label,branch in live.items():
                    cache=Prefix((key,masked if label.startswith('off')else val),idx,slots)
                    branch.copy_(block(branch,position_embeddings=rot,attention_mask=mask,
                                       past_key_values=cache,use_cache=False))
        s.log('B'+str(k),int(np.interp(k+1,[0,14,40],[1,25,98])))
    result={label:array(last_score(branch[:,-1]))for label,branch in live.items()}
    for label,y in result.items():
        if label.startswith('open') and 'angle' not in label:
            check(errs,'replay',y-prior[label[4:]or 'base'])
        assert np.isfinite(y).all()
    np.savez(s.out/'cross.npz',**result)
    write(s.out/'audit.json',dict(errors=errs,n=n,peakHost=psutil.Process().memory_info().peak_wset))
if __name__=='__main__':
    runner.B=B
    old.verify(B/'seal.json')
    old.verify(B/'supplement_lock.json')
    old.verify(B/'retry_lock.json')
    runner.start(run)
