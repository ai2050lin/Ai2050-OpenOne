"""Development-only sufficient statistics for approximating previous-name QK scores."""
from p4544_base import *
LEARN=dict(SCOPE44,cuda=True,seconds=600,goal='Approximate only earlier-name logits, not true color, identity, QK for frame/self, V, or downstream computations. Frozen design uses NP2 alias dev only, 766 pairs, genus-uniform recipient weights, uniform visible edges per recipient, zero for padding; natural queries strictly after name onset and strictly before terminal. Four lag buckets 1,2,3,4+. Fit logit sum by least squares with bucket intercept, per-head shared subset of 16 products q_r*k_r/sqrt(128) selected greedily from 128. Controls mean by lag, pseudorandom 16 and full. Ridge 1e-5 of average variance, fixed before fitting. No test labels or future endpoint logits. Score of before-name prompt and self known exactly.')
def run(p,d,ids,w):
    t,old,log=engine.gpu_entry(d,seconds=600)
    end,diff,same,_=descriptors(ids)
    with t.inference_mode():
        net=old.Stream(p['snapshot']);net.hues=p['choices']
        hs,pos,mask,rot=prepare(t,net,dict(meta=dict(qid=ids)))
        acc=t.zeros(4,40,129,129,device='cuda',dtype=t.float64)
        counts=np.zeros(4,dtype=int)
        with net.block(0)as layer:
            for i,x in enumerate(hs):
                sl=slice(i*8,i*8+8);sel=(diff|same)[sl]
                a,r,c=np.where(sel[:,:,None]&sel[:,None,:]&np.tri(64,k=-1,dtype=bool))
                s=sel.sum(1);weight=w[sl][a]*2/(s[a]*(s[a]-1))
                q,k,_=net.qkv(layer,x,rot)
                val=q[a,:,r].float()*k[a,:,c].float()*layer.self_attn.scaling
                vec=t.nn.functional.pad(val,(0,1),value=1.).double()
                for lag in range(4):
                    at=np.flatnonzero(np.minimum(r-c-1,3)==lag)
                    if not len(at):continue
                    counts[lag]+=(weight[at]>0).sum()
                    X=vec[at].transpose(0,1)
                    acc[lag]+=X.transpose(1,2)@(X*t.tensor(weight[at],device='cuda')[None,:,None])
                if i%40==0:log('dev',i+1,len(hs))
        mom=acc.cpu().numpy()
        require((counts>0).all() and np.isfinite(mom).all()and (mom[:,:,128,128].sum(0)<=1.00001).all(),'moments')
        np.savez(d/'moments.npz',counts=counts,weights=w,ids=ids,mom=mom)
        log('done',len(hs),len(hs))
if __name__=='__main__':
    p=protocol('learn',LEARN,['learn'],['reuse'])
    ids,w=dev();p.update(ids=ids.tolist(),families=sorted(set(split()[1])))
    gpu(p,run,ids,w)
