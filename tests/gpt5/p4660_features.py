"""Prediction inputs stop at hs8. No labels, late activations, or logits."""
from p4660_response import *

def paired(tag,test):
    base,src,rows=locations(tag,test)
    items=read(base/'pairs.json')
    ix=np.arange(len(rows)).reshape(2,-1,2)[:,[o['index']for o in items]]
    words=[]
    for i in ix[:,:,0].ravel():
        r=rows[i]
        words.append(r['ids'][r['start']:r['end']])
    levels=[]
    for level in [0,4,8]:
        field=np.load(src/f'h{level}.npy',mmap_mode='r')
        if not test and level<8:field=field[376:]
        assert len(field)==len(rows)
        states=[field[ix[:,:,0],0]]
        if level:
            for positions in [slice(1,3),slice(3,5)]:
                h=field[ix,positions].reshape(2,len(items),2,-1)
                states.extend([h[:,:,1],h[:,:,1]-h[:,:,0]])
        levels.append(states)
    return words,levels

def kernels(tag):
    old=paired(tag,False)
    new=paired(tag,True)
    vocab=sorted(set(sum(old[0]+new[0],[])))
    def bow(words):
        return np.array([[k in w for k in vocab]for w in words],float).reshape(2,-1,len(vocab))
    levels=[[np.concatenate([bow(old[0]),bow(new[0])],axis=1)]]
    for a,b in zip(old[1],new[1]):
        levels.append([np.concatenate([u,v],axis=1)for u,v in zip(a,b)])
    train=np.load(B/'train_refs.npy')
    test=np.load(B/'test_refs.npy')
    n=train.shape[1]
    refs=np.concatenate([train,np.where(test<0,-1,test+n)],axis=1)
    ix=np.arange(refs.shape[1])
    for side in range(2):
        # Reuse the same input Gram matrix across all donor selections.
        for depth,fields in enumerate(levels):
            totals=np.zeros((4,len(ix),n))
            for field in fields:
                v=field[side].astype(float)
                alt=field[1-side].astype(float)
                blocks=[v,v-v[ix^1],alt-alt[ix^1]]
                for r in range(4):
                    active=refs[side,:,r-1] if r else ix
                    source=v[np.where(active>=0,active,ix)]
                    feats=blocks+[source,source-v] if r else blocks
                    X=np.stack(feats,axis=1)
                    normal=units(X)
                    lens=np.log(np.maximum(np.linalg.norm(X,axis=-1),1.e-7))
                    rel=np.concatenate([lens,(normal@normal.transpose(0,2,1)).reshape(len(ix),-1)],axis=1)
                    scale=rel[:n].std(0)
                    z=(rel-rel[:n].mean(0))/np.maximum(scale,1.e-5)
                    z[:,scale<1.e-5]=0
                    z=np.clip(z,-3,3)
                    flat=normal.reshape(len(ix),-1)
                    totals[r]+=(flat@flat[:n].T/len(feats)+z@z[:n].T/z.shape[1])/2
            if depth==0:accumulated=totals
            else:accumulated=accumulated+totals/len(fields)
            yield side,depth,accumulated/(depth+1)
