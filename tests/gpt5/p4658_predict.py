"""Fit exclusively on P4657. The new screen is used for making matched sets only."""
from p4658_base import *
from collections import defaultdict
methods=['mean','form','E','h4','h8','direct']
def center(x):return x-x.mean(-1,keepdims=True)
def square(x):return (x*x).mean(-1)
def components(zero,native,plus,minus):
    x=center(native-zero)
    y=center((plus-minus)/2)
    return np.stack([square(x),(x*y).mean(-1),square(y)],-1)
def paired():
    panel=read(B/'panel.json')
    gold=np.array([a['gold']for a in panel])
    eligible=np.ones(len(panel),bool)
    counts={}
    for tag in tags:
        y=np.load(B/(tag[0]+'1/scores.npy'))
        ok=(y.argmax(-1)==gold[:,None]).all((0,2))
        counts[tag]=int(ok.sum())
        eligible &= ok
    counts['both']=int(eligible.sum())
    bins=defaultdict(list)
    for i,a in enumerate(panel):bins[a['bin']].append(i)
    selected=[]
    for key,pool in bins.items():
        good=[i for i in pool if eligible[i]]
        order=good+[i for i in pool if not eligible[i]]
        for j in range(0,len(order)-1,2):
            ij=order[j:j+2]
            for i in ij:
                selected.append(dict(panel[i],index=i,both=bool(eligible[ij].all())))
    for mask in ('all','both','novel'):
        subset=[a for a in selected if mask=='all' or (a['both']and (mask=='both'or a['novel']))]
        counts[mask+'_pairs']=len(subset)//2
        counts[mask+'_groups']=len({a['group']for a in subset})
    print(counts)
    write(B/'pairs.json',selected)
    write(B/'screen.json',counts)
    return np.array([a['index']for a in selected])
def norm(x):return np.sqrt((x*x).sum(-1,keepdims=True)).clip(1.e-10)
def relation(x):
    other=x[:,np.arange(x.shape[1])^1]
    diff=x-other
    unit=x/norm(x)
    cross=diff/norm(diff)
    return np.concatenate([(unit*unit[::-1]).sum(-1,keepdims=True),
        (cross*cross[::-1]).sum(-1,keepdims=True),np.log(norm(x)),np.log(norm(diff)),
        np.log(norm(diff[::-1])/norm(diff)),(unit*cross).sum(-1,keepdims=True)],-1)
def features(tag,index):
    archive=B/(tag[0]+'1')
    rows=read(B/(tag+'.json'))[::2]
    ids=[r['ids'][r['start']:r['end']]for r in rows]
    def join(x):
        a=x[:188].reshape(2,94,-1)
        b=x[188:].reshape(2,-1,a.shape[-1])
        return np.concatenate([a,b[:,index]],axis=1)
    lengths=join(np.array([len(z)for z in ids]))
    form=np.concatenate([lengths,lengths[::-1]],-1)
    for j in [0,-1,None]:
        vocab=sorted(set(sum(ids,[])))
        X=join(np.array([[u in z if j is None else z[j]==u for u in vocab]for z in ids],float))
        form=np.concatenate([form,relation(X)],axis=-1)
    blocks=[form]
    for k in [0,4,8]:
        z=np.load(archive/f'h{k}.npy',mmap_mode='r')
        if k==8:
            old=O57/(tag[0]+'1')
            pooled=np.load(old/'name.npy')[-816:].reshape(2,204,2,1,-1)[:,38:132]
            tail=np.load(old/'tail.npy')[-816:].reshape(2,204,2,4,-1)[:,38:132]
            train=np.concatenate([pooled,tail],3).reshape(376,5,-1)
            z=np.concatenate([train,z])
        f=[relation(join(z[::2,0].astype(float)))]
        if k:
            for pos in [slice(1,3),slice(3,5)]:
                u=join(z[::2,pos].astype(float))
                v=join(z[1::2,pos].astype(float))
                f.extend([relation(u),relation(v-u)])
        blocks.append(np.concatenate(f,-1))
    return blocks
def predict(tag,index):
    archive=O57/(tag[0]+'3')
    y=np.load(archive/'scores.npy').astype(float)[:,:,38:132]
    labels=read(archive/'spec.json')
    target=components(*(y[labels.index(k)]for k in ('pairErase','native','pairAlias','pairWrong')))
    feature=features(tag,index)
    outputs=[]
    for j in [0,1]:
        t=target[j]
        theta=np.clip(t[:,1]/np.maximum(t[:,2],1e-15),0,1)
        field=np.c_[t[:,1:]/t[:,:1],theta]
        w=t[:,0]/t[:,0].mean()
        mu=np.average(field,axis=0,weights=w)
        estimates=[np.tile(mu,(len(index),1))]
        for depth in range(4):
            X=np.concatenate([x[j]for x in feature[:depth+1]],axis=1)
            X=np.clip((X-X[:94].mean(0))/X[:94].std(0).clip(1e-6),-3,3)
            K=X@X[:94].T/X.shape[1]
            coef=np.linalg.solve(K[:94]+np.diag(1.0/w),field-mu)
            estimates.append(mu+K[94:]@coef)
        values=np.array(estimates)
        values[:,:,1]=values[:,:,1].clip(.05,10)
        values[:,:,2]=np.clip(values[:,:,2],0,1)
        out=np.concatenate([values,values[-1:]],axis=0)
        out[:-1,:,2]=np.clip(values[:,:,0]/values[:,:,1],0,1)
        outputs.append(out)
    out=np.stack(outputs,axis=1)
    assert np.isfinite(out).all()
    np.save(B/(tag+'_forecast.npy'),out)
if __name__=='__main__':
    assert not (B/'forecast.json').exists()
    files=[B/'seal.json',Path(__file__),B/'pairs.json',B/'screen.json',B/'design.md']
    for tag in tags:
        p=B/(tag[0]+'1')
        for k,h in read(p/'done.json').items():assert sha(p/k)==h
        files.append(p/'done.json')
    index=paired()
    for tag in tags:
        predict(tag,index)
        files.append(B/(tag+'_forecast.npy'))
    write(B/'forecast.json',{str(f.relative_to(ROOT)):sha(f)for f in files})
    print(time.strftime('%T'),sha(B/'forecast.json'))
