from p4656_panel import *
methods=['mean','form','E','hs4','hs8']
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-20)
def weights(tg):
    a=B/(tg[0]+'1');rows=read(B/(tg+'.json'))
    files=[a/'done.json']
    for k,h in read(a/'done.json').items():assert sha(a/k)==h
    ids=[r['ids'][r['start']:r['end']]for r in rows[::4]]
    vocab=sorted(set(sum(ids,[])))
    form=np.concatenate([unit(np.array([[x.count(i)for i in vocab]for x in ids],float)),
        np.array([[x[0]==i for i in vocab]for x in ids]),np.eye(max(map(len,ids)))[np.array(list(map(len,ids)))-1]],-1)
    F=unit(form);K=np.broadcast_to(F@F.T,(4,166,166))
    ker=[K*0,K]
    for n in [0,4,8]:
        x=np.load(a/f'h{n}.npy').astype(float)
        if not n:x=x[:,:,:1]
        x=unit(x-x[:90].mean(0))
        h=x.reshape(166,4,-1).transpose(1,0,2)/np.sqrt(x.shape[2])
        ker.append(h@h.transpose(0,2,1))
    out=[]
    for v in ker:
        w=np.linalg.solve(v[:,:90,:90]+np.eye(90)*.5,v[:,:90,90:]).transpose(0,2,1)
        w+=(1-w.sum(-1,keepdims=True))/90
        assert abs(w.sum(-1)-1).max()<1e-8 and np.isfinite(w).all()
        out.append(w)
    p=B/(tg+'_W.npy');np.save(p,out);files.append(p)
    return files
if __name__=='__main__':
    assert not (B/'forecast.json').exists() and not (B/'q2').exists()
    files=[Path(__file__),B/'seal.json',B/'design.md']
    for t in tags:files+=weights(t)
    write(B/'forecast.json',{str(p.relative_to(ROOT)):sha(p)for p in files})
    print(time.strftime('%F %T'),sha(B/'forecast.json'))
