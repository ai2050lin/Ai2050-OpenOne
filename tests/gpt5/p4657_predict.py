from p4657_base import *
from p4656_predict import unit
models=['form','E','name','tail','joint']
def weights(tag):
    m=read(B/'meta.json');a=B/(tag[0]+'1');rows=read(B/(tag+'.json'))
    for k,h in read(a/'done.json').items():assert sha(a/k)==h,k
    n=len(m['test']);l=len(m['train'])
    tok=[r['ids'][r['start']:r['end']]for r in rows]
    vocab=sorted(set(sum(tok,[])))
    F=np.concatenate([unit(np.array([[x.count(i)for i in vocab]for x in tok],float)),
        np.eye(max(map(len,tok)))[np.array(list(map(len,tok)))-1],
        np.array([[x[0]==i for i in vocab]for x in tok])],-1)
    src=[F]+[np.load(a/(nm+'.npy'),mmap_mode='r')for nm in models[1:4]]
    W=np.zeros((len(models),2,n,l))
    for lang in [0,1]:
        for pl in [False,True]:
            tr,te=[np.flatnonzero([int(o['panel']=='plant')==pl for o in m[k]])for k in ('train','test')]
            ix=np.r_[(lang*l+tr)*4,8*l+(lang*n+te)*2];c=len(tr)
            ker=[]
            for i,x in enumerate(src):
                h=x[ix[:,None]+np.arange(2)].astype(float).reshape(len(ix),-1,x.shape[-1])
                if i:h-=h[:c].mean(0)
                h=unit(h).reshape(len(ix),-1)/np.sqrt(h.shape[1])
                ker.append(h@h.T)
            ker.append((ker[2]+ker[3])/2)
            for j,K in enumerate(ker):
                w=np.linalg.solve(K[:c,:c]+np.eye(c)*.5,K[:c,c:]).T
                w+=(1-w.sum(-1,keepdims=True))/c
                W[j,lang,te[:,None],tr]=w
    assert abs(W.sum(-1)-1).max()<1e-8
    p=B/(tag+'_W.npy');np.save(p,W)
    return [p,a/'done.json']
if __name__=='__main__':
    assert not (B/'forecast.json').exists()and not (B/'q2').exists()
    files=[Path(__file__),B/'seal.json']
    for tg in tags:files+=weights(tg)
    write(B/'forecast.json',{str(p.relative_to(ROOT)):sha(p)for p in files})
    print(time.strftime('%F %T'),sha(B/'forecast.json'))
