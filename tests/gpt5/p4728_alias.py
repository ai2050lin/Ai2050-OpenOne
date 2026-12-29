"""Cross-name identity checks with fixed physical directions independent of the test pair."""
from p4728_score import *
import re
def masks():
    flags=np.ones((128,4),bool)
    for tag in MODELS:
        rows=read(R/f'{tag}.json')['rows']
        for k in range(512):
            def get(form):
                r=rows[k*4+2*form]
                return set(r['ids'][r['lo']:r['end']]),set(re.findall('[a-z]+',r['text'].splitlines()[2].lower()))
            if any(u&v for u,v in zip(get(0),get(1))):flags[k//4,k%4]=False
    return flags
def review(tag):
    d=R/tag
    clean=masks()
    scores=np.load(d/'common.npy').astype(float)
    resp=center(((scores[1::2]-scores[2::2])/2)[...,words])
    base=np.load(d/'base.npy').astype(float).reshape(2,128,4,2,2,17)
    gold=np.array([vocab.index(g[0]['gold'])for g in groups])
    correct=base[...,0,:11].argmax(-1)==gold[None,:,None,None]
    np.save(d/'correct.npy',correct)
    result={}
    for fmt,k in enumerate(['reported','typical']):
        features={}
        sc=resp.reshape(8,2,128,4,2,2,15)[:,fmt].transpose(1,2,3,0,4,5)
        for sl,name in [(slice(4),'fixed'),(slice(4,8),'random')]:
            features[name]=sc[:,:,:,sl].reshape(128,4,2,-1)
            features[name+'Color']=center(sc[:,:,:,sl,0,:11]).reshape(128,4,2,-1)
        features['native']=center(base[fmt,...,0,:11])
        for layer in [0,8,14]:
            with np.load(d/f'early{layer}.npz')as f:
                for field in ['pool']+(['tail']if layer else []):
                    features[f'{field}{layer}']=f[field][fmt*2048:(fmt+1)*2048:2].astype(float).reshape(128,4,2,-1)
        tab={};raw={}
        for rel,order in [('same',[0,1,2,3]),('cross',[0,3,2,1])]:
            match=clean[:,order].reshape(128,2,2).all(-1)
            vals={}
            for feat,x in features.items():
                u=x[:,order[::2]]-x[:,order[1::2]]
                vals[feat]=(unit(u[:,:,0])*unit(u[:,:,1])).sum(-1)
                raw[rel+'_'+feat]=vals[feat]
            vals['edge']=vals['fixed']-vals['random']
            # Denominator is the number of valid pairs; bootstrap whole tetrads only.
            w=W(128)
            for name,m in [('all',np.ones_like(match)),('clean',match)]:
                u=np.stack(list(vals.values()),-1)
                den=w@m.sum(-1)
                sims=w@(u*m[:,:,None]).sum(1)/den[:,None]
                tab[rel+'_'+name]=dict(n=int(m.sum()),groups=int(m.any(-1).sum()),cos=dict(zip(vals,ci(sims))))
        tab['bothNames']=correct[fmt].all(2).sum()
        result[k]=tab
        np.savez(d/f'alias{fmt}.npz',**raw,clean=clean)
    result['four']=correct.all((0,3)).sum()
    write(d/'alias.json',summarize(result))
    print(tag,'both',result['four'])
    for k,a in result['reported'].items():
        if isinstance(a,dict):
            print(k,a['n'],np.round([a['cos'][v][0]for v in ['pool0','pool8','pool14','tail14','native','fixed','random']],3),'edge',np.round(a['cos']['edge'],3))
if __name__=='__main__':
    for t in sys.argv[1:]or MODELS:review(t)
    if len(sys.argv)==1:
        ok=np.stack([np.load(R/t/'correct.npy')for t in MODELS])
        both=ok.all((0,1,4))
        write(R/'eligibility.json',summarize(dict(common=both.sum(),pair=both.reshape(128,2,2).all(-1).sum(),quartets=both.all(-1).sum(),index=np.argwhere(both),byModel=ok.all((1,4)).sum((1,2)))))
