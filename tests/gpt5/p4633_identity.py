from p4633_base import *
from p4632_facts import ci,collect
def contrast(u,v):
    def unit(x):
        z=np.asarray(x,dtype=float).reshape(len(x),2,-1)
        return z/np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1e-12)
    a,b=unit(u),unit(v)
    return ((a*(b-b[:,::-1])).sum(-1)).mean(1)
def main():
    check_write(E,1<<30)
    p=read(D/'pool.json');gr=read(D/'freeze.json')['sets']
    f=valid33('names1');z=read(f/'design.json')
    y=np.load(f/'y.npy').transpose(1,0,2)[:,:,:11].astype(float)
    yy=y-y.mean(-1,keepdims=True)
    dic=defaultdict(list)
    for j,r in enumerate(z['contrast']):dic[r['i']].append(j)
    a=collect('screen1',p);b=collect('confirm1',p)
    newer=np.load(f/'extra.npy')[:,:11]
    extra=defaultdict(list)
    for j,r in enumerate(z['alias'][::4]):
        q=newer[4*j:4*j+4].argmax(-1)
        extra[r['i']].append(dict(name=r['form'],ok=bool((q==p[r['i']]['gold']).all()),strict=r['strict'],kind=r['k']))
    def dual(i,strict):
        h=np.concatenate([a[i],b[i]]).argmax(-1)==p[i]['gold']
        return h[:,0].all() and (h[:,1:].all(0).any() or any(o['ok']and(o['strict']or not strict)for o in extra[i]))
    pairs=[ab for v in gr['000']['groups'].values()for ab in v['qualified']]
    results=dict(extra=dict(extra),strict=[ab for ab in pairs if all(dual(i,True)for i in ab)],loose=[ab for ab in pairs if all(dual(i,False)for i in ab)])
    print('extra',sum(o['ok']for q in extra.values() for o in q),results['strict'],results['loose'])
    for k in ['011','010']:
        cp=[v['control'] for v in gr[k]['groups'].values()]
        ix=np.array([[dic[i] for i in pair]for pair in cp])
        labels=np.array([[p[i]['gold']for i in pair]for pair in cp])
        h=yy[ix]
        d=h[:,:,:,1:]-h[:,:,:,:1]
        cur=contrast(d[:,:,0],d[:,:,1])
        ref=contrast(h[:,:,0,0],h[:,:,1,0])
        old=np.array([[a[i][1]-a[i][0]for i in pair]for pair in cp])
        old-=old.mean(-1,keepdims=True)
        cross=[contrast(old[:,:,l],d[:,:,1-l].mean(-2))for l in [0,1]]
        from sklearn.feature_extraction.text import TfidfVectorizer
        words=[r['form']for r in z['contrast']]
        char=TfidfVectorizer(analyzer='char',ngram_range=(2,4),use_idf=False).fit_transform(words).toarray()
        cs=contrast(char[ix[:,:,0]],char[ix[:,:,1]])
        leng=np.array([len(r['ids'])-11 for r in z['contrast']])[ix]
        length=(abs(leng[:,:,0]-leng[:,::-1,1])-abs(leng[:,:,0]-leng[:,:,1])).mean(1)
        # Does functional matching survive ties on both baselines?
        tie=(abs(cs)<1e-10)&(length==0)
        hit=(h[:,:,:,0].argmax(-1)==labels[:,:,None]).all((1,2))
        r=dict(n=len(cp),effect=ci(cur,.05/3),natural=ci(ref),char=ci(cs),length=ci(length),vs_natural=ci(cur-ref,.05/3),vs_char=ci(cur-cs,.05/3),cross=[ci(q) for q in cross],ties=int(tie.sum()),tie_effect=ci(cur[tie]),correct=int(hit.sum()),correct_effect=ci(cur[hit]),win=int(sum(cur>0)),per=cur.tolist())
        results[k]=r
        print(k,{q:v for q,v in r.items()if q!='per'})
    write(E/'identity.json',results)
if __name__=='__main__':main()