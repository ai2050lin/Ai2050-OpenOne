from p4766_sources import *
import p4765_score as prev
from functools import lru_cache
def get(k):
    prev.R=R;prev.N=len(read(R/f'{k}_rows.json'))
    prev.read=lambda f: read(R/f'{k}_rows.json'if f==R/'rows.json'else f)
    try:return prev.Atlas(k)
    finally:prev.read=read
@lru_cache(30)
def weights(n):return np.random.default_rng(4766).multinomial(n,[1/n]*n,size=4000)/n
def estimate(v,ids=None):
    x=np.asarray(v,float)
    if not len(x):return None
    if ids is not None:
        _,j=np.unique(ids,return_inverse=True);x=np.bincount(j,weights=x)/np.bincount(j)
    assert np.isfinite(x).all()
    return [float(x.mean()),*np.percentile(weights(len(x))@x,[2.5,97.5]).tolist()]
def qwen(t):
    n=t.k;good=t.hit[:,0]&t.good;labels=np.array([r['answer']for r in t.rows]);given=t.task=='given'
    u=np.where(given&good)[0];alt=np.where(~given)[0]
    rec=dict(correct=[len(u),int(given.sum()),int(good[alt].sum()),len(alt)])
    raw=t.raw['34']['up'];v=np.load(t.d/'sources.npz');signs=raw>0
    static=raw[0]-(v['B29_selected']+v['B32_selected'])*v['B34_scale']
    rec['energy']={};rec['sign']={}
    for j in (29,32):
        a,b,c,d=np.load(t.d/f'B{j}.npz')['energy']
        rec['energy'][str(j)]=[float(abs(a-d).max()),float(abs((a-d)/a).max()),float(c.max())]
    for i,color in enumerate(['white','yellow','black']):
        def obs(ii):return [int(positive[ii].sum()),len(ii)]
        positive=signs[0,:,i]if i==2 else ~signs[0,:,i]
        x=u[(labels[u]==color)&good[u^1]];y=x^1
        z=alt[labels[alt]==color]
        token=t.tk.encode(' '+color,add_special_tokens=False).ids[-1]
        matched=np.array([t.token(p).strip().lower()==color for p in t.base])
        flips={a:signs[t.ix(a),:,i]!=signs[0,:,i]for a in ('heads','headsCtrl','matched','mlps','both')}
        flips['static']=(static[:,i]>0)!=signs[0,:,i]
        rec['sign'][color]=dict(id=t.doc['target']['34'][i],positive=i==2,target=obs(x),other=obs(y),nPairs=len(set(t.cl[x])),
          effect=estimate(positive[x]*1.-positive[y],t.cl[x]),typical=obs(z),typicalOther=obs(alt[labels[alt]!=color]),
          model=obs(alt[matched[alt]]),modelOther=obs(alt[~matched[alt]]),flips={k:int(a[u].sum())for k,a in flips.items()},
          vs={a:estimate(flips['heads'][u]*1.-flips[a][u],t.cl[u])for a in ['static','headsCtrl','matched']},
          direct=estimate(t.m['u'+str(i)][x],t.cl[x]))
    rec['ci']={k:estimate(t.m[k][u],t.cl[u])for k in ['damage','specific','upGain','upCtrl','upGate','headGain','mlpGain']}
    def report(a):
        lost=~t.hit[u,t.ix('both')];ok=t.hit[u,t.ix(a)]
        return [int(ok.sum()),int((lost&ok).sum()),int((~lost&~ok).sum())]
    rec['changes']={a:report(a)for a in t.arms}
    rec['maxRecon']=float(np.max(abs(sum(x for a,x in v.items() if a.endswith(('mlp','attention','entry')))*v['B34_scale']-raw[0])))
    return rec
def glm(t):
    a,b=t.pairs['nonArticle'].T
    assert len(a)>0 and len(set(t.cl[np.r_[a,b]]))==len(a)*2
    assert (t.base[a]==t.base[b]).all()and t.hit[a,0].all()and not t.hit[b,0].any()
    assert max(abs(t.p[a]-t.p[b]))<=.05
    for i,j in zip(a,b):
        x,y=(t.doc['seq'][k]for k in (i,j))
        assert x[-1]==y[-1]and len(x)==len(y)
    words=np.array([t.token(v).strip().lower()for v in t.base[a]])
    assert all(w.isalpha() and w not in ['a','an','the']for w in words)
    keys=['entropy','gap','entropyCtrl','gapCtrl','ref','hit','top']
    def report(ii):
        z={}
        for k,u in [('hit',a[ii]),('miss',b[ii])]:
            z[k]=dict(n=len(u),flip=int((t.win[u,2]!=t.base[u]).sum()),recovered=int((t.win[u,2]==t.ref[u]).sum()),ci={k:estimate(t.m[k][u])for k in keys})
        z['diff']={k:estimate(t.m[k][a[ii]]-t.m[k][b[ii]])for k in keys}
        return z
    count=collections.Counter(words)
    return dict(n=len(a),tokens=dict(count.most_common()),maxGap=float(abs(t.p[a]-t.p[b]).max()),all=report(np.ones(len(a),bool)),other=report(words!=count.most_common(1)[0][0]),byWord={w:report(words==w)for w in count})
if __name__=='__main__':
    for k in sys.argv[1:]:
        t=get(k);rec=globals()[k](t);write(R/f'{k}_report.json',rec)
        print(k,str(rec)[:1700])
