from p4636_causal import *
class Panel:
    def __init__(self,r):
        self.rr=r;self.n=len(r)
        self.ids=np.array([o['id']for o in r]);self.f=np.array([o['group']for o in r])
        u=np.unique(self.ids);ff=np.array([self.f[self.ids==i][0]for i in u])
        self.ff=np.unique(ff)
        self.W=cluster(ff,np.stack([(self.ids==i)/sum(self.ids==i) for i in u]))
    def agg(self,x):
        a=np.asarray(x,dtype=float).reshape(self.n,-1).mean(1)
        return self.W@a
    def gain(self,e,b,alpha=.05):
        return interval(self.agg(b)-self.agg(e),self.agg(b),alpha)
    def avg(self,v):return ci(self.agg(v))
    def rms(self,v):return float(self.agg(v*v).mean()**.5)
def pair(x):
    a,b=np.triu_indices(11,1)
    return x[...,a]-x[...,b]
def cos(x,y):
    return np.einsum('ij,ij->i',flat(x),flat(y))
def gfull(g):
    v=g.sum(1)/11
    return np.stack([-v if j==9 else g[:,COL.index(j)]-v for j in range(11)],1)
def identity(doc,l,fit,p):
    rr=doc['rows'];ix=np.array(doc['pairs']);tr=l['tr'];ts=l['ts']
    f=np.array([rr[i]['group']for i in ix[:,0]])
    gen=np.array([rr[i]['genus']for i in ix[:,0]])
    # re-index to the 158 names that occur in this test
    unique,idx=np.unique(np.stack([ix,ix+1],2),return_inverse=True)
    idx=idx.reshape(len(ix),2,2);r=[rr[i]for i in unique]
    M=len(r);V=np.empty((M,11,1024),dtype='f')
    G=np.empty((M,10,11,1024),dtype='f');Y=np.empty((M,2,11))
    for ids,folder in [(tr,fit),(ts,p)]:
        pick=[i for i,j in enumerate(unique)if j in ids]
        at=[ids.index(unique[i])for i in pick];n=np.array([r[i]['n']for i in pick])
        V[pick]=np.load(folder/'V.npy')[at]
        G[pick]=gradname(np.load(folder/'grad.npy',mmap_mode='r')[at],n)
        Y[pick]=np.load(folder/'y.npy')[:,at].transpose(1,0,2)
    good=(Y[:,0].argmax(-1)==[o['gold']for o in r])[idx].all((1,2))
    def comparison(x):return contrast(x[idx[:,:,0]],x[idx[:,:,1]])
    def mean(v,m,alpha=.05):
        if not m.any():return [0,0,0,None]
        a,b=f[m],gen[m];ff=[a[b==i][0]for i in sorted(set(b))]
        return [int(m.sum()),len(set(b)),len(set(a)),ci34(ff,cluster(b,v[m]),alpha)]
    char=comparison(TfidfVectorizer(analyzer='char',ngram_range=(2,4),use_idf=False).fit_transform([o['name']for o in r]).toarray())
    L=np.array([o['n']for o in r])[idx]
    ties=((abs(L[:,:,0]-L[:,::-1,1])-abs(L[:,:,0]-L[:,:,1])).sum(1)==0)&(abs(char)<1.e-10)
    val=np.array([i in ts for i in ix[:,0]])
    m=np.ones(len(ix),bool);out={}
    for k,w in dict(char=char,V=comparison(V),gradient=comparison(gfull(G)),response=comparison(center(Y[:,1]-Y[:,0])),raw=comparison(center(Y[:,0]))).items():
        out[k]=dict(all=mean(w,m,.05/3 if k=='gradient'else .05),good=mean(w,good),unseen=mean(w,val),vsChar=mean(w-char,m),ties=mean(w,ties),wins=int((w>0).sum()),per=w.tolist())
    write(H/'identity.json',out)
def main():
    check_write(H,1<<30);p=valid36('test1');fit=valid36('fit1')
    l=read(H/'lock.json');ts=l['ts'];tr=l['tr']
    assert l['time']<read(p/'plan.json')['start'] and sha(H/'lock.json')==read(p/'audit.json')['lock']
    for k,h in l['files'].items():assert sha(ROOT/k)==h
    doc=read(H/'design.json');r=[doc['rows'][i]for i in ts]
    gold=np.array([o['gold']for o in r]);n=np.array([o['n']for o in r]);N=len(r)
    q=Panel(r);pV=np.load(H/'v.npz');V=np.load(p/'V.npy')
    err={k:((v[ts]-V).astype('d')**2).sum((1,2))/n for k,v in pV.items()}
    out={'V':{k:q.gain(w,err['mean'],.05/3)for k,w in err.items()},'Vvs0':q.gain(err['x14'],err['x0'],.05/3)}
    G=gradname(np.load(p/'grad.npy',mmap_mode='r'),n)
    pg=np.load(H/'ghat.npy',mmap_mode='r')[ts]
    out['gradcos']=q.avg(cos(gfull(G),gfull(pg)))
    v=pV['x14'][ts]
    effect={k:a[ts]for k,a in np.load(H/'effect.npz').items()}
    assert np.allclose(effect['product'],deriv(pg,v))
    effect.update(realG=deriv(G,v),realV=deriv(pg,V),both=deriv(G,V))
    y,z=np.load(p/'y.npy').astype('d');base={k:a[ts]for k,a in np.load(H/'base.npz').items()}
    d=center(z-y);t=pair(d);e={k:(pair(w)-t)**2 for k,w in effect.items()}
    raw=y.argmax(-1);post=z.argmax(-1);flip=post!=raw
    out['effect']={k:dict(gain=q.gain(u,e['mean'],.05/3),rms=float(q.agg(u).mean()**.5),sign=q.avg(pair(effect[k])*t>0))for k,u in e.items()}
    out['vsChar']=q.gain(e['product'],e['char'],.05/3)
    out['vsCommon']=q.gain(e['product'],e['common'])
    out['actual']=dict(switch=int(flip.sum()),baseColor=np.bincount(raw,minlength=11).tolist(),postColor=np.bincount(post,minlength=11).tolist())
    out['top']={}
    for tag in ['all','old','new']:
        sel=np.array([tag=='all'or o['origin']==tag for o in r])
        P0=Panel([o for o,b in zip(r,sel)if b])
        b0=gold[sel];cnt=lambda w:int((w&sel).sum())
        m=dict(n=int(sel.sum()),objects=len(set(q.ids[sel])),fam=len(P0.ff),correct=cnt(raw==gold),changed=cnt(flip),gain=P0.gain(e['product'][sel],e['mean'][sel]),V=P0.gain(err['x14'][sel],err['mean'][sel]),base={})
        def macro(w):return float(np.mean([(w[sel][b0==c]==c).mean()for c in np.unique(b0)]))
        m['macro']=macro(raw)
        for k,u in base.items():
            a=u.argmax(-1);b=(u+effect['product']).argmax(-1)
            m['base'][k]=dict(model=cnt(a==raw),fact=cnt(a==gold),macro=macro(a),post=cnt(b==post),calls=np.bincount(a[sel],minlength=11).tolist())
        out['top'][tag]=m
    out['flips']={}
    second=np.argsort(y,axis=1)[:,-2]
    for k,u in base.items():
        for method in ['product','cal','x14']:
            a=u.argmax(-1);b=(u+effect[method]).argmax(-1);c=a!=b
            out['flips'][k+'/'+method]=[int(w.sum())for w in [flip&c,~flip&c,flip&~c,(b==post)&flip&c,(a==raw)&(b==post)&flip,(np.argsort(u,axis=1)[:,-2]==second)]]
    per=np.arange(N)
    def margin(x):return x[per,raw]-x[per,second]
    out['diagnostic']={}
    for k,w in effect.items():
        cf=(y+w).argmax(-1)
        out['diagnostic'][k]=dict(leaderRms=q.rms(margin(w-d)),hits=int(sum(flip&(cf==post))),fp=int(sum(~flip&(cf!=post))))
    write(H/'summary.json',out);identity(doc,l,fit,p)
if __name__=='__main__':main()
