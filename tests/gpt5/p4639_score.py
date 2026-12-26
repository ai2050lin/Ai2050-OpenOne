from p4639_base import *
from sklearn.feature_extraction.text import TfidfVectorizer
from itertools import combinations
def main():
    check_write(M,1<<28)
    f=valid39('fit1');u=valid39('hold1')
    lock=read(M/'lock.json')
    assert lock['time']<read(u/'plan.json')['start'] and sha(M/'lock.json')==read(u/'audit.json')['lock']
    for k,h in lock['files'].items():assert sha(ROOT/k)==h
    rr=read(M/'design.json')['rows'];r=rr[::4]
    n=len(r);test=np.array([not o['train'] for o in r]);ff=np.array([o['group']for o in r])
    a=np.empty((len(rr),2,11));seen=np.zeros(len(rr))
    for p in [f,u]:
        ix=read(p/'audit.json')['ix'];a[ix]=np.load(p/'y.npy').transpose(1,0,2);seen[ix]+=1
    assert (seen==1).all()
    y=a.reshape(n,2,2,2,11)
    assert np.allclose(y.sum(),a.sum())
    np.save(M/'matrix.npy',y)
    d=np.stack([y[:,:,:,0],y[:,:,:,1]-y[:,:,:,0]],axis=3);d-=d.mean(-1,keepdims=True)
    pred={k:v.reshape(d.shape)for k,v in np.load(M/'pred.npz').items()}
    z=pred['joint']
    gold=np.array([o['gold']for o in r])
    audit={}
    def loss(a):return (a*a).sum(-1)/5
    def stats(mask,q):
        gt=d[mask,:,q];p=pred['name'][mask,:,q]
        g=ff[mask];truth=gold[mask,None]
        w=cluster(g,np.eye(len(g)))
        def avg(x):return w@np.asarray(x,float).reshape(len(g),-1).mean(1)
        def gain(x,b):return interval(avg(b-x),avg(b),.05/3)
        def outcome(y):
            return y[:,:,0].argmax(-1),y.sum(2).argmax(-1)
        lead,final=outcome(gt);flip=lead!=final
        idx=(np.arange(len(g))[:,None],np.arange(2)[None,:])
        def delta(x):return abs(x[idx+(lead,)]-x[idx+(final,)])
        trueAB=np.stack([delta(gt[:,:,j])for j in [0,1]],-1)
        result=dict(n=int(mask.sum()),families=len(set(g)),hit=int((lead==truth).sum()),jointCorrect=int((lead==truth).all(1).sum()),flip=int(flip.sum()),third=int((flip&(final!=gt[:,:,0].argsort(-1)[:,:,-2])).sum()),gaps=np.median(trueAB[flip],0).tolist(),model={})
        pool={k:y[mask,:,q]for k,y in pred.items()}
        pool['givenStart']=np.stack([gt[:,:,0],pool['joint'][:,:,1]],2)
        pool['givenEffect']=np.stack([pool['joint'][:,:,0],gt[:,:,1]],2)
        pool['givenOther']=np.stack([d[mask,:,1-q,0],pool['joint'][:,:,1]],2)
        exact={}
        for k,x in pool.items():
            b,e=outcome(x);change=b!=e
            exact[k]=flip&(b==lead)&(e==final)
            rec=dict(start=int((b==lead).sum()),end=int((e==final).sum()),detect=int((change&flip).sum()),both=int(exact[k].sum()),fp=int((change&~flip).sum()),FPR=float(change[~flip].mean()),rms=[],vsName=[],vsMean=[],atFlip=[])
            for j in [0,1]:
                v=loss(x[:,:,j]-gt[:,:,j]);v0=loss(p[:,:,j]-gt[:,:,j])
                rec['rms'].append(float(avg(v).mean()**.5))
                rec['vsName'].append(gain(v,v0))
                rec['vsMean'].append(gain(v,loss(pool['mean'][:,:,j]-gt[:,:,j])))
                rec['atFlip'].append(float(np.median(delta(x[:,:,j]-gt[:,:,j])[flip])))
            result['model'][k]=rec
        result['winnerDelta']=interval(avg(exact['joint'].astype(float)-exact['name']),avg(flip),.05/3)
        return result
    audit['D']=stats(test,1);audit['C']=stats(test,0)
    audit['new']=stats(test&np.array([o['new']for o in r]),1)
    S=np.array([[1,1],[1,-1]])*.5
    def factors(x):return np.einsum('ia,jb,nabkc->nijkc',S,S,x[test])
    a=factors(d)
    out={}
    for i,j,k in [(0,0,'shared'),(1,0,'name'),(0,1,'question'),(1,1,'interaction')]:
        v=a[:,i,j]
        c=cluster(ff[test],loss(v))
        out[k]=dict(energy=c.mean(0).tolist())
        for key in ['joint','name','multi','x20','x0']:
            e=cluster(ff[test],loss(v-factors(pred[key])[:,i,j]))
            out[k][key]=[interval(c[:,q]-e[:,q],c[:,q])for q in (0,1)]
    assert np.allclose((a*a).sum((1,2)),(d[test]**2).mean((1,2)))
    audit['components']=out
    # Within-genus, same annotated colour. Compare same and crossed mappings.
    groups=defaultdict(list)
    for i,o in enumerate(r):
        if test[i]:groups[(o['genus'],o['gold'])].append(i)
    pp=np.array([p for ids in groups.values()for p in combinations(ids,2)]);i,j=pp.T
    f=ff[i];gen=np.array([r[k]['genus']for k in i])
    C=TfidfVectorizer(analyzer='char',ngram_range=(2,4),use_idf=False).fit_transform([o['name'] for o in rr[::2]])
    def cos(a,b):return np.asarray(C[2*a].multiply(C[2*b+1]).sum(1)).ravel()
    chars=(cos(i,i)+cos(j,j)-cos(i,j)-cos(j,i))/2
    lengths=np.array([o['n']for o in rr[::2]]).reshape(n,2)
    t0,t1=lengths[pp,0],lengths[pp,1]
    tie=(abs(chars)<1e-10)&(abs(t0-t1).sum(1)==abs(t0-t1[:,::-1]).sum(1))
    token=[set(o['ids'][3:3+o['n']])for o in rr[::2]]
    clean=np.array([not ((token[2*h]|token[2*k])&(token[2*h+1]|token[2*k+1]))for h,k in pp])
    good=(y[:,:,:,0].argmax(-1)==gold[:,None,None]).all((1,2))
    feats=np.load(M/'early1/feat.npz')
    probe=dict(char=chars)
    for key in feat_keys:
        u=feats[key].reshape(n,2,2,3,-1)
        probe[key]=contrast(u[pp,0,0,0],u[pp,1,1,0])
        if key!='x0':
            h=u[:,:,:,2].astype(float);h-=h[~test].mean((0,1))
            probe[key+'tail']=(contrast(h[pp,0,0],h[pp,1,1])+contrast(h[pp,0,1],h[pp,1,0]))/2
    for key,h in [('actual',d),('forecast',z)]:
        for pos in [0,1]:
            v=h[:,:,:,pos]-h[~test,:,:,pos].mean((0,1))
            probe[key+str(pos)]=(contrast(v[pp,0,0],v[pp,1,1])+contrast(v[pp,0,1],v[pp,1,0]))/2
    audit['alias']={}
    for key,m in dict(all=i>=0,tie=tie,clean=clean,correct=good[i]&good[j],strict=tie&clean&good[i]&good[j]).items():
        fam=[f[m][gen[m]==g][0]for g in sorted(set(gen[m]))]
        audit['alias'][key]=dict(pairs=int(m.sum()),genera=len(fam),families=len(set(fam)),scores={k:ci34(fam,cluster(gen[m],x[m]))for k,x in probe.items()} if len(fam)else {})
    np.savez(M/'pairs.npz',pp=pp,tie=tie,clean=clean,good=good,**probe)
    write(M/'summary.json',audit)
    print('D',audit['D']['model']['joint'])
feat_keys=['x0','x8','x14','x20']
if __name__=='__main__':main()
