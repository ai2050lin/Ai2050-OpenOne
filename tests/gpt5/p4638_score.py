from p4638_joint import *
@t.no_grad()
def run(doc):
    l=read(L/'lock.json');rr=doc['rows'];tr=l['tr'];ts=l['ts'];r=[rr[i] for i in ts]
    n=np.array([o['n']for o in r]);q=Panel(r)
    test=valid('test1');fit=valid('fit1')
    assert l['time']<read(test/'plan.json')['start'] and read(test/'audit.json')['lock']==sha(L/'lock.json')
    for k,h in l['files'].items():assert sha(ROOT/k)==h
    A,T,V=inputs37(fit);early=valid('early1')
    truth=[np.load(test/k,mmap_mode='c')for k in ['P.npy','D.npy','V.npy']]
    w=dev(np.load(L/'weights.npz')['x14'][ts]);proxy=dev(np.load(early/'proxy14.npy'))
    values=defaultdict(list)
    for i in range(0,len(r),32):
        a=slice(i,i+32);p,d,v=step(w[a],A,T,V,proxy[ts[a]],proxy[tr],dev(n[a]).long())
        P0,D0,V0=[dev(x[a])for x in truth]
        for j in range(4):
            g=rebuild(P0 if j&1 else p,D0 if j&2 else d).cpu().numpy()
            for c in [0,4]:values[c+j].append(deriv(g,(V0 if c else v).cpu().numpy()))
        if not i%128:s.log('audit '+str(i),int(10+65*i/len(r)))
    y,z=np.load(test/'y.npy').astype('d');delta=z-y
    b={k:v[ts]for k,v in np.load(L/'base.npz').items()}
    e={k:v[ts]for k,v in np.load(L/'effect.npz').items()}
    cells=np.stack([np.concatenate(values[j])for j in range(8)])
    assert np.allclose(cells[0],e['product'],atol=.0002)
    np.save(s.out/'cells.npy',cells)
    mse=np.stack([q.agg(pair(u-delta)**2) for u in cells])
    out={'cells':mse.mean(1).tolist(),'replaceP':interval(mse[0]-mse[1],mse[0]),'start':{},'change':{},'leaders':{},'groups':{}}
    for j,key in [(1,'P'),(2,'D'),(4,'V')]:
        ch=[mse[k]-mse[k+j]for k in range(8)if not k&j]
        out[key]=interval((2*ch[0]+ch[1]+ch[2]+2*ch[3])/6,mse[0]-mse[7])
    eb={k:pair(v-y)**2 for k,v in b.items()};eb['true']=np.zeros_like(eb['joint'])
    ee={k:pair(v-delta)**2 for k,v in e.items()}
    first=y.argmax(1);last=z.argmax(1);flip=first!=last;second=np.argsort(y)[:,-2];a=np.arange(len(y))
    def gap(x):return x[a,first]-x[a,second]
    for k,x in eb.items():
        if k=='true':continue
        out['start'][k]=dict(mean=q.gain(x,eb['mean']),name=q.gain(x,eb['name']),margin=q.rms(gap(b[k]-y)))
    for k,x in ee.items():
        out['change'][k]=dict(mean=q.gain(x,ee['mean']),ind=q.gain(x,ee['independent'],.05/3),direct=q.gain(x,ee['x14'],.05/3),rms=float(q.agg(x).mean()**.5))
    outcomes={}
    for k,(h,u)in dict(joint=(b['joint'],e['second']),neutral=(b['neutral'],e['second']),name=(b['name'],e['name']),mean=(b['mean'],e['mean']),char=(b['char'],e['char']),previous=(b['x14'],e['product']),givenStart=(y,e['second']),givenChange=(b['joint'],delta)).items():
        g=h.argmax(1);v=(h+u).argmax(1);c=g!=v;ok=(g==first)&(v==last)
        outcomes[k]=ok&flip
        out['leaders'][k]=dict(start=int(sum(g==first)),end=int(sum(v==last)),exact=int(sum(ok&flip)),detect=int(sum(c&flip)),fp=int(sum(c&~flip)),FPR=float(c[~flip].mean()),third=int(sum(ok&flip&(last!=second))),top2=int(sum((g==first)&(np.argsort(h)[:,-2]==second))),calls=np.bincount(g,minlength=11).tolist())
    out['winnerDelta']={k:interval(q.agg(outcomes['joint'].astype(float)-outcomes[k]),q.agg(flip),.05/3)for k in ['mean','name']}
    gold=np.array([o['gold']for o in r])
    for tag in ['all','old','unused37','rest']:
        m=np.array([tag=='all'or (tag=='rest'and o['origin']not in ['old','unused37'])or o['origin']==tag for o in r])
        p=Panel([o for o,g in zip(r,m)if g])
        out['groups'][tag]=dict(n=int(m.sum()),species=len(set(p.ids)),families=len(p.ff),known=int(sum((gold==first)&m)),flip=int(sum(m&flip)),third=int(sum(m&flip&(last!=second))),gain=p.gain(ee['second'][m],ee['independent'][m]),exact=int(sum(outcomes['joint']&m)))
    def boundary(x):return x[a,first]-x[a,last]
    out['flipMedian']={k:float(np.median(abs(boundary(x)[flip])))for k,x in dict(initial=y,final=z,change=delta,startErr=b['joint']-y,deltaErr=e['second']-delta).items()}
    out['winners']=np.bincount(first,minlength=11).tolist()
    out['examples']=[dict(index=ts[i],name=r[i]['name'],start=int(first[i]),end=int(last[i]),gold=int(gold[i]),scores=[center(x[i]).tolist()for x in (y,z,b['joint'],b['joint']+e['second'],y+e['second'])])for i in np.where(flip)[0]]
    write(s.out/'summary.json',out)
if __name__=='__main__':launch(run)
