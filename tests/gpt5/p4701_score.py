from p4701_gain import *
import json
G=len(read(R/'groups.json'))
W=weights(G)
def agg(v):return W@np.asarray(v).reshape(G,-1).sum(1)
def frac(a,b):
    x=agg(a);y=agg(b)
    return ci(x/y) if min(y)>0 else None
def win(v):return v.argmax(-1)
def gap(v):
    w=np.sort(v,-1)
    return w[...,-1]-w[...,-2]
def cases(tag,a):
    rows=read(R/f'{tag}.json')['rows']
    ref=a['cal']
    path=R/f'{tag}_cases.jsonl'
    with path.open('w',encoding='utf8') as f:
        for i,r in enumerate(rows):
            g=i//64;h=i%4
            def col(v):return colors[win(v)]
            e=dict(model=tag,row=i,frame=r['frame'],word=r['word'],text=r['text'],chosen=r['chosen'],
                   isolated=[col(ref[g*5+h]),col(ref[g*5+4])],base=col(a['base'][i]),donors=[dict(row=i^k,winner=col(a['donors'][i,k-1]))for k in [1,2,3]])
            if h<2:
                loc=2*(i//4)+h
                e['arms']={k:col(a[k][loc])for k in ('K','V','KV','neutral','restoreK','restoreV','restoreBoth','layout','role','order','ordinal','relation','cross')}
            f.write(json.dumps(e,ensure_ascii=False)+'\n')
def scores(a,mask):
    rec=a['rec'][mask]
    x=center(a['base'][rec]);t=center(a['base'][rec^4]);d=t-x
    cal=a['cal'].astype(float)
    u=cal[(rec//64)*5+rec%4];v=cal[(rec//64)*5+4]
    picked=((rec//4%4==0)|(rec//4%4==3))
    focal=win(u);anchor=win(v)
    valid=focal!=anchor
    agree=win(x)==np.where(picked,focal,anchor)
    wrong=win(x)==np.where(picked,anchor,focal)
    def gate(test):
        return dict(n=int(test.sum()),hit=int((test&agree).sum()),miss=int((test&wrong).sum()),
             advantage=frac((agree.astype(int)-wrong)*test,test))
    gates={'all':gate(valid),'matched':gate(valid&(abs(gap(u)-gap(v))<=1)),
           'focal':gate(valid&picked),'anchor':gate(valid&~picked)}
    gates['pass']=all(gates[k]['advantage']is not None and gates[k]['advantage'][1]>0 for k in ('focal','anchor'))
    den=agg(sq(d))
    y={k:center(a[k][mask]) for k in a if k not in ('cal','rec','base','donors')}
    p={k:agg(dot(val-x,d))/den for k,val in y.items()}
    R={k:1-agg(sq(val-t))/den for k,val in y.items()}
    z=y['neutral']
    neutral=agg(sq(z-x))
    rescue={k:1-agg(sq(y[k]-x))/neutral for k in ('restoreK','restoreV','restoreBoth')}
    deltas=dict(KminusV=p['K']-p['V'],recoverKminusV=rescue['restoreK']-rescue['restoreV'],
       interaction=p['KV']-p['K']-p['V'],layout=p['layout']-p['role'],
       order=p['ordinal']-p['order'],relation=p['cross']-p['relation'])
    test=win(t)!=win(x)
    hit={k:int((test&(win(val)==win(t))).sum())for k,val in y.items()}
    inc=dict(neutralPower=ci(neutral/den),switches=int(test.sum()),hit=hit,
             p={k:ci(z)for k,z in p.items()},R={k:ci(z)for k,z in R.items()},
             rescue={k:ci(z)for k,z in rescue.items()},delta={k:ci(z)for k,z in deltas.items()})
    diff=inc['delta']['KminusV'];res=inc['delta']['recoverKminusV']
    inc['stronger']='K'if diff[1]>0 and res[1]>0 else ('V'if diff[2]<0 and res[2]<0 else None)
    inc['KVpass']=bool(inc['R']['KV'][0]>=.8 and inc['R']['KV'][1]>0)
    inc['gate']=gates
    inc['n']=len(rec)
    # Secondary test: remove group-wide frame shifts before comparing projections.
    def remove(v):
        b=v.reshape(G,-1,2,11)
        return (b-b.mean((0,2),keepdims=True)).reshape(-1,11)
    dist=remove(d)
    inc['residual']={k:frac(dot(remove(val-x),dist),sq(dist))for k,val in y.items()}
    return inc
def assess(tag):
    folder=R/tag[0]
    for k,v in read(folder/'done.json').items():assert sha(folder/k)==v
    a=dict(np.load(folder/'arms.npz'))
    f=a['rec']//4%16
    st={'all':scores(a,f>=0)}
    for j in range(4):
        st[str(j)]=scores(a,f//4==j)
    tr=np.load(folder/'trace.npz')
    trace={}
    for key in tr.files:
        v=tr[key].astype(float)
        trace[key]=dict(total=frac(v[...,0],v[...,1]),positions=[frac(v[:,:,:,k,0],v[:,:,:,k,1])for k in range(v.shape[3])],
              cells=[frac(v[:,k,...,0],v[:,k,...,1])for k in range(4)])
    write(R/f'{tag}_stats.json',st);write(R/f'{tag}_trace.json',trace)
    cases(tag,a)
    print(tag)
    for key,d in st.items():
        print(key,d['gate']['pass'],d['gate']['all']['n'],d['stronger'],'p K V KV, R KV, rescue K V, controls',
          np.round([d['p'][l][0]for l in ('K','V','KV')]+[d['R']['KV'][0]]+[d['rescue'][l][0]for l in ('restoreK','restoreV')]+[d['delta'][l][0]for l in ('layout','order','relation')],3))
    print('trace',[(k,round(v['total'][0],4)if v['total'] else None)for k,v in trace.items()])
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:assess(tag)
