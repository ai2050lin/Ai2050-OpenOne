"""Frozen cross-attribute response score and separate natural behavior audit."""
from p4722_panel import *
import numpy as np,json
pairs=read(R/'pairs.json')
dev=np.array([p['dev']for p in pairs])
dual=np.array([p['dual']for p in pairs])
validset=~dev
test=validset.nonzero()[0]
ids=np.arange(len(pairs))
off=~np.eye(4,dtype=bool)
def center(x):return x-x.mean(-1,keepdims=True)
def diff(x):return x[:,0]-x[:,1]
def count(x):return int(np.sum(x))
def card(a,b):return [int(a),int(b)]
def top(x,k):
    lo,hi=ranges[k];return vocab[lo+int(x[lo:hi].argmax())]
def ci(w):return np.quantile(w,[.05/24,1-.05/24],axis=0)
def judge(tag,base,rows):
    arr=np.full((len(pairs),4,2,2,4),-1,dtype=int)
    by=[];allcases=[]
    for i,r in enumerate(rows):
        j=r['pair'];a=r['side'];f=['latin','alias','genus','blank'].index(r['form']);k=r['k'];h=r['h']
        win=top(base[i],k)
        gold=pairs[j]['pair'][a]['gold'][k] if f<2 else []
        rec=dict(row=i,pair=j,name=r['text'].splitlines()[2],question=k,form=f,frame=h,win=win,gold=gold,correct=bool(win in gold)if gold else None,scores=base[i].tolist())
        allcases.append(rec)
        if f==3:
            for l,b in enumerate(pairs):
                if (b['kind']=='A')==(pairs[j]['kind']=='A'):arr[l,f,:,h,k]=i
        elif f==2:arr[j,f,:,h,k]=i
        else:arr[j,f,a,h,k]=i
    with (R/tag/'case_results.jsonl').open('w',encoding='utf8')as out:
        for v in allcases:out.write(json.dumps(v)+'\n')
    assert (arr[:,[0,2,3]]>=0).all() and (arr[dual,1]>=0).all() and (arr[~dual,1]<0).all()
    correct=np.zeros(arr.shape,bool)
    known=np.zeros((len(pairs),2,4),bool)
    flags=np.zeros((len(pairs),4),int) # 1=same 2=different
    for i,p in enumerate(pairs):
        for k in range(4):
            a,b=[x['gold'][k] for x in p['pair']]
            if a and b:flags[i,k]=1 if a==b else 2 if not set(a)&set(b) else 0
            for side,gold in enumerate([a,b]):
                if not gold:continue
                known[i,side,k]=True
                for f in range(4):
                    for j in range(2):
                        ii=arr[i,f,side,j,k]
                        correct[i,f,side,j,k]=ii>=0 and allcases[ii]['win']in gold
    for k in range(4):
        m=known[:,:,k]&validset[:,None]
        eq=(flags[:,k]==1)&validset
        ne=(flags[:,k]==2)&validset
        stable=correct[:,0,:,:,k].all((1,2))
        both=stable&correct[:,1,:,:,k].all((1,2))
        by.append(dict(known=count(m),full=[count((correct[:,f,:,1,k]&m))for f in [0,2,3]],
                  same=count(eq),distinct=count(ne),distinct_both=count(ne&correct[:,0,:,1,k].all(1)),
                  distinct_stable=count(ne&stable),dual_distinct=count(ne&dual),dual_stable=count(ne&both),
                  dual_same=count(eq&dual),dual_same_stable=count(eq&both)))
    np.savez(R/tag/'behavior.npz',index=arr,known=known,correct=correct,flags=flags)
    return by,flags,correct,known
def margins(z,pair,k):
    lo,hi=ranges[k]
    a,b=[v['gold'][k]for v in pair['pair']]
    def gval(l):return np.logaddexp.reduce(z[..., [vocab.index(w)for w in l]],axis=-1)
    d=gval(a)-gval(b)
    return d[...,0]-d[...,1]
def cross(v,flags,correct,k,folder):
    # v[condition, genus, side, query, answer]
    rng=np.random.default_rng(4722)
    boot=rng.multinomial(len(test),np.ones(len(test))/len(test),size=5000)
    sq=np.empty((7,len(pairs),4,4))
    allr=[];fact=[];winners=[]
    for a,b in itertools.product(range(4),repeat=2):
        lo,hi=ranges[b];ii=1+a*7
        y=v[ii:ii+7,:,:,b];natural=v[0,:,:,b]
        d=center(y[:,:,:,lo:hi]-natural[:,:,lo:hi])
        sq[:,:,a,b]=np.sum((d[:,:,0]-d[:,:,1])**2,axis=-1)
        same=(flags[:,b]==1)&validset;neq=(flags[:,b]==2)&validset
        for g in np.flatnonzero(neq):
            obs=margins(v[[0,ii,ii+1,ii+2,ii+3,ii+4,ii+5,ii+6],g,:,b],pairs[g],b)
            fact.append([g,a,b,*obs.tolist()])
        def damage(g):
            m=[vocab.index(x) for x in pairs[g]['pair'][0]['gold'][b]]
            preds=v[[0,ii,ii+1,ii+2],g,:,b,lo:hi].argmax(-1)+lo
            ok=np.isin(preds,m)
            return np.r_[ok[0].sum(),(ok[0]&~ok[1:]).sum(-1)]
        if same.any():winners.append([a,b,int(same.sum()),*np.sum([damage(g) for g in np.where(same)[0]],0).tolist()])
    def stat(mask):
        t=sq[:,mask].sum(1)
        return 1-t/t[0]
    agg=stat(validset);aliases=stat(validset&dual)
    q=np.einsum('ij,cjkl->cikl',boot,sq[:,test],optimize=True)
    scores=(1-q/q[0])[:,:,off].mean(-1)
    vals=agg[:,off].mean(-1)
    checks=np.stack([scores[1],*(scores[1]-scores[j]for j in [2,5,6])])
    bounds=ci(checks.T).T
    point=np.r_[vals[1],vals[1]-vals[[2,5,6]]]
    np.save(folder/f'square{k}.npy',sq)
    for name,cols,values in [('fact','pair,source,target,natural,ko,rescue,reverse,alias,wrong,random,shuffle',fact),('protect','source,target,equal_pairs,original_correct,ko_lost,rescue_lost,reverse_lost',winners)]:
        with (folder/f'{name}{k}.csv').open('w',newline='')as f:
            c=csv.writer(f);c.writerow(cols.split(','));c.writerows(values)
    # Alias effects depend on target only; group selection varies across source.
    alt=validset & dual & (flags[:,0]==1)
    altstats={}
    if alt.any():
        for b in range(4):
            def advantage(ix):
                return float((sq[4,ix,:,b]-sq[3,ix,:,b]).mean())
            delta=sq[4,alt,:,b].mean(1)-sq[3,alt,:,b].mean(1)
            altstats[str(b)]=[len(delta),float(delta.mean()),*np.quantile(rng.choice(delta,(5000,len(delta))).mean(1),[.025,.975]).tolist()]
    active=[]
    for u in [1,8,15,22,29,30]:
        vals2=[]
        for b,(lo,hi) in enumerate(ranges):
            delta=center(v[u,test,:,b,lo:hi]-v[0,test,:,b,lo:hi])
            vals2.append(float(np.sqrt(np.mean(diff(delta)**2))))
        active.append(vals2)
    return dict(recovery=agg.tolist(),rescue_means=vals.tolist(),alias=aliases.tolist(),alias_same_flower=altstats,
                ko_rms=active,gate=np.c_[point,bounds].tolist(),passed=bool(np.all(bounds[:,0]>0)),diagonal=float(np.max(abs(agg[1].diagonal()-1))))
def evaluate(tag):
    folder=R/tag
    for f,h in read(folder/'done.json').items():assert sha(folder/f)==h
    s=np.load(folder/'test.npz');rows=read(R/(tag+'.json'))['rows']
    behavior,flags,correct,known=judge(tag,s['base'],rows)
    result=dict(behavior=behavior)
    for f in s.files:
        if not f.startswith('scores'):continue
        k=int(f[6:]);v=s[f].astype('float64')
        assert np.isfinite(v).all()
        result[str(k)]=cross(v,flags,correct,k,folder)
        assert result[str(k)]['diagonal']<.005
        print(tag,k,'gate',np.round(result[str(k)]['gate'],4).tolist(),flush=True)
    write(folder/'summary.json',result)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:evaluate(tag)
