"""Paired, exploratory analysis on historical panels. No test-time fitting to answers."""
from p4563_base import *
from p4561_impact import who
def intervals(group,values):
    ans={}
    units,ii=np.unique(group,return_inverse=True)
    m=len(units);ans['clusters']=m
    if m:
        w=np.random.default_rng(4563).multinomial(m,np.ones(m)/m,4000)
        den=w@np.bincount(ii)
    for key,x in values.items():
        a=np.asarray(x,float)
        ans[key]=float(a.mean()) if m else ''
        lo,hi=np.quantile(w@np.bincount(ii,weights=a)/den,[.025,.975])if m>=5 else ('','')
        ans.update({key+'Lo':lo,key+'Hi':hi})
    return ans
def window():
    names=read(prev61.D/'factor/offline_plan.json')['design']['arms']+read(D/'window/offline_plan.json')['design']['arms'][1:]
    raw=np.concatenate([prev61.field('factor')['score'],field('window')['score'][:,1:]],1)
    z=center(raw[...,:11].astype(float)).reshape(334,2,2,len(names),11)
    a,k,u,v,new,masks=who()
    out=[]
    for metric,mat,items,mask in [('H',z,a,k['good']),('DH',z[u]-z[v],[a[j]for j in u],masks['perfect'])]:
        for meta,i,agg in records(items,mask):
            for form,s in [('both',slice(None)),('taxon',slice(0,1)),('alias',slice(1,2))]:
                X=mat[i,s];F=X[...,0,:];T=F[:,:,::-1];base=sq(T-F).mean((1,2))
                gains={}
                for j,key in enumerate(names):
                    Y=X[...,j,:]
                    gain=base-sq(Y-T).mean((1,2));proj=((Y-F)*(T-F)).sum(-1).mean((1,2));power=sq(Y-F).mean((1,2))
                    require(np.allclose(gain,2*proj-power),'projection')
                    gains[key]=gain
                    out.append(add(dict(**meta,metric=metric,form=form,arm=key),agg,dict(base=base),dict(G=(gain,base),B=(proj,base),C=(power,base))))
                for typ in ['Name','Tail','Both']:
                    for x,y in [('all','ac'),('all','bc'),('all','ab'if typ=='Both'else'first20'),('ac','early'),('bc','mid')]:
                        g=gains[x+typ]-gains[y+typ]
                        row=add(dict(**meta,metric=metric,form=form,arm=x+'-'+y+'_'+typ),agg,dict(base=base),dict(G=(g,base)))
                        out.append(dict(row,B='',BLo='',BHi='',C='',CLo='',CHi=''))
    return out
def panel(r):return r['key'].split('-')[0]+'_'+r['group']
def compare(rows):
    c=field('capture')['score'];f=field('dose');y=f['score'];power=f['power'].astype(float)
    gold=np.array([r['gold'] for r in rows]);F=classify(c[:,0,:11])
    multi=np.array([r['pos'][5]>r['pos'][4]for r in rows])
    require(np.array_equal(multi,power[:,0]>0),'dose supported')
    post=power[:,4:]/np.where(multi,power[:,0],1)[:,None]
    mismatch=np.max(abs(post-1),axis=1)
    ok=multi&(mismatch<=.03)
    owner=np.array([r['family']if r['group']=='flower'else r['obj']for r in rows])
    src=np.array([panel(r)for r in rows]);results=[];effects=[];control=[]
    # Leave the entire object out. Predict the model's choice. No held-out-model inference.
    def cues(r):
        t=' '+r['label'].lower()+' '
        return set(t[j:j+3]for j in range(len(t)-2))
    words=list(map(cues,rows))
    for name in np.unique(src):
        x=src==name;ref=x&(gold>=0);yes=ref&(F==gold);m=x&multi
        results.append(dict(panel=name,n=x.sum(),objects=len(set(r['obj']for r in np.array(rows)[x])),labeled=ref.sum(),correct=yes.sum()if ref.any()else'',multi=m.sum(),matched=(x&ok).sum(),maxEnergyErr=mismatch[m].max()if m.any()else''))
        for key,X,h in [('joint',c,m),('dose',y,x&ok)]:
            ids=classify(X[...,:11]);Y=center(X[...,:11].astype(float))
            for subset,test in [('correct',yes&h),('all',h)]:
                for j in range(2,X.shape[1]):
                    gap=sq(Y[test,1]-Y[test,0]);ctrl=sq(Y[test,j]-Y[test,0])
                    ch=ids[test,1]!=F[test];other=ids[test,j]!=F[test]
                    effects.append(dict(panel=name,mode=key,control='active'if j==2 else'random',scope=subset,n=test.sum(),changed=ch.sum(),changedCtrl=other.sum(),
                        gained=((ids[test,1]==gold[test])&(gold[test]>=0)&(F[test]!=gold[test])).sum()if ref.any()else'',
                        **intervals(owner[test],dict(candidate=gap,ctrl=ctrl,delta=gap-ctrl,changeDiff=ch.astype(int)-other))))
        index=np.flatnonzero(x)
        for i in index:
            r=rows[i]
            def factor(q):return (q['form'],q['order'],q['variant']if q['group']=='flower' else q['part'])
            pool=[j for j in index if rows[j]['obj']!=r['obj']and factor(rows[j])==factor(r) and F[j]>=0]
            if not pool:continue
            def nearest(j):
                q=rows[j]
                return (r['ids'][r['pos'][5]]==q['ids'][q['pos'][5]],len(words[i]&words[j])/len(words[i]|words[j]))
            vote=Counter(F[j]for j in pool).most_common()[0][0]
            control.append(dict(panel=name,key=r['key'],pool=len(pool),actual=F[i],prior=vote,word=F[max(pool,key=nearest)],gold=gold[i]))
    return results,effects,control
def overlap(d,store,rows):
    start=time.monotonic();src=D/'capture/local'
    k=kernel();g=k['good'];w=k['wrong'];ii=np.flatnonzero(g&k['ok']&g[w])
    fam=np.array([rows[4*i]['family']for i in ii])
    pairs=[]
    for a in [0,2]:
        for delta in [0,1]:
            A=4*ii[:,None]+a+np.arange(2)
            B=4*ii[:,None]+(2-a)+(np.arange(2)^delta)
            W=4*w[ii,None]+(2-a)+(np.arange(2)^delta)
            pairs.append(('taxon'if a==0 else'alias','same'if delta==0 else'changed',A,B,W,fam))
    for p in sorted(set(map(panel,rows[1336:]))):
        A=np.array([j for j in range(1336,len(rows),8)if panel(rows[j])==p])[:,None]+[0,4]
        require(all(rows[i]['order']=='NP'and rows[i+2]['order']=='PN'and rows[i]['obj']==rows[i+3]['obj']for i in A.ravel()),'pair')
        pairs.append((p,'NPvsPN',A,A+1,None,np.array([rows[j]['obj']for j in A[:,0]])))
    out=[]
    for l in range(40):
        z=np.load(src/('z'+str(l)+'.npy'),mmap_mode='r')
        x=(z.view(np.uint16).astype(np.uint32)<<16).view(np.float32)
        np.square(x,out=x);s=x.sum(-1,keepdims=True);require((s>0).all()and np.isfinite(s).all(),'z');x/=s
        def share(a,b):return np.minimum(x[a],x[b]).sum(-1,dtype=float).mean(1)
        for p,context,A,B,W,f in pairs:
            t=share(A,B);q=share(A+2,B+2)if W is None else share(A,W)
            if W is None:require(np.allclose(t[:,0],1,atol=2e-6),'future part')
            for pos in [0,1]:
                out.append(dict(layer=l,place=['name','query'][pos],panel=p,context=context,n=len(f),
                    **intervals(f,dict(first=t[:,pos],second=q[:,pos],delta=t[:,pos]-q[:,pos]))))
        del x,z
        if l%4==0 or l==39:
            sec=time.monotonic()-start;text=f'{now()} overlap {l+1}/40 elapsed_s={sec:.1f} ETA_s={sec*(39-l)/(l+1):.1f}'
            print(text,flush=True);check_write(d,40*2**20)
            if store:
                with (d/'output.log').open('a',encoding='utf8')as fp:print(text,file=fp,flush=True)
    return out
def run(d,store):
    rows=read(D/'view/local/atlas.json')['rows']
    result,effects,control=compare(rows)
    report(d,store,dict(behavior=result,effects=effects,controls=control,paths=window(),overlap=overlap(d,store,rows)))
if __name__=='__main__':
    calc(protocol('measure',dict(SPEC,method='See frozen window/dose/capture criteria. Reuse first/second=true/wrong or NP/PN by focus, primary descriptive layer curves. Controls predict model choice by category majority and lexical nearest (last token then character trigrams) outside whole object, exact source/order/form/part or flower focus. 4000 cluster resamples. No new lockbox.'),['measure'],['view','window','dose']),run)
