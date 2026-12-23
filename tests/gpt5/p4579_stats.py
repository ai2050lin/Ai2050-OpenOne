"""Paired family-cluster statistics from raw, centered color scores."""
from p4579_base import *
import csv
def summarize(x,ids):
    y=center11(x)
    terms={}; counts={}
    rows=(ids[:,None]*4+np.arange(4)).ravel()
    def add(key,a,b):
        need(key not in terms and a.shape==b.shape==(2320,),key)
        terms[key]=(a,b)
    d=mse(y[:,0,0]-y[:,2,0])
    for j,key in enumerate(groups):
        p=key+'.'
        base=y[:,j,0];target=y[:,2-(j//2)*2,0]
        move=y[:,j]-base[:,None]
        total=target-base
        err=mse(y[:,j]-target[:,None])
        g=d[:,None]-err
        # j odd already includes A. d is always full F-E, also for the odd rows.
        def count(label,r):
            w=r[rows].argmax(-1)
            counts[p+label]=dict(hit=int((w==gold[rows//4]).sum()),changed=int((w!=base[rows].argmax(-1)).sum()),
                target=int((w==target[rows].argmax(-1)).sum()),tie=int(((r[rows]==r[rows].max(-1,keepdims=True)).sum(-1)>1).sum()))
        for u,lab in enumerate(arms):
            add(p+lab,g[:,u],d)
            add(p+lab+'.delta',g[:,u]-g[:,0],d)
            add(p+lab+'.proj',(move[:,u]*total).mean(-1),d)
            add(p+lab+'.power',mse(move[:,u]),d)
            count(lab,x[:,j,u])
        for a,b in [(4,2),(4,1),(4,8),(6,4),(7,6),(7,3),(7,5),(6,2)]:
            add(p+arms[a]+'-'+arms[b],g[:,a]-g[:,b],d)
        # joint prediction using measured subarms within the same history
        t=move[:,7];power=mse(t)
        first=move[:,[1,2,4]].sum(1)
        second=move[:,[3,5,6]].sum(1)-first
        for label,z in [(arms[i],move[:,i])for i in range(1,7)]+[('sum',first),('second',second)]:
            add(p+'pred.'+label,power-mse(t-z),power)
        add(p+'KVsum',mse(move[:,6])-mse(move[:,6]-move[:,2]-move[:,4]),mse(move[:,6]))
        # Only A is varied, current B name K/V and later C held constant.
        hist=y[:,j^1,0]-base;den=mse(hist)
        vals=y[:,4+j//2,4*(j%2):4*(j%2)+4]-base[:,None]
        gains=den[:,None]-mse(vals-hist[:,None])
        for i,lab in enumerate(branches):
            add(p+lab,gains[:,i],den)
            add(p+lab+'.proj',(vals[:,i]*hist).mean(-1),den)
            add(p+lab+'.power',mse(vals[:,i]),den)
            count(lab,x[:,4+j//2,4*(j%2)+i])
        for u in [1,2]:
            add(p+'both-'+branches[u],gains[:,3]-gains[:,u],den)
        add(p+'GUadd',mse(vals[:,3])-mse(vals[:,3]-vals[:,1]-vals[:,2]),mse(vals[:,3]))
        if j%2==0:
            block=y[:,4+j//2,8]
            add(p+'block',d-mse(block-target),d)
            count('block',x[:,4+j//2,8])
            for i,lab in enumerate(arms[1:],1):
                coupled=y[:,j+1,i]-y[:,j+1,0]
                diff=coupled-move[:,i]
                add(p+'history.'+lab+'.R',mse(coupled)-mse(diff),mse(coupled))
                add(p+'history.'+lab+'.power',mse(diff),d)
                add(p+'history.'+lab+'.deltaG',mse(y[:,j+1,0]-target)-mse(y[:,j+1,i]-target)-g[:,i],d)
                add(p+'history.'+lab+'.ab',mse(y[:,j+1,i]-base)-mse(diff),mse(y[:,j+1,i]-base))
    num,den=np.array(list(terms.values())).transpose(1,2,0).reshape(2,N,4,-1).sum(2)
    v=boot(num,ids)/boot(den,ids).clip(min=1.e-18)
    tab=dict(zip(terms,v.T))
    for g in groups:
        for k,s in [('sum',[1,2,4]),('second',[3,5,6])]:
            p=g+'.pred.'
            tab[p+k+'.adv']=tab[p+k]-np.max([tab[p+arms[j]]for j in s],axis=0)
    return dict(n=len(rows),count=counts,m=dict(zip(tab,ci(np.stack(list(tab.values()),1)))))

def features(v):
    # For each of 8 variables, energy of A change relative to squared native activity.
    r=v[...,1:16:2]/v[...,0:16:2].clip(min=1.e-24)
    scale=v[...,21:22].clip(min=1.e-24)
    return np.concatenate([np.sqrt(r),v[...,16:18],(v[...,18:20]+v[...,20:21])/scale,v[...,22:23]],-1)
def dynamics(f):
    data=[]
    for l in range(26,32):
        v=np.load(Z/f'dynamics_{f}_{l}.npy').astype('f8')
        need(v.shape==(2320,2,7,23)and np.isfinite(v).all(),'shape')
        need(np.allclose(v[...,18]+v[...,19]+2*v[...,20],v[...,21],rtol=1.e-5,atol=1.e-16),'product')
        data.append(v)
    fields=np.stack(data,2)
    summary=fields.mean(0)
    result=dict(cols=FEATURE+['mass0','mass1','gateShare','upShare','sign'],positions=features(summary).tolist())
    avg=fields.reshape(N,4,2,6,7,23).mean((1,4))
    for label,ids in splits.items():
        w=boot(avg,ids).reshape(-1,2,6,23)
        feature=features(w)
        delta=w[...,17]-w[...,16]
        result[label]=dict(layers=ci(feature),massDelta=ci(delta),pooled=ci(features(w.mean(2))))
    return result
def report(f):
    s=scores79(f)
    for j in range(4):
        old=np.load(D/f'score_{f}.npy')
        need(np.array_equal(s[:,j,0],old[:,j//2*2,j%2])and np.array_equal(s[:,j,6],old[:,j//2*2,j%2+2]),'endpoints')
    data={k:summarize(s,i)for k,i in splits.items()}
    with (O/f'items{f}.csv').open('w',encoding='utf-8-sig',newline='')as o:
        w=csv.writer(o)
        w.writerow(['id','form','focus','name','gold']+[j+'_'+lab for j in groups for lab in arms]+
          [j+'_'+a for j in ['E','F']for a in branches+['A_'+k for k in branches]+['block']])
        for i,row in enumerate(s):
            a=plants[i//4];form=i//2%2
            w.writerow([a['id'],form,i%2,a['names'][form],a['gold'],*row.argmax(-1).flatten()])
    save(O/f'results{f}.json',dict(scores=data,trajectory=dynamics(f),code=sha(Path(__file__)),raw=sha(Z/f'score_{f}.npy')))
    print(clock(),f,[(k,round(v[0],4))for k,v in data['all']['m'].items()if k.count('.')==1 and '-' not in k])
if __name__=='__main__':
    with threadpool_limits(limits=4):report(int(sys.argv[-1]))
