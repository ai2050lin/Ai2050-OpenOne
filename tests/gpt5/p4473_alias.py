"""Same-color alias alignment, lexical controls throughout. Archived fields only."""
import itertools,networkx as nx
import p4473_keys as k
from p4473_keys import (p,m,n,need,read,save,BASE,src,execute,file_sha,digest,make,lines,np,LS,floats,threadpool_limits,
     identities,interval,groups,natural)
from p4467_shared import logger
ROOT=BASE/'alias';D=ROOT/'local';PF=ROOT/'preflight.json'
REF='b4b850cc6996b4218f587e28aa43a2d9cdfc5fe1365869ec27f5c1d32a716107'
LEVELS=[0,5,12,25,33,34,40]
RULE=('After P4473 key screen. Reuse natural fields of held alias cases with no shared name tokens. '
 'New same-color four-way match, not taxonomy training. Maximum cardinality disjoint taxon dyads with '
 'same order, frame, gold and name types. No common-scientific shared name token in either true or false '
 'edge. Prefer same genus, family, then matched length. Measure assignment score s(A,a)+s(B,b)-s(A,b)-s(B,a) '
 'and success strictly >0. Dense cosine after subtracting fitFamily centroid estimated separately per name '
 'type at original last prompt or name end, plus embedding average, P4473 S64 overlap and B34 final '
 'native product vector, scalar 9998 negative absolute distance, top64 standardized absolute centered '
 'product overlap and 512 sensitivity. No answer as feature. Lower/upper via dyad 4000 bootstrap seed4473. '
 'Frozen hypotheses: hs33 final vs embedding-average and B34 64 vs S64. Each needs >=20 dyads, '
 '>=.70 raw success, >=.10 excess vs reference, lower95 >0; ties fail; other layers descriptive. '
 'Report all-candidate top1 among >=4 same-color matched candidates separately. Same family and length '
 'limits remain. 900s CPU 2GiB disk. Not new blind data, not functional test.')
def design():
    q=k.data();s=dict(keys=REF,nx=nx.__version__,levels=LEVELS)
    return make(__file__,'alias','P4473 同色两物四名称的跨词形辨认与 B34 乘积',
         '相同颜色下不同名称的配对能在中晚层辨认。','让两种植物的两种名称两两比较，排除跨名称共享词元。',RULE,q,s,
         ['p4473_keys.py','p4473_material.py'],False,LEVELS,'Saved name end, query end, B34 all products.')
def prior():
    need(file_sha(k.D/'index.json')==REF and read(k.D/'index.json')['files']==src.inventory(k.D),'keys')
    k.prior()
def matrix(rows):
    a,own,_=identities(rows)
    clean=np.where(groups(rows)['clean'])[0]
    def valid(i,j):
        x,y=rows[i],rows[j]
        return (all(x[key]==y[key] for key in ['order','form','gold','name']) and
                p.toks(rows[own[i]]).isdisjoint(p.toks(y)) and p.toks(rows[own[j]]).isdisjoint(p.toks(x)))
    graph=nx.Graph();options={int(i):[int(i)] for i in clean}
    for i,j in itertools.combinations(clean.tolist(),2):
        if not valid(i,j):continue
        options[i].append(j);options[j].append(i)
        x,y=rows[i],rows[j]
        distance=sum(abs(len(rows[u]['ids'])-len(rows[v]['ids'])) for u,v in [(i,j),(own[i],own[j])])
        w=100000*(x['genus']==y['genus'])+1000*(x['family']==y['family'])-distance
        graph.add_edge(i,j,weight=w)
    pairs=sorted(sorted([i,j]) for i,j in nx.max_weight_matching(graph,maxcardinality=True))
    return pairs,options
def saved(rows):
    fields=[]
    for d,sha in zip(p.PARENTS,p.HASH):
        ix=read(d/'index.json')
        need(file_sha(d/'index.json')==sha and ix['files']['main_B34.npz']==file_sha(d/'main_B34.npz'),'product')
        fields.append(np.load(d/'main_B34.npz')['product'])
    return floats(np.stack([fields[v['origin']][v['index']] for v in rows])).astype(float)
@threadpool_limits.wrap(limits=4)
def run(q,s):
    rows=q['cases'];log=logger(D,900);log('start',0,len(LEVELS)+3)
    pairs,opts=matrix(rows)
    save(D/'pairs.json',dict(pairs=pairs,choices={str(i):v for i,v in opts.items()}))
    idx=np.array(sorted(opts));a,owner,_=identities(rows)
    left=owner[idx];right=idx
    fit=np.array([v['subset']=='fitFamily' and v['role'] in ('alias','anchor') for v in rows])
    common=np.array([v['name']=='common' for v in rows])
    values={}
    def dense(label,x):
        X=x.astype(float,copy=True)
        for mask in [common,~common]:
            X[mask]-=X[fit&mask].mean(0)
        X/=np.maximum(1e-12,np.linalg.norm(X,axis=1,keepdims=True))
        values[label]=X[left]@X[right].T
    def gram(ix):
        vals=np.zeros((len(idx),len(idx)))
        for i,u in enumerate(ix[left]):
            vals[i]=np.isin(ix[right],u,kind='table').sum(1)/len(u)
        return vals
    values['early64']=sum(gram(np.load(k.D/f'keys{l}.npz')['S'][:,:64]) for l in LS)/3
    for step,l in enumerate(LEVELS):
        x=natural(rows,l) if l else zero(rows)
        dense('name'+str(l),floats(x[:,0]))
        if l:dense('end'+str(l),floats(x[:,3]))
        log('hs'+str(l),step+1,len(LEVELS)+3)
    z=saved(rows)
    dense('products',z)
    values['unit9998']=-np.abs(z[left,9998,None]-z[right,9998][None])
    mu=z[fit].mean(0);sd=z[fit].std(0);scale=np.hypot(sd,np.median(sd))
    top=np.argsort(-np.abs((z-mu)/scale),axis=1,kind='stable')[:,:512].astype('int32')
    np.save(D/'late_keys.npy',top)
    values['late64']=gram(top[:,:64]);values['late512']=gram(top)
    log('products',len(LEVELS)+1,len(LEVELS)+3)
    E={}
    for d in p.PARENTS:
        fn=d/'embeddings.npz'
        need(read(d/'index.json')['files'][fn.name]==file_sha(fn),'embeddings')
        with np.load(fn) as f:
            for j,v in zip(f['keys'],floats(f['vectors']),strict=True):
                need(j not in E or np.array_equal(E[j],v),'identity')
                E[j]=v
    x=np.stack([np.mean([E[v['ids'][j]] for j in v['spans']['N']],0) for v in rows])
    last=np.stack([E[v['ids'][v['spans']['N'][-1]]] for v in rows])
    need(np.array_equal(last,floats(zero(rows)[:,0])),'static')
    dense('embedding',x)
    np.savez(D/'similarity.npz',**values)
    log('done',len(LEVELS)+3,len(LEVELS)+3)
def zero(rows):
    ar=[]
    for d in p.PARENTS:
        fn=d/'main_hs00.npy'
        need(read(d/'index.json')['files'][fn.name]==file_sha(fn),'hs0')
        ar.append(np.load(fn,mmap_mode='r'))
    return np.stack([ar[v['origin']][v['index']] for v in rows])
def score(q,s,first):
    rows=q['cases'];pairs,opts=matrix(rows)
    need(read(D/'pairs.json')==dict(pairs=pairs,choices={str(i):v for i,v in opts.items()}),'matching')
    mapping={v:i for i,v in enumerate(sorted(opts))}
    stats=[];tab=[];out=dict(pairs=len(pairs),genus=sum(rows[i]['genus']==rows[j]['genus'] for i,j in pairs),
              family=sum(rows[i]['family']==rows[j]['family'] for i,j in pairs))
    need(len(pairs)>0,'any pairs')
    allhit={}
    with np.load(D/'similarity.npz') as data:
        for label in data.files:
            v=data[label]
            diff=[];correct=[]
            for i,j in pairs:
                a,b=mapping[i],mapping[j]
                d=float(v[a,a]+v[b,b]-v[a,b]-v[b,a])
                diff.append(d)
                tab.append(dict(method=label,i=i,j=j,taxon1=rows[i]['taxon'],taxon2=rows[j]['taxon'],contrast=d))
            for i,opts0 in opts.items():
                if len(opts0)<4:continue
                a=mapping[i]
                correct.append(v[a,a]>max(v[a,mapping[j]] for j in opts0 if j!=i))
            allhit[label]=(np.array(diff)>0).astype(float)
            v0=out[label]=dict(method=label,n=len(diff),success=int(sum(allhit[label])),
              tied=diff.count(0.),mean=float(np.mean(diff)),queries=len(correct),top1=int(sum(correct)))
            stats.append(v0)
    for method,base in [('end33','embedding'),('late64','early64')]:
        a=interval(allhit[method]-allhit[base],np.arange(len(pairs)))
        out[method+'_gain']=a
        out[method+'_pass']=bool(len(pairs)>=20 and allhit[method].mean()>=.70 and a[0]>=.10 and a[1]>0)
    return out,tab,stats
if __name__=='__main__':execute(src.arguments(),ROOT,design,run,score,prior,False,2)
