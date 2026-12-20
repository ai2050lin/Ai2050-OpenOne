"""One scientific name per query. No genus or color supplied to the global ranker."""
from p4519_base import *
def lookfeatures19(q,m,p,h):
    from safetensors import safe_open
    from scipy.sparse import csr_matrix
    a,norm=act18(29)
    pool=[(u,v)for u,v in itertools.permutations(range(40),2)if not {u,v}&{10,14}]
    pair=min(pool,key=lambda uv:sum((norm[list(uv)]-norm[[14,10]])**2))
    heads=a[:,[14,10]].reshape(len(p),-1).astype(float)
    Q=np.load(R18/'local'/'panel.npz')['basisQ']
    feats=dict(heads=heads,head14=a[:,14].astype(float),head10=a[:,10].astype(float),normPair=a[:,list(pair)].reshape(len(p),-1).astype(float),
        oldPair=np.concatenate([act18(28)[0][:,6],act18(30)[0][:,5]],1).astype(float),plane=heads@Q,null=heads-heads@Q@Q.T)
    for root in [DG,OD,RD,D16]:files15(root,['hs27.npy'])
    feats['hs27']=raw17(m,np.array([r['j']for r in p]),27).astype(float)
    seq=[[r['ids'][u]for u in r['spans']['N']]for r in p]
    folder=grid.parent.MDL;key='model.embed_tokens.weight'
    name=read(folder/'model.safetensors.index.json')['weight_map'][key]
    need(file_sha(folder/name)==q['snapshot']['hashes'][name],'embed')
    with safe_open(str(folder/name),framework='pt',device='cpu')as src0:
        weight=src0.get_tensor(key)
        d={u:weight[u].float().numpy()for u in set(itertools.chain.from_iterable(seq))}
    feats['embed']=np.stack([np.mean([d[u]for u in row],axis=0,dtype=float)for row in seq])
    def bag(ls):
        ids={};col=[];row=[]
        for j,items in enumerate(ls):
            for item in items:row.append(j);col.append(ids.setdefault(item,len(ids)))
        return csr_matrix((np.ones(len(row)),(row,col)))
    def grams(s):
        s='.'+s.lower()+'.'
        return [s[i:i+n]for n in [2,3]for i in range(len(s)-n+1)]
    feats['chars']=bag([grams(r['name'])for r in p])
    feats['tokens']=bag(seq)
    return feats,list(pair),norm[list(pair)].tolist(),norm[[14,10]].tolist()
def sets19(m,p,h,te):
    names={(v['name'],v['form']):j for j,v in enumerate(p)}
    ids=np.array(te)
    groups=[('science',ids,h[te,0],0),('common',ids,h[te,1],1)]
    for key in ['syn','vern']:
        alt=[x for x in m['alt']if x['kind']==key and x['j']in te]
        groups.append((key,np.array([x['j']for x in alt]),np.array([[names[x['name'],f]for f in [1,4]]for x in alt]),int(key=='vern')))
    return groups
def ratings19(indices,m,vals):
    groups=defaultdict(list)
    for j,v in enumerate(indices):groups[int(v)].append(j)
    ys=defaultdict(list)
    for j,rows in groups.items():ys[group16(m,j)].append(vals[rows].mean(0))
    a=np.stack([np.mean(ls,0)for ls in ys.values()]);fam=[k[0]for k in ys]
    if len(set(fam))<2:return a.mean(0,keepdims=True),len(groups),len(ys),len(set(fam))
    w=draw14(fam)
    return (w@a)/w.sum(1)[:,None],len(groups),len(ys),len(set(fam))
def lookup19(q,log):
    m,p,h,tr,te=addresses19()
    feats,pair,n1,n0=lookfeatures19(q,m,p,h)
    log('features',1,5)
    names=list(feats)+['headsCSLS','normPairCSLS','embedCSLS','hs27CSLS']
    rows=[];summary=[];con={};lookup={j:i for i,j in enumerate(te)}
    def unit(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-30)
    for num,(group,ix,s,side) in enumerate(sets19(m,p,h,te)):
        target=h[te,1-side];correct=np.array([lookup[v]for v in ix])
        need(all(len(set(v['name']for v in [p[j]for j in target[:,d]]))==len(te)for d in [0,1]),'collision')
        same=np.array([m['a'][u]['genus']for u in te])
        local=(same[correct,None]==same[None,:])
        data=np.empty((len(ix),len(names),2,2))
        exact=np.empty((len(ix),len(names),2),int)
        for d in [0,1]:
            sims={}
            for tag,x in feats.items():
                i=h[tr,side,d];j=h[tr,1-side,1-d]
                u=s[:,d];v=target[:,1-d]
                if tag in ['chars','tokens']:
                    left=x[u];right=x[v]
                    sims[tag]=(left@right.T).toarray()/np.sqrt(left.multiply(left).sum(1).A*right.multiply(right).sum(1).A.T)
                else:
                    a=x[i].mean(0);b=x[j].mean(0)
                    left=unit(x[u]-a);right=unit(x[v]-b)
                    sim=left@right.T;sims[tag]=sim
                    if tag+'CSLS'in names:
                        dev=unit(x[i]-a)@right.T
                        sims[tag+'CSLS']=2*sim-np.partition(dev,-10,axis=0)[-10:].mean(0)
            for r,tag in enumerate(names):
                sim=sims[tag]
                exact[:,r,d]=sim.argmax(1)
                for c,sim1 in enumerate([sim,np.where(local,sim,-np.inf)]):
                    best=sim1.max(1);true=sim1[np.arange(len(ix)),correct]
                    data[:,r,c,d]=(best==true)/(sim1==best[:,None]).sum(1)
        for i,j in enumerate(ix):
            for r,tag in enumerate(names):
                picks=target[exact[i,r],[1,0]]
                rows.append(dict(group=group,taxon=m['a'][j]['taxon'],family=m['a'][j]['family'],genus=m['a'][j]['genus'],
                    name=p[s[i,0]]['name'],answer=p[target[correct[i],0]]['name'],method=tag,
                    NP=data[i,r,0,0],PN=data[i,r,0,1],genusNP=data[i,r,1,0],genusPN=data[i,r,1,1],
                    pickNP=p[picks[0]]['name'],pickPN=p[picks[1]]['name']))
        for c,gallery in enumerate(['global','genus']):
            scores=data[:,:,c,:].mean(-1)
            full=np.column_stack([scores,np.full(len(ix),1/len(te))if not c else 1/local.sum(1)])
            r,n,ng,nf=ratings19(ix,m,full)
            for k,tag in enumerate(names+['random']):
                v0=r[:,k]
                def stat(a):return ci17(a) if len(a)>1 else [float(a[0]),None,None]
                v,lo,hi=stat(v0);gain,lx,hx=stat(r[:,0]-v0)
                record=dict(group=group,gallery=gallery,method=tag,prompts=len(ix),species=n,genera=ng,families=nf,
                     top=v,lo=lo,hi=hi,headsMinus=gain,diffLo=lx,diffHi=hx)
                summary.append(record)
                if group=='science' and c and tag=='heads':need(abs(v-book(R18)['gallery']['heads'][0])<1e-12,'old result')
            if not c:con[group]={tag:float(r[0,j])for j,tag in enumerate(names+['random'])}
        log(group,num+2,5)
    return dict(globalScores=con,normPair=pair,control=n1,focus=n0),rows,summary
if __name__=='__main__':
    stage19(L19,lookup19,dict(common=SPEC19,supplement='Both source and target centered on same-layout, same-register discovery means. Raw cosine for untuned token counts and lower-case character 2/3 grams. Norm pair closest two O norms excluding 10,14. Extra CSLS removes each candidate mean similarity to 10 closest discovery sources only; omitted query term constant for rank. No thresholds or fitting on evaluation. Synonyms use scientific calibration and common candidates, vernacular reverse. Top-1 ties split. Per-direction first picks stored only for inspection.'))
