"""Do natural responses forecast intervention sensitivity on held-out families?"""
from p4565_atlas import *
def length(q):return q['pos'][5]-q['pos'][4]+1
def tri(q):
    s=' '+q['label'].lower()+' '
    return set(s[i:i+3]for i in range(len(s)-2))
def distance(a,b):
    x=tri(a);y=tri(b)
    return 1-len(x&y)/len(x|y)
def stats(X):
    # Within-focus pair contrasts; log energy and cosine. One vector per species, fixed name order.
    x=X.reshape(334,2,2,-1).astype('f8')
    a,b=x[:,:,0],x[:,:,1]
    aa=np.linalg.norm(a,axis=2);bb=np.linalg.norm(b,axis=2)
    co=(a*b).sum(2)/(aa*bb).clip(1e-15)
    return np.stack([np.log1p((aa+bb)/2),1-co,np.log1p(np.linalg.norm(a-b,axis=2))],2).reshape(334,-1)
def paths():
    pp=D/'predict';pp.mkdir()
    plan=dict(scope='Offline exploratory P4563, taxon and alternative, all species, one average per owner. Historical panels not blind.',source=BASE,fold=KERNEL,
        response='BC = log1p mean squared centered 11-way change after bcTail intervention. dose = mean per eligible row log1p displacement of B0 candidate minus same statistic for active control. No label gate, exclude zero dose or >3% mismatch on dose only, require all four eligible.',
        predictors='Length, token overlap, positions, spelling and deterministic character trigram indicators. Add static average input embedding by name. Then natural-only B0,7,12,19 features from route and z. Ridge of standardized feature blocks with normalized linear kernels, fixed penalty 0.1. Five P4560 family folds. Same cases for each target. No answer or intervention in predictors.',
        test='Relative MSE improvement over length+spelling+embedding. Resample whole families over out-of-fold losses, 4000 draws, conditional on fits. Require route+z through 19 improvement point >=5%, 95% lower>0 over both static controls for each task to promote, also require positive over each in >=4/5 folds. Other depths descriptive. No tuning.',
        code={x.name:sha(x) for x in [Path(__file__),Path(__file__).with_name('p4565_base.py'),Path(__file__).with_name('p4565_atlas.py')]},start=clock())
    save(pp/'plan.json',plan)
    check(OLD/'final.json',BASE)
    for tag in ['capture','view','window','dose','audit']:
        check(OLD/tag/'local/index.json',jsonread(OLD/'final.json')['success'][tag])
    check(P/'p4560/kernel/local/field.npz',KERNEL);check(P/'p4559/roster/local/bank.json',ROSTER)
    cat,k,subjects=materials()
    r=cat['rows'][:1336];fold=k['fold'];family=np.array([x['family']for x in subjects])
    need(all(len(set(fold[family==f]))==1 for f in set(family)),'fold')
    def diff(score):
        d=score[:1336,:,:11].astype(float)-score[:1336,:1,:11]
        return ((d-d.mean(-1,keepdims=True))**2).sum(-1)
    bc=diff(np.load(OLD/'window/local/field.npz')['score'])
    need(jsonread(OLD/'window/offline_plan.json')['design']['arms'][4]=='bcTail','arm')
    dose=diff(np.load(OLD/'dose/local/field.npz')['score'])
    targets={'BC':np.log1p(bc[:,4].reshape(-1,4).mean(1)),'dose':(np.log1p(dose[:,1])-np.log1p(dose[:,2])).reshape(-1,4).mean(1)}
    ok=np.array([x['err']is not None and x['err']<=.03 for x in r]).reshape(-1,4).all(1)
    def ids(q):return set(q['ids'][q['pos'][4]:q['pos'][5]+1])
    lexical=[]
    for i in range(0,len(r),4):
        a,b=r[i],r[i+2]
        lexical.append([length(a),length(b),a['pos'][7],b['pos'][7],len(a['label']),len(b['label']),distance(a,b),len(ids(a)&ids(b)),len(ids(a)|ids(b))])
    X=np.array(lexical,dtype=float)
    vocab=sorted(set().union(*map(tri,r)))
    chars=np.array([[x in cues for x in vocab]for cues in map(tri,r[::2])],float).reshape(334,-1)
    E=np.load(OLD/'capture/local/embedding.npy').astype(float)[:1336:2]
    E=(E/np.linalg.norm(E,axis=1,keepdims=True)).reshape(334,-1)
    rawheads=np.load(OLD/'view/local/route.npy',mmap_mode='r')[:1336]
    blocks={'form':[X,chars],'embedding':[X,chars,E]}
    route=[];gate=[]
    for b in [0,7,12,19]:
        Z=raw('z'+str(b))[:1336]
        for p in [0,1]:
            h=rawheads[:,b,p]
            for m in range(3):route.append(stats(h[:,:,m]))
            gate.append(stats(Z[:,p]))
        if b==0:
            for heads in [[14,10],[18,12]]:
                route.append(stats(rawheads[:,0,0,heads,:].reshape(1336,-1)))
        blocks['through'+str(b)]=[X,chars,E,np.column_stack(route),np.column_stack(gate)]
        print(clock(),'natural features',b,flush=True)
    blocks['route']=[X,chars,E,np.column_stack(route)]
    blocks['gate']=[X,chars,E,np.column_stack(gate)]
    output=[];result={}
    for name,y in targets.items():
        valid=ok if name=='dose'else np.ones(334,bool)
        pred={key:np.full(334,np.nan)for key in ['mean',*blocks]}
        for f in range(5):
            it=np.flatnonzero(valid&(fold!=f));iv=np.flatnonzero(valid&(fold==f))
            mean=y[it].mean();pred['mean'][iv]=mean
            gram={}
            for method,terms in blocks.items():
                for arr in terms:
                    if id(arr) in gram:continue
                    z=arr-arr[it].mean(0)
                    if arr is not chars and arr is not E:z/=np.maximum(z[it].std(0),1e-7)
                    gram[id(arr)]=z@z.T/max((z[it]**2).sum(1).mean(),1e-9)
                K=sum(gram[id(arr)]for arr in terms)/len(terms)
                coef=np.linalg.solve(K[np.ix_(it,it)]+.1*np.eye(len(it)),y[it]-mean)
                pred[method][iv]=mean+K[np.ix_(iv,it)]@coef
        n=valid.sum();labels,u=np.unique(family[valid],return_inverse=True)
        w=np.random.default_rng(4565).multinomial(len(labels),np.ones(len(labels))/len(labels),4000)
        losses={key:(est[valid]-y[valid])**2 for key,est in pred.items()}
        result[name]=dict(n=int(n),families=len(labels),scores={})
        for method,loss in losses.items():
            need(np.isfinite(loss).all(),method)
            item=dict(mse=loss.mean(),versus={})
            for key in ['mean','form','embedding']:
                ref=losses[key]
                ratio=1-(w@np.bincount(u,weights=loss))/(w@np.bincount(u,weights=ref))
                lo,hi=np.quantile(ratio,[.025,.975])
                foldwin=sum(loss[fold[valid]==f].sum()<ref[fold[valid]==f].sum()for f in range(5))
                item['versus'][key]=[1-loss.mean()/ref.mean(),lo,hi,int(foldwin)]
            result[name]['scores'][method]=item
        for i in np.flatnonzero(valid):
            output.append(dict(target=name,code=subjects[i]['code'],family=family[i],fold=fold[i],truth=y[i],**{m:p[i]for m,p in pred.items()}))
    save(pp/'scores.json',result)
    with (pp/'held.csv').open('x',encoding='utf8',newline='')as fp:
        writer=csv.DictWriter(fp,list(output[0]));writer.writeheader();writer.writerows(output)
    save(pp/'index.json',dict(state='completed',end=clock(),files={p.name:sha(p)for p in pp.iterdir()}))
    for key in result:print(key,result[key]['scores']['through19'])
if __name__=='__main__':
    check_write(D,64*2**20);paths()
