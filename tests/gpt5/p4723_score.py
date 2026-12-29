"""Across-genus bootstrap, paired signed projections and candidate margins."""
from p4723_predict import *
pairs=read(R/'pairs.json')
m=sum(v['role']=='test' for v in pairs)
F=['colon','is']
T=['flower','leaf','order','season']
W=np.random.default_rng(4723).multinomial(m,np.ones(m)/m,20000).astype(float)
oo=np.triu_indices(4,1)
def interval(y,ymat,n=1):
    a,b=np.quantile(ymat,[.025/n,1-.025/n],axis=0)
    return np.stack([y,a,b],-1).tolist()
def ci(d,n=1):return interval(np.mean(d,0),W@d/m,n)
def depths(d,D):
    data={}
    for key,v in zip(['z','att','hs','gate','up','mlp'],[d['z'],d['att'],d['hs'],*d['gate_up_mlp'].transpose(1,0,2,3,4,5)]):
        x=v[...,oo[0],oo[1]].mean(-1).astype(float) # block genus format
        avg=x.mean(1)
        delta=x[[-5,-3,-1]]-x[-4]
        eq=ci(delta.transpose(1,2,0).reshape(m,-1),18)
        stats=np.array(eq).reshape(2,3,3)
        data[key]=dict(avg=avg.tolist(),minimum=avg.argmin(0).tolist(),contrast=stats.tolist(),
            exact=[bool((avg[:,i].argmin()==D-4)and (stats[i,:,1]>0).all() and np.sum(avg[:,i]==avg[-4,i])==1) for i in range(2)],
            delta_format=ci(delta[-1,:,1]-delta[-1,:,0]))
    return data
def vec(v):
    # [conditions,m,side,format,question,answer] -> list of within-pair centered vectors by question
    return [centered(v[:,:,0,:,:,lo:hi][:,:,:,i]-v[:,:,1,:,:,lo:hi][:,:,:,i]) for i,(lo,hi) in enumerate(ranges)]
def effects(v):
    # terminal projection and relative energy each macro-average over 8 cells
    result={};batch=[]
    for y in vec(v):
        base=y[7];den=(base**2).sum((0,-1)).clip(1e-14)
        zn=lambda a:((a*base).sum((0,-1))/den)
        en=lambda a:((a*a).sum((0,-1))/den)
        # controlled A, post-activation gate, Up, whole product, total A, mediated increment
        opts=[base-y[3],base-y[5],base-y[6],base-y[9],base-y[8],y[3]-y[8],base-y[10],base-y[5]-y[6]+y[4],base-y[9]-y[3]+y[10]]
        batch.append([[zn(a),en(a),np.sqrt((a*a).mean((0,-1)))]for a in opts])
    x=np.array(batch)
    for j,name in enumerate(['attention_direct','gate','up','product','attention_recompute','mediated','joint','gate_up_interaction','attention_product_interaction']):
        a=x[:,j]
        result[name]=dict(projection=float(a[:,0].mean()),energy=float(a[:,1].mean()),per_task=a.tolist())
    return result
def gains(v):
    squares=[];oracle=[];deltas=[]
    for b,y in enumerate(vec(v)):
        for a in range(4):
            if a==b:continue
            i=1+a*8
            squares.append(((y[i:i+8]-y[:1])**2).sum(-1))
            x=y[i+1]-y[i];d=y[0]-y[i]
            oracle.append(np.clip((x*d).sum(-1)/np.maximum(1e-15,(x*x).sum(-1)),0,1))
            deltas.append(((x*x).sum(-1),(x*d).sum(-1),(d*d).sum(-1)))
    sq=np.stack(squares)
    def agg(w):
        mat=(w@sq.transpose(2,0,1,3).reshape(m,-1)).reshape(-1,12,8,2)
        return 1-mat/np.maximum(mat[:,:,0:1],1e-16)
    pt=agg(np.ones((1,m)))[0]
    avg=pt.mean((0,2))
    boot=agg(W).mean((1,3))
    comp=lambda x:np.stack([x[...,6],x[...,6]-x[...,3],x[...,6]-x[...,2]],-1)
    crit=interval(comp(avg),comp(boot),9)
    data=dict(mean=avg.tolist(),scores=pt.tolist(),by_format=pt.mean(0).tolist(),test=crit,passed=bool(np.all(np.array(crit)[:,1]>0)))
    return data,sq,np.array(oracle),np.array(deltas)
def behavior(tag,raw):
    rows=read(R/f'{tag}.json')['rows']
    key={}
    with (R/tag/'case_results.jsonl').open('w',encoding='utf8')as out:
        for i,r in enumerate(rows):
            a,b=r['i'],r['a'];l,u=ranges[b]
            pred=vocab[l+int(np.argmax(raw[i,l:u]))]
            truth=pairs[a]['pair'][r['j']]['gold'][b] if r['form']in ['name','alias']else []
            idx=(pairs[a]['region']if r['form']=='none'else a,r['form'],r['j'],r['f'],b)
            assert idx not in key
            key[idx]=pred
            out.write(json.dumps(dict(model=tag,row=i,pred=pred,truth=truth,match=pred in truth if truth else None,scores=raw[i].tolist()))+'\n')
    held=[]
    result={}
    for group in ['test','supp']:
        sub=[]
        for b in range(4):
            nums=collections.Counter()
            for i,p in enumerate(pairs):
                if p['role']!=group:continue
                gold=[z['gold'][b]for z in p['pair']]
                flags={}
                for f in ['name','alias','genus','none']:
                    if f=='alias'and not p['dual'] or f=='genus'and group!='test':continue
                    ok=np.array([[key[p['region']if f=='none'else i,f,j if f in ['name','alias']else 0,h,b] in gold[j] for h in [0,1]]for j in [0,1]])
                    nums[f+'_colon']+=int(ok[:,0].sum())
                    nums[f+'_is']+=int(ok[:,1].sum())
                    flags[f]=ok
                nums['known']+=sum(bool(x)for x in gold)
                if not all(gold):continue
                diffval=not bool(set(gold[0])&set(gold[1]))
                prop='diff' if diffval else 'same'
                nums[prop]+=1
                nums[prop+'_stable']+=int(flags['name'].all())
                if diffval and flags['name'].all():held.append([i,b,p['g']])
                if p['dual']:
                    nums[prop+'_dual']+=1
                    nums[prop+'_both']+=int(flags['name'].all()and flags['alias'].all())
            sub.append(dict(nums))
        result[group]=sub
    result['stable']=held
    return result
def evaluate(tag):
    path=R/tag;D=describe(tag)['blocks']
    for f,h in read(path/'done.json').items():assert sha(path/f)==h
    assert sha(path/'forecast.npz')==read(path/'forecast.json')['digest']
    data=np.load(path/'natural.npz')
    res=dict(depth=depths(data,D),behavior=behavior(tag,data['base']))
    for k in (D-4,D-1):res[f'B{k}']=effects(np.load(path/f'ab{k}.npy').astype(float))
    g,sq,oracle,deltas=gains(np.load(path/'gain.npy').astype(float))
    forecast=np.load(path/'forecast.npz')
    g['individual']={}
    for name,values in forecast.items():
        mat=np.broadcast_to(values,(m,2,4,4))
        pr=np.stack([mat[:,:,a,b]for b in range(4)for a in range(4)if a!=b])
        g['individual'][name]=dict(mean=float(pr.mean()),oracle_mse=float(np.square(pr-oracle).mean()),within_sd=float(pr.std(axis=1).mean()))
    res['gain']=g
    np.savez(path/'errors.npz',sq=sq,oracle=oracle,deltas=deltas)
    write(path/'results.json',res)
    z=res['depth']['z']
    print(tag,z['minimum'],z['exact'],np.round(z['contrast'],3),np.round(g['mean'],4),np.round(g['test'],4))
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:evaluate(tag)
