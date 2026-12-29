"""Leave one directed donor out at the destination. No use of target effect while fitting gain."""
from p4701_panel import *
def sq(x):return (x*x).sum(-1)
def dot(x,y):return (x*y).sum(-1)
def weights(n):return np.vstack([np.ones(n),np.random.default_rng(4701).multinomial(n,np.ones(n)/n,size=4000)])
def ci(v):return [float(v[0]),*np.quantile(v[1:],[.025,.975]).tolist()]
def gain(x,y,ref,log):
    # shape [group, frame, recipient, donor offset, color]. Parameter from the two OTHER donor offsets.
    n=x.shape[0];w=weights(n)
    def agg(v):return w@v.reshape(n,-1).sum(1)
    def two(v):return np.stack([v[...,[j for j in range(3) if j!=k]].sum(-1) for k in range(3)],-1)
    def others(v):
        # One scalar by source role, relation and order across all other groups.
        sums=v.sum((2,3),keepdims=True)
        return sums.sum(0,keepdims=True)-sums
    num=dot(x,y);den=sq(x)
    g=two(num)/np.maximum(two(den),1e-15)
    pool=others(num)/np.maximum(others(den),1e-15)
    z=x*g[...,None];b=x*pool[...,None]
    errors={'zero':sq(y),'identity':sq(x-y),'pool':sq(b-y),'two':sq(z-y)}
    energy=agg(errors['zero'])
    result={}
    a,c=np.triu_indices(11,1)
    for k,p in [('pool',b),('two',z),('identity',x)]:
        ratio=agg(errors[k])/energy
        signed=(p[...,a]-p[...,c])*(y[...,a]-y[...,c])
        result[k]=dict(R=ci(1-ratio),normMAE=float(np.abs(np.sqrt(sq(y))-np.sqrt(sq(p))).mean()),
           sign=float((signed>0).mean()),rmse=float(np.sqrt(errors[k].mean()/11)))
    result['advantage']={k:ci(agg(e-errors['two'])/energy)for k,e in errors.items()if k!='two'}
    result['pass']=bool(result['two']['R'][0]>=.8 and all(v[1]>0 for v in result['advantage'].values()))
    result['g']=np.quantile(g,[.1,.5,.9]).tolist()
    result['energyRatio']=float(sq(y).sum()/den.sum())
    result['oracleR']=float((np.square(num)/np.maximum(den,1e-15)).sum()/sq(y).sum())
    result['negativeFraction']=float((g<0).mean())
    log[ref+'_g']=g;log[ref+'_pool']=pool;log[ref+'_pred']=z
    return result
def evaluate(tag,oldset=False):
    log={}
    if oldset:
        d=np.load(old00/f'{tag}_matrix.npz')['observed']
        i=np.arange(4)
        j=i[:,None]^np.arange(1,4)
        effect=d[:,:,i[:,None],j]-d[:,:,i,i][:,:,:,None,:]
        src=np.array([0,1,6,7]);changes={'wording':1,'focus':2,'same':6}
    else:
        a=np.load(R/tag[0]/'arms.npz')
        effect=(a['donors'].astype(float)-a['base'][:,None]).reshape(-1,16,4,3,11)
        effect-=effect.mean(-1,keepdims=True)
        src=np.array([0,3,4,7,8,11,12,15]);changes={'focus':1,'same':3,'order':4,'relation':8}
    results={}
    log['effects']=effect;log['src']=src
    for key,step in changes.items():
        x=effect[:,src];y=effect[:,src^step]
        results[key]=gain(x,y,key,log)
        if not oldset:
            results[key]['byRelation']=[gain(x[:,s:s+4],y[:,s:s+4],key,{})for s in (0,4)]
        q=results[key]
        print(tag,key,'R(two,pool,id,oracle)',np.round([q[z]['R'][0]for z in ['two','pool','identity']]+[q['oracleR']],4),'vs pool',np.round(q['advantage']['pool'],4),q['pass'])
    stem=tag+('_old'if oldset else '')+'_gain'
    write(R/(stem+'.json'),results)
    np.savez(R/(stem+'.npz'),**log)
if __name__=='__main__':
    for tag in MODELS if sys.argv[1]=='old' else sys.argv[1:]:evaluate(tag,sys.argv[1]=='old')
