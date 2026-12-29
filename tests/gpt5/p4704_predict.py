"""All layers after hs14. Hold out a full name panel and the Look-at variant together."""
from p4704_panel import *
from p4703_score import ci
n=1024
weights=np.vstack([np.ones(32),np.random.default_rng(4704).multinomial(32,np.ones(32)/32,size=4000)])
def sumg(x):return weights@x.reshape(32,-1).sum(1)
def gram(folder,k):
    src=np.load(folder/f'gram{k}.npy',mmap_mode='r')
    x=sum(np.asarray(src[i:j,:n],float).mean(0)for i,j in [(0,4),(4,5),(5,11)])/3
    # 1024 x 2048 train-to-all, regress from train to heldout.
    return x+x*x
def regress(y,g):
    mu=y.mean(0)
    m=g[:,:n].mean(1,keepdims=True)
    g=g-m
    g=g-g.mean(0)
    return mu+g[:,n:].T@np.linalg.solve(g[:,:n]+.05*np.eye(n),y-mu)
def forecast(folder,y):
    assert len(y)==n
    mean=np.broadcast_to(y.mean(0),y.shape)
    frame=np.tile(y.reshape(32,32,-1).mean(0),(32,1))
    ans=dict(mean=mean,frame=frame)
    for k in [0,8,14]:ans[f'h{k}']=regress(y,gram(folder,k))
    return ans
keys=['A','dA','dV','ref','dRef','dO']
def targets(root):
    obs=np.load(root/'trace.npz')['obs'][15:].astype(float)
    return np.linalg.norm(obs[:,:,:,[0,3,8,1,4,5]],axis=2).transpose(1,2,0)
def demean(x):
    x=x.reshape(32,32,-1)
    return (x-x.mean(0)).reshape(n,-1)
def main(tag):
    root=R/tag[0]
    y=targets(root)
    z=y[:n].reshape(n,-1)
    pred=forecast(root,z)
    np.savez(R/(tag+'_pred.npz'),**pred)
    den=np.sqrt((z*z).mean(0)).reshape(y.shape[1:]);assert den.min()>0
    pred={k:v.reshape(y[n:].shape)for k,v in pred.items()}
    actual=y[n:]
    on=np.array([r['chosen'] for r in read(R/f'{tag}.json')['rows'][n:]])
    result={}
    for j,label in enumerate(keys):
        obs=actual[:,j,:]
        norm=den[j]
        err={k:((v[:,j]-obs)/norm)**2 for k,v in pred.items()}
        score={k:1-sumg(v)/sumg(err['mean'])for k,v in err.items()}
        def delta(x,y):return ci(score[x]-score[y])
        def frac(y):
            return ci(sumg(y[~on]**2)/sumg(y[on]**2))
        a={'point':{k:ci(v)for k,v in score.items()},'gains':{},
           'ratio':{'truth':frac(obs)},'individual':{},'layers':{}}
        for key,val in pred.items():
            a['ratio'][key]=frac(val[:,j])
            a['individual'][key]=ci(1-sumg((demean(val[:,j]-obs)/norm)**2)/sumg((demean(obs)/norm)**2))
            a['layers'][key]=(1-err[key].sum(0)/err['mean'].sum(0)).tolist()
            if key in ['h8','h14']:
                a['gains'][key]=dict(lex=delta(key,'h0'),frame=delta(key,'frame'),
                     passed=bool(score[key][0]>0 and min(delta(key,'h0')[1],delta(key,'frame')[1])>0))
        result[label]=a
        print(tag,label,np.round([a['point'][k][0]for k in pred],4),'ind',np.round(a['individual']['h14'],4),
              'pass', [q['passed']for q in a['gains'].values()])
    write(R/(tag+'_pred.json'),result)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:main(tag)
