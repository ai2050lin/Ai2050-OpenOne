"""P4714. Per-object estimates, paired 98.33% percentile intervals and held-out contrasts."""
from p4714_predict import *
from functools import lru_cache
@lru_cache(None)
def boot(n):
    idx=np.random.default_rng(4714).integers(n,size=(4000,n))
    return np.vstack((np.ones(n),np.eye(n)[idx].sum(1)))
def ci(v):
    return [float(v[0]),*np.quantile(v[1:],[.025/3,1-.025/3]).tolist()]
def agg(z):
    return ci(boot(len(z))@z.reshape(len(z),-1).mean(1)/len(z)) if len(z)>1 else None
def groupnorm(a):
    return np.square(a.reshape(len(a),-1)).sum(1)
def en(a,block=1):
    x=groupnorm(a).reshape(-1,8*block).sum(1)
    return boot(len(x))@x
def keep(a,goal,block=1):
    return ci(1-en(a-goal,block)/en(goal,block))
def var(a,block=1):
    # Each vector contains all eight condition-specific effects for an object pair.
    u=a.reshape(NT,-1)
    gram=u@u.T
    w=np.repeat(boot(NT//block),block,1)
    return w@gram.diagonal()-((w@gram)*w).sum(1)/NT
def beh(c):
    single=c['single'].argmax(-1).reshape(NT,2,2)
    eligible=(single[:,:,0]==single[:,:,1]).all(1)&(single[:,0,0]!=single[:,1,0])
    a=single[:,:,0]
    pos=np.array([0,1,1,0,1,0,0,1])
    target=a[:,pos];opp=a[:,1-pos]
    hint=np.arange(8)
    def analyze(n,x):
        answer=n.argmax(-1)
        wins=answer==pos
        score=x.argmax(-1)
        good=score==target;bad=score==opp
        net=good.astype(int)-bad
        out={}
        for k,r in [('same',slice(0,4)),('other',slice(4,8))]:
            t=wins[eligible,r];g=good[eligible,r];b=bad[eligible,r]
            out[k]=dict(name=agg(wins[:,r]),nameHits=int(wins[:,r].sum()),color=agg(net[eligible,r]),
                        counts=[int(g.sum()),int(b.sum()),int((~(g|b)).sum())],
                        nameOK_color=[int((t&j).sum())for j in (g,b,~(g|b))],
                        nameBad_color=[int((~t&j).sum())for j in (g,b,~(g|b))])
        out['both']=agg(wins[:,:4]&wins[:,4:])
        out['symbolConsistent']=agg(answer==answer[:,hint^3])
        out['otherConsistent']=agg(answer==answer[:,hint^6])
        out['followRef']=agg(answer==pos[:4].tolist()*2)
        out['swapped']=agg(answer!=answer[:,hint^1])
        out['passed']=bool(eligible.sum()>=20 and all(out[k]['name'][1]>.5 and out[k]['color'][1]>0 for k in ('same','other')))
        return out
    if 'bridge' not in c:
        return {'pairs':int(eligible.sum()),'which':(np.where(eligible)[0]+NF).tolist(),
                'colorStable':int((single[:,:,0]==single[:,:,1]).sum()),
                'test':analyze(c['name'].reshape(NT,8,2),c['native'].reshape(NT,8,11))}
    nm,nb=np.split(c['name'],2)
    nm=nm.reshape(NT,3,8,2);nb=nb.reshape(NT,3,8,2)
    col=c['native'].reshape(NT,3,8,11);br=c['bridge'].reshape(NT,3,8,11)
    out={'pairs':int(eligible.sum()),'which':(np.where(eligible)[0]+NF).tolist(),'test':analyze(nm[:,0],col[:,0])}
    for j,k in enumerate(['ABold','XYold','ABnew']):out[k]=analyze(nb[:,j],br[:,j])
    for j,k in enumerate(['support','conflict']):
        hi=1+(pos^j)
        out[k]=analyze(nm[:,hi,hint],col[:,hi,hint])
    out['colorStable']=int((single[:,:,0]==single[:,:,1]).sum())
    return out
def causal(o):
    d={k:centered(o[k])-centered(o['000']) for k in arms}
    natural=centered(o['000'][np.arange(8*NT)^1])-centered(o['000'])
    fx=effects(o)
    full=fx['full']
    out={'sources':{},'replay':{},'effect':{},'trace':{}}
    for k,v in {**fx,'SQ':d['101']-d['001']-d['100'],'PQ':d['011']-d['001']-d['010'],
                  'mid':d['mid'],'prior':d['prior'],'natural':natural,'SPjoint':d['110'],
                  'Sfree':d['sFree'],'Pfree':d['pFree']}.items():
        h=2 if k=='peer' else 1
        out['effect'][k]=ci(np.sqrt(en(v,h)/en(full,h)))
    for k in ['100','010','001','011','101','110','bothFree','sFree','pFree','prior','early','111']:
        out['replay'][k]=keep(d[k],natural)
        out['sources'][k]=keep(d[k],full)
    for key,sel in [('all',np.arange(8)),('same',np.arange(4)),('other',np.arange(4,8))]:
        def E(z,h=1):
            a=z.reshape(NT,8,-1)[:,sel].reshape(NT//h,-1)
            return boot(len(a))@groupnorm(a)
        def rescue(k):return 1-E(d[k],2)/E(d['mid'],2)
        out[key]=dict(add=ci(1-E(fx['onTop'])/E(full)),pair=ci(1-E(fx['SPQ'])/E(full)),
            rms=ci(np.sqrt(E(full)/(NT*len(sel)*11))),peer=ci(rescue('peer')),noise=ci(rescue('noise')),
            advantage=ci(rescue('peer')-rescue('noise')),back=ci(rescue('back')),
            qRecompute=ci(1-E(d['bothFree']-full)/E(full)),qFixed=ci(1-E(d['110']-full)/E(full)))
    out['trace']={k:np.sqrt(np.mean(o['traj'][:,:,j].astype(float)**2,0)).tolist()for j,k in enumerate(arms)}
    out['layers']=np.sqrt(np.mean(o['delta'].astype(float)**2,0)).tolist()
    out['rescued']=bool(out['all']['peer'][1]>0 and out['all']['advantage'][1]>0)
    return out
def predict(o,f,labels):
    out={}
    for j,(key,y) in enumerate(effects(o).items()):
        assert key==labels['measures'][j]
        y=y.reshape(NT,8,11)
        pred=f['pred'][:,:,:,j]
        h=2 if key=='peer' else 1
        sst=var(y,h)
        rawbase=en((y-f['avg'][:,:,j]).reshape(-1,11),h)
        strength=np.linalg.norm(y,axis=-1)
        response=np.stack([1-var(u-y,h)/sst for u in pred])
        v={}
        for i,m in enumerate(labels['methods']):
            u=pred[i]
            v[m]=dict(R=ci(response[i]),vsMean=ci(1-en((u-y).reshape(-1,11),h)/rawbase),
                      strength=ci(1-var(np.linalg.norm(u,axis=-1)-strength,h)/var(strength,h)),
                      vsName=ci(response[i]-response[0]),vsE=ci(response[i]-response[1]))
        v['individualFraction']=ci(sst/en(y.reshape(-1,11),h))
        v['gain8to14']=ci(response[3]-response[2])
        v['passed']=bool(min(v['h14'][k][1]for k in ['R','vsName','vsE'])>0)
        out[key]=v
    out['passBoth']=all(out[k]['passed']for k in ('full','onTop'))
    return out
def score(tag,base=R):
    root=base/tag[0]
    for z in ['done','forecast']:
        for filename,digest in read(root/(z+'.json')).items():assert sha(root/filename)==digest
    assert read(root/'plan.json')['seal']==sha(base/'seal.json')
    data=[dict(np.load(root/(k+'.npz')))for k in ['control','test','forecast']]
    c,y,f=data
    if 'bridge' not in c:c['native']=y['000']
    z=dict(behavior=beh(c),causal=causal(y),predict=predict(y,f,read(root/'labels.json')))
    print(tag,'pairs',z['behavior']['pairs'],[z['behavior']['test'][k]['nameHits']for k in ['same','other']])
    print('causal',[(k,round(v[0],4))for k,v in z['causal']['all'].items()])
    print('predict',[(k,np.round(z['predict'][k]['h14']['R'],4))for k in ['full','onTop','SPQ','feedback','peer']])
    write(base/(tag+'_summary.json'),z)
if __name__=='__main__':
    check_write(R,1<<28)
    for tag in sys.argv[1:]or MODELS:score(tag)
