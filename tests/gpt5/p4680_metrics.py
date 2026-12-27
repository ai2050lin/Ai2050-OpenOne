"""Group bootstrap at the level of the material set. No test-label-dependent fitting."""
from p4680_panel import *
from functools import lru_cache

@lru_cache(None)
def weights(count):
    return np.vstack((np.ones(count),np.random.default_rng(4680).multinomial(count,np.ones(count)/count,10000)))

def interval(values):
    if not np.isfinite(values[0]):return None
    return [float(values[0]),*np.nanquantile(values[1:],[.025,.975]).tolist()]

def center(x):
    return x-x.mean(-1,keepdims=True)

def sq(x):
    return (x*x).sum(-1)

def classes(rows):
    outer=np.array([r['outer'] for r in rows])
    inner=np.array([r['inside'] for r in rows])
    source=np.where([r['inner'] for r in rows],inner,outer)
    return source,source[np.arange(len(rows))^1]

def endpoint(z,source,target):
    ix=np.arange(len(z))
    rival=z.copy()
    rival[ix,target]=-np.inf
    boundary=z[ix,target]-rival.max(1)
    rival[ix,source]=-np.inf
    third=rival.argmax(1)
    blocked=(z[ix,target]>z[ix,source])&(boundary<0)
    return dict(margin=boundary,third=third,blocked=blocked,
                win=z.argmax(1),lead=z[ix,target]-z[ix,source])

def load(tag):
    d=B/tag[0]
    dev=B/(tag[0]+'t')
    for path in [d,dev]:
        for k,h in read(path/'done.json').items():assert sha(path/k)==h,k
        assert read(path/'plan.json')['seal']==sha(B/'seal.json')
    doc=read(B/f'{tag}_test.json')
    n=doc['n']
    rows=doc['rows'][:n]
    z=np.load(d/'scores.npy')
    anon=z[[r['anon'] for r in rows]]
    arms={k:v.astype(float) for k,v in np.load(d/'arms.npz').items()}
    site=dict(np.load(d/'site.npz'))
    assert np.array_equal(site['ids'],np.load(dev/'site.npz')['ids'])
    preds={}
    for k in [0,8,20]:
        f=d/f'forecast{k}.npz'
        assert sha(f)==read(d/f'forecast{k}.json')['digest']
        preds.update({name+str(k):x.astype(float) for name,x in np.load(f).items()})
    preds['constant']=np.broadcast_to(np.load(dev/'targets.npy').mean(0),preds['joint20'].shape)
    return rows,z[:n],anon,arms,site,preds,read(d/'audit.json')['columns']

class Group:
    def __init__(self,labels,mask):
        self.mask=mask
        groups=np.unique(labels[mask])
        self.n=len(groups)
        self.map=(groups[:,None]==labels[None,:])&mask
        self.draw=weights(self.n) if self.n else None
    def samples(self,v):
        if not self.n:return np.full(10001,np.nan)
        return self.draw@(self.map.astype(float)@v)
    def stat(self,v,den=None):
        if not self.n:return None
        if den is None:den=np.ones(len(v))
        with np.errstate(invalid='ignore',divide='ignore'):
            return interval(self.samples(v)/self.samples(den))

def evaluate(tag):
    rows,z,anon,arms,site,preds,keys=load(tag)
    n=len(rows)
    source,target=classes(rows)
    ix=np.arange(n)
    diff=source!=target
    group=np.array([r['group'] for r in rows])
    size=np.where(group<200,4,2)
    ok=z.argmax(1)==source
    unknown=anon.argmax(1)==source
    hits=np.zeros(n,bool)
    for j in np.where(ix%size==0)[0]:
        ids=slice(j,j+size[j])
        hits[ids]=ok[ids].all() and not unknown[ids].all()
    op={k:endpoint(v,source,target) for k,v in arms.items()}
    op['free']=endpoint(z[ix^1],source,target)
    win={k:m['win']==target for k,m in op.items()}
    margin={k:m['margin'] for k,m in op.items()}
    D=margin
    contrasts=dict(jointA=D['joint']-D['A'],jointR=D['joint']-D['R'],jointNoise=D['joint']-D['noise'],
          interaction=D['joint']-D['R']-D['A']+D['base'],sameTarget=D['ut']-D['uc'],
          rawTarget=D['utRaw']-D['ucRaw'],sameSource=D['sc']-D['uc'],identity=D['joint']-D['ut'],
          residualAlone=D['utOnly']-D['ucOnly'],donorInteraction=D['ut']-D['uc']-D['utOnly']+D['ucOnly'],
          orderGap=D['joint']-D['order'],cache=D['free']-D['joint'])
    for name in ['plus','joint']:
        for k in ('cut','control','gate','up'):
            contrasts[name+k+'Norm']=np.sqrt(sq(center(arms[name]-arms[name+k])))
        contrasts[name+'specific']=contrasts[name+'cutNorm']-contrasts[name+'controlNorm']
        contrasts[name+'marginLoss']=D[name]-D[name+'cut']
    predend={k:{a:endpoint(v[:,11*j:11*j+11],source,target) for j,a in enumerate(keys)} for k,v in preds.items()}
    overall={}
    for name,mask in [('material',group<100),('natural',(group>=100)&(group<200)),('replay',group>=200)]:
        m=mask&diff
        frame=Group(group,m)
        strong=Group(group,m&hits)
        report=dict(n=int(mask.sum()),changed=int(m.sum()),correct=int(ok[m].sum()),anon=int(unknown[m].sum()),
            strong=int((hits&m).sum()//(2 if name=='replay' else 4)),groups=strong.n,
            pairs=int((m&ok&ok[ix^1]).sum()//2),effects={},contrasts={},predict={})
        for k in op:
            if name!='material' and k.startswith(('ut','uc','sc','order','ts')):continue
            report['effects'][k]=dict(margin=frame.stat(D[k]),wins=int(win[k][m].sum()),
                blocked=int(op[k]['blocked'][m].sum()),strong=strong.stat(D[k]))
        for k,x in contrasts.items():
            if name!='material' and k in ['sameTarget','sameSource','rawTarget','identity','residualAlone','donorInteraction','orderGap']:continue
            report['contrasts'][k]=dict(all=frame.stat(x),strong=strong.stat(x))
        for arm in ['base','A','joint','plus','ut','uc']:
            if name!='material' and arm in ('ut','uc'):continue
            truth=op[arm]
            prediction={}
            mae={}
            hit={}
            for k,values in predend.items():
                v=values[arm]
                mae[k]=abs(v['margin']-truth['margin'])
                hit[k]=(v['third']==truth['third']).astype(float)
                prediction[k]=dict(mae=frame.stat(mae[k]),third=frame.stat(hit[k]),top=frame.stat(v['win']==truth['win']),
                    actualThird=int(hit[k][m&truth['blocked']].sum()),tp=int((v['blocked']&truth['blocked']&m).sum()),
                    alerts=int((v['blocked']&m).sum()),total=int((truth['blocked']&m).sum()))
            for k in ['joint0','bag20','constant']:
                prediction['vs'+k]=dict(mae=frame.stat(mae[k]-mae['joint20']),third=frame.stat(hit['joint20']-hit[k]))
            report['predict'][arm]=prediction
        teach=ok&m
        protect=mask&~diff&ok
        both=Group(group,mask)
        policy={}
        rr=[]
        for k in ('A','joint','R','noise','half'):
            success=teach&win[k]
            damage=protect&~win[k]
            policy[k]=[int(success.sum()),int(damage.sum())]
            if k in ('A','joint'):
                with np.errstate(divide='ignore',invalid='ignore'):
                    rr.append((both.samples(success)/both.samples(teach),both.samples(damage)/both.samples(protect)))
        target_rate=np.minimum(rr[0][0],rr[1][0])
        with np.errstate(invalid='ignore',divide='ignore'):
            ea,ej=[target_rate*d/t for t,d in rr]
        report['protect']=dict(N=int(teach.sum()),S=int(protect.sum()),counts=policy,matched=interval(target_rate),
                          A=interval(ea),joint=interval(ej),saving=interval(ea-ej),valid=int(np.isfinite(ea-ej).sum()-1))
        overall[name]=report
    write(B/f'{tag}_summary.json',overall)
    with open(B/f'{tag}_cases.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['row','group','prompt','source','target','winner','jointWinner','predJointWinner','third','predThird','blocked','predMargin','strong',*D])
        for i,r in enumerate(rows):
            v=predend['joint20']['joint']
            cats=[source[i],target[i],op['base']['win'][i],op['joint']['win'][i],v['win'][i],op['joint']['third'][i],v['third'][i]]
            w.writerow([i,r['group'],r['text'],*[colors[j] for j in cats],int(op['joint']['blocked'][i]),v['margin'][i],int(hits[i]),*[D[k][i] for k in D]])
if __name__=='__main__':
    for tag in sys.argv[1:] or models:evaluate(tag)
