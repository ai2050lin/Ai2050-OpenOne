"""Reproduce response and source cards, held-family and intervention estimates."""
from p4574_forecast import *
from p4574_single import FIRST
A=OUT/'atlas'
sub,rows=b.inputs()
ker=b.kernel()
ev=ker['fold']>=3
ok=ker['ok']&ev
fam=np.array([v['family']for v in sub])
gen=np.array([v['genus']for v in sub])
def boot(values,which=ev,n=4000):
    f=fam[which];groups=np.unique(f)
    rng=np.random.default_rng(4574)
    counts=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),n)
    avg=(counts@np.stack([values[f==g].sum(0)for g in groups]))/(counts@np.array([(f==g).sum()for g in groups]))[:,None]
    return np.stack([values.mean(0),*np.quantile(avg,[.025,.975],axis=0)],1)
def checkrun(tag):
    d=OUT/tag/'local';idx=jsonread(d/'index.json')
    need(idx['state']=='completed','gpu')
    check(d.parent/'offline_plan.json',idx['plan'])
    p=jsonread(d.parent/'offline_plan.json')
    for f,h in p['code'].items():check(Path(__file__).with_name(f),h)
    for f,h in idx['files'].items():check(d/f,h)
    return p
def signed(sc):
    y=center(sc[:,:,:11].astype(float))
    return y-y[:,:1]
def mse(sc):return (signed(sc)**2).mean(-1)
def group(f):
    err=mse(f['score']).reshape(334,2,2,9).mean(2)
    result={}
    for a,c in [(1,2),(1,8),(1,3),(5,4),(1,4)]:
        test=ok if a==5 or c==4 else ev
        z=err[test,:,a]-err[test,:,c]
        result[ARMS74[a]+'-'+ARMS74[c]]=boot(np.column_stack((z,z.mean(1))),test).tolist()
    v=err[ev].mean((0,1))
    dose=f['dose'].reshape(334,4,9)[ev]
    matched=err[ok].mean((0,1))
    s=f['score'][:,:,:11].argmax(-1).reshape(334,4,9)[ev]
    return dict(arms=ARMS74,mse=v.tolist(),matched=matched.tolist(),ci=result,dose=dose.mean((0,1)).tolist(),flips=(s!=s[:,:,:1]).sum((0,1)).tolist(),doseWithin3pct=(np.abs(dose[:,:,2]/dose[:,:,1]-1)<.03).mean(),pairZero=float((dose[:,:,7]==0).mean()))
def inspect_units(f):
    checkrun('unit1')
    s=np.load(OUT/'unit1/local/single.npz')
    need(np.array_equal(s['ids'],np.where(np.repeat(ev,4))[0]) and np.array_equal(s['score'][:,:2],f['score'][s['ids']][:,[0,6]]),'replication')
    return unit_stats(f,s)
def unit_stats(f,s):
    h=signed(s['score'])[:,1:].reshape(-1,2,2,32,11)
    total=h[:,:,:,:16].sum(3)
    joint=signed(f['score'])[s['ids'],1].reshape(total.shape)
    result=dict(jointError=float(np.linalg.norm(joint-total)/np.linalg.norm(joint)),
                unitMSE=(h*h).mean((0,1,2,4)).tolist(),dose=s['dose'][:,1:].mean(0).tolist())
    for mode in ['raw','within']:
        if mode=='within':
            for g in np.unique(gen[ev]):
                j=gen[ev]==g
                h[j]-=h[j].mean(0)
        dp=(h[:,:,0]*h[:,:,1]).mean(-1)
        diff=dp[:,:,:16]-dp[:,:,16:]
        family=fam[ev];groups=np.unique(family)
        rng=np.random.default_rng(4574)
        count=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),40000)
        dist=count@np.stack([diff[family==g].sum(0).reshape(-1)for g in groups])
        dist/= (count@np.array([(family==g).sum()for g in groups]))[:,None]
        ci=np.quantile(dist,[.025/32,1-.025/32],axis=0).reshape(2,2,16)
        result[mode]=dict(dot=dp.mean(0).tolist(),lo=ci[0].tolist(),hi=ci[1].tolist(),passBoth=np.flatnonzero((ci[0]>0).all(0)).tolist(),pool=boot(diff.mean(2)).tolist())
    return result

def function_test(f,score,idx):
    # Fit a common signed readout vector per B12 unit. Hold out a whole family
    # AND the target focus. Aggregate before scoring so quiet units cannot dominate.
    z=f['rec'][12,idx,:16,0].reshape(-1,2,2,16).astype(float)
    y=signed(score)[:,1:17].reshape(-1,2,2,16,11)
    preds={name:np.zeros_like(y) for name in ('mean','z','otherFocusZ','nameOnly')}
    family=fam[ev]
    spans=[r['ids'][18:r['pos'][5]+1] for r in rows[::2]]
    E=rowtable('model.embed_tokens.weight',sum(spans,[]))
    X=np.stack([sum(E[t]for t in s)for s in spans])
    train=np.repeat(~ev,2)
    K,c=kernel(X[train],X[~train])
    w=np.linalg.solve(K+5120*np.eye(len(K)),c.T).T
    w+=(1-w.sum(1,keepdims=True))/len(K)
    zh=(w@f['rec'][12,:,:16,0].reshape(668,32)[train]).reshape(z.shape)
    for label in set(family):
        j=family==label
        for t0 in (0,1):
            base=z[~j,:,1-t0].reshape(-1,16)
            effect=y[~j,:,1-t0].reshape(-1,16,11)
            coef=(base[:,:,None]*effect).sum(0)/np.maximum((base**2).sum(0)[:,None],1e-18)
            preds['mean'][j,:,t0]=effect.mean(0)
            for name,amp in [('z',z[j,:,t0]),('otherFocusZ',z[j,:,1-t0]),('nameOnly',zh[j,:,t0])]:
                preds[name][j,:,t0]=amp[:,:,:,None]*coef
    err={k:((v-y)**2).mean((0,1,2,4)) for k,v in preds.items()}
    energy=(y*y).mean((0,1,2,4))
    matched=ok[ev];wrong=np.searchsorted(np.flatnonzero(ev),ker['wrong'][ev])
    def gap(partner):
        return ((y-y[partner,::-1])**2).mean((2,4))
    diff=(gap(wrong)-gap(np.arange(len(y))))[matched]
    return dict(mse={k:v.tolist()for k,v in err.items()},gainVsZero={k:float(1-v.sum()/energy.sum())for k,v in err.items()},
        perUnitGain={k:(1-v/energy).tolist()for k,v in err.items()},
        aliasMseAdvantage=[boot(diff[:,:,i],ok).tolist()for i in range(16)])
def precision(f):
    checkrun('precision2')
    a=np.load(OUT/'precision2/local/resolution.npz')
    ids=a['ids'];y=a['score']
    need(np.array_equal(ids,np.flatnonzero(np.repeat(ev,4))),'resolution rows')
    v=np.full((1336,9,11),np.nan)
    v[ids]=y[:,:9]
    ref=f['score'][ids,0,:11]
    paired=dict(score=v,dose=f['dose'])
    first=group(paired)
    for name in ('dose','doseWithin3pct','pairZero'):first.pop(name)
    singles=unit_stats(paired,dict(ids=ids,score=y[:,[0,*range(9,41)]],dose=np.load(OUT/'unit1/local/single.npz')['dose']))
    singles.pop('dose')
    return dict(group=first,unit=singles,function=function_test(f,y[:,[0,*range(9,41)]],ids),delta=float(np.max(np.abs(y[:,0]-y[:,-1]))),dup=float(np.max(np.abs(y[:,6]-y[:,9]))),
        drift=float(((center(ref)-center(y[:,0]))**2).mean()),agree=int((ref.argmax(1)==y[:,0].argmax(1)).sum()))
def prediction(rec):
    # Fit 2 context-specific predictors. No held-family responses enter the key.
    p=jsonread(OUT/'neuron1/offline_plan.json')
    spans=[r['ids'][18:r['pos'][5]+1]for r in rows[::2]]
    tok=Tokenizer.from_file(str(b.MODEL/'tokenizer.json'))
    emb=rowtable('model.embed_tokens.weight',sum(spans,[]))
    feat=features(spans,tok,emb)
    train=np.repeat(~ev,2)
    a=rec[:,:,:16].transpose(1,0,2,3).reshape(668,2,20,16,13).astype(float)
    def pair(y):
        g=y[...,1:7].sum(-1)
        return y[...,3:5].sum(-1)*y[...,9:11].sum(-1)/(1+np.exp(-g))
    def read(y):return np.stack([y[...,0],pair(y),y[...,1:7].sum(-1)*y[...,7:].sum(-1)/(1+np.exp(-y[...,1:7].sum(-1)))],-1)
    truth=read(a[~train])
    out={}
    for k in ['mean','sum','spelling','last','length','ordered','reverse']:
        x=feat.get(k,feat['length']*0)
        K,c=kernel(x[train],x[~train])
        w=np.linalg.solve(K+max(x.shape[1],1)*np.eye(len(K)),c.T).T
        w+=(1-w.sum(1,keepdims=True))/len(K)
        fitted=read((w@a[train].reshape(len(K),-1)).reshape(truth.shape[:-1]+(13,)))
        err=(truth-fitted)**2
        out[k]=dict(mse=err.mean((0,1,2,3)).tolist(),block=err.mean((0,1,3)).tolist())
    return out
def main():
    check_write(OUT,300*2**20)
    A.mkdir(exist_ok=True)
    p=checkrun('neuron1')
    f=np.load(FIRST/'field.npz')
    stats=f['stats'];ids=f['units'];rec=f['rec']
    need(not set(fam[ev])&set(fam[~ev]),'leakage')
    report=dict(evalCount=int(ev.sum()),families=len(set(fam[ev])),match=int(ok.sum()),group=group(f))
    report['prediction']=prediction(rec)
    for l in range(20):
        native=(np.load(FIRST/f'z{l}.npy').astype('u4')<<16).view('f4')
        sel,_=rank(native,sub,~ev,stats[l,3])
        need(np.array_equal(sel,ids[l])and np.array_equal(native[:,sel],rec[l,:,:,0]),'selection drift')
    data=stats[np.arange(20)[:,None],:,ids]
    z=rec[:,:,:,0].astype(float)
    g=rec[:,:,:,1:7].astype(float);u=rec[:,:,:,7:].astype(float)
    mat=g[:,:,:, :,None]*u[:,:,:,None,:]/(1+np.exp(-g.sum(-1)[:,:,:,None,None]))
    report['productRelativeError']=float(np.linalg.norm(z-mat.sum((-2,-1)))/np.linalg.norm(z))
    pos=mat[:,np.repeat(ev,4),:16]
    report['absSources']=np.abs(pos).sum((1,2)).tolist()
    report['signedSources']=pos.mean((1,2)).tolist()
    vs=z.reshape(20,334,2,2,32)
    def sim(q):
        # Per-plant squared differences in discovery RMS units.
        return ((vs[:,ok]-vs[:,q,::-1])/np.maximum(data[:,None,None,None,:,2],1e-15))**2
    diff=(sim(ker['wrong'][ok])-sim(ok)).mean(3)
    report['alias']=boot(diff[:,:,:,:16].mean((0,3)),ok).tolist()
    report['aliasControl']=boot(diff[:,:,:,16:].mean((0,3)),ok).tolist()
    report['aliasNet']=boot((diff[:,:,:,:16]-diff[:,:,:,16:]).mean((0,3)),ok).tolist()
    report['focus']=data[:,:16,4:].mean((0,1)).tolist()
    report['control']=data[:,16:,4:].mean((0,1)).tolist()
    report['unit']=inspect_units(f)
    singles=np.load(OUT/'unit1/local/single.npz')
    report['function']=function_test(f,singles['score'],singles['ids'])
    report['forecast']={k:jsonread(D74/'report.json')[k]['mse'] for k in ['increment','perToken','behavior']}
    report['precision']=precision(f)
    tiles=np.ascontiguousarray(rec.transpose(1,0,2,3),dtype='<f4')
    need(np.isfinite(tiles).all() and tiles[0].nbytes==33280,'tiles')
    tiles.tofile(A/'tiles.bin')
    board=dict(schema='source.v1',phase=4574,snapshot=p['snapshot']['model_snapshot'],units=ids.tolist(),stats=data.tolist(),report=report,
        rows=[dict(id=sub[j//4]['code'],sha=hashlib.sha256(tile).hexdigest(),eval=bool(ev[j//4]),mse=mse(f['score'][j:j+1])[0].tolist())for j,tile in enumerate(tiles)])
    save(A/'board.json',board);save(A/'report.json',report)
    print(sha(A/'board.json'),report['focus'],report['control'],report['alias'],report['unit']['raw']['passBoth'],report['unit']['within']['passBoth'])
if __name__=='__main__':main()
