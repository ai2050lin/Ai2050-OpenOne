"""Differences by receiver. One resampling unit is a pair with both names and both sites."""
from p4750_panel import *
from p4750_predict import join,targets
def energy(y):
    return 2*((y-y.mean(-1,keepdims=True))**2).sum(-1)/(y.shape[-1]-1)
def jset(y):
    return np.stack([y[:,3]-y[:,1]-y[:,2]+y[:,0],y[:,4]-y[:,1]-y[:,2]+y[:,0],y[:,11]-y[:,9]-y[:,10]+y[:,0]])
def ci(a):
    x=np.asarray(a).reshape(-1,4).mean(1)
    ind=np.random.default_rng(4750).integers(len(x),size=(20000,len(x)))
    return [float(x.mean()),*map(float,np.quantile(x[ind].mean(1),[.025/12,1-.025/12]))]
def ratio(a,b):
    return float(100*(1-a.mean()/b.mean()))
def sq(a):return (a.astype(float)**2).reshape(len(a),-1).mean(1)
def assess(k,doc,y,n):
    tests={};d=R/k
    e=energy(jset(y))
    tests['A']=ci((e[0]-e[1]).mean(0));tests['B']=ci((e[0]-e[2]).mean(0))
    # algebraic addends on the final logits under two counterfactual paths
    j,no,cl=jset(y)
    def inner(a,b):
        return (energy(a+b)-energy(a-b))/4
    part=dict(E=e.mean((1,2)).tolist(),remove=ratio(e[1],e[0]),clamp=ratio(e[2],e[0]),
          siteEnergy=e.mean(-1).T.tolist(),reduction=[[ratio(v,w)for v,w in zip(e[q],e[0])]for q in (1,2)],
          aligned=[float(inner(j,j-v).mean()/e[0].mean())for v in [no,cl]],
          changed=[float(energy(j-v).mean()/e[0].mean())for v in [no,cl]],
          jointEnergy=float(energy(y[:,3]-y[:,0]).mean()))
    markers=np.load(d/'testMark.npz')
    a=markers['a'][:n];v=markers['v'][:n]
    power=markers['power'][:,:,:n].astype(float).mean(2)
    part['localSquaredNorm']=power.tolist()
    part['trace']={}
    with np.load(d/'testTrace.npz')as rec:
        for key in rec.files:
            scores=rec[key][None,:,:n,:11].astype(float)
            part['trace'][key]=energy(jset(scores)).mean((1,2)).tolist()
    f=np.load(d/'forecast.npz');report={};out=targets(y)
    for kind,value in [('a',a),('v',v),('j',join(a,v)),('out',out),('selOut',out[:,:,0]),('valOut',out[:,:,1]),('jOut',out[:,:,2]),('pair',out[:,:,2])]:
        errors={}
        for method in ['zero','mean','len','emb','h8','joint']:
            pred=f[method+'_'+(kind if kind in ['a','v','j','out']else 'out')]
            if kind=='j':
                plug=join(f[method+'_a'],f[method+'_v'])
                errors[method+'Plug']=sq(value-plug)
            if kind in ['selOut','valOut','jOut','pair']:pred=pred[:,:,dict(selOut=0,valOut=1,jOut=2,pair=2)[kind]]
            if kind=='pair':
                swap=np.arange(n)^2
                z=value-value[swap];q=pred-pred[swap]
                errors[method]=sq(z-q)
                if method=='joint':errors['shuffled']=sq(z+q)
            else:errors[method]=sq(value-pred)
        report[kind]=dict(risk={b:float(g.mean())for b,g in errors.items()},
            pct={b:ratio(g,errors['mean'])for b,g in errors.items()})
        if kind in ['a','v','j']:
            for b in ['mean','emb']:tests['C.'+kind+'.'+b]=ci(errors[b]-errors['joint'])
        if kind=='pair':
            for b in ['zero','h8','shuffled']:tests['D.'+b]=ci(errors[b]-errors['joint'])
    return dict(tests=tests,passed={letter:all(y[1]>0 for x,y in tests.items()if x.startswith(letter))for letter in 'ABCD'},
        interaction=part,forecast=report)
def eligible(rows):
    names=[{a['ids'][j]for j in a['N']}for a in rows];l=np.array([len(a['N'])for a in rows])
    clean=np.array([not (x&(names[i^1]|names[i^3]))for i,x in enumerate(names)])
    return clean,(l==l[np.arange(len(l))^2]),(l[np.arange(len(l))^1]==l[np.arange(len(l))^3])
def profile(y,label,select):
    ix=np.where(select)[0];h=(y.argmax(-1)==label)[:,:,ix];E=energy(y-y[:,:1])[:,:,ix]
    if not len(ix):return dict(n=0)
    fail=h[:,0]&~h[:,3];safe=h[:,0]&h[:,3]
    gain=(h[:,5].astype(int)-h[:,6])*fail
    gap=E[:,6]-E[:,5]
    o=dict(n=int(len(ix)),pairs=len(set(ix//4)),opportunities=2*len(ix),correct=int(h[:,0].sum()),damage=int(fail.sum()),safe=int(safe.sum()),
        trueOnly=int((gain==1).sum()),wrongOnly=int((gain==-1).sum()),E=E.mean((0,2)).tolist(),
        rescues=(fail[:,None]&h).sum((0,2)).tolist(),extra=(safe[:,None]&~h).sum((0,2)).tolist(),
        hit=h.sum((0,2)).tolist(),energy=energy(jset(y[:,:,ix])).mean((1,2)).tolist(),
        pairedMinusMixed=float((E[:,5]+E[:,6]-E[:,7]-E[:,8]).mean()*.5))
    return o
def score(k):
    d=R/k;doc=read(R/(k+'.json'))
    assert sha(d/'forecast.npz')==read(d/'prediction.json')['digest']
    n=len(doc['test']);m=len(doc['season']);assert m==len(doc['color'])
    y=np.load(d/'test.npz')['logits'].reshape(2,12,n+2*m,15).astype(float)
    assert np.isfinite(y).all() and abs(y[0,0]-y[1,0]).max()<.01
    res=assess(k,doc,y[:,:,:n,:11],n)
    panel=read(R/'pairs.json')
    both=np.array([r['ok'][list(MODELS).index(k)]for r in panel]).reshape(-1,2).all(1).repeat(4)
    props={}
    for group,u,first in [('test',y[:,:,:n,:11],0),('color',y[:,:,n:n+m,:11],0),('season',y[:,:,n+m:,11:],11)]:
        label=np.array([r['gold']for r in doc[group]])-first
        ok=(u[0,0].argmax(1)==label).reshape(-1,4).all(1).repeat(4)
        props[group]=(u,label,ok)
    for q,(u,label,ok)in props.items():
        clean,same,eq=eligible(doc[q])
        subsets=dict(all=np.ones_like(clean),equal=same,clean=clean,qual=ok,strict=ok&clean)
        if q!='test':
            new=props['color'][2]&props['season'][2]
            subsets.update(bothNew=new,old=both,full=new&both,strict=both&new&clean,eqStrict=both&new&clean&eq)
        res[q]={key:profile(u,label,pick)for key,pick in subsets.items()}
        res[q]['strictRows']=np.where(subsets['strict'])[0].tolist()
    write(R/(k+'_scores.json'),res)
    print(k,res['passed'],res['interaction']['E'],[(a,round(b['pct']['joint'],3))for a,b in res['forecast'].items()])
if __name__=='__main__':
    for k in sys.argv[1:]or MODELS:score(k)
