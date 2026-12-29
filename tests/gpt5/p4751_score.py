"""P4751 inference, pre-registered and descriptive contrasts on the same receiver panel."""
from p4751_panel import *
from p4750_predict import join,targets
from p4750_score import energy,eligible
def ci(a):
    x=np.asarray(a).reshape(-1,4).mean(1)
    idx=np.random.default_rng(4751).integers(len(x),size=(20000,len(x)))
    b=x[idx].mean(1)
    return [float(x.mean()),*map(float,np.quantile(b,[.025/12,1-.025/12]))]
def mse(u):return np.square(u).reshape(len(u),-1).mean(1,dtype=float)
def parts(a,v,rows):
    count=np.array([len(r['N'])for r in rows])[:,None,None,None]
    m=(np.arange(12)<count)
    pc=(a-a.sum(3,keepdims=True)/count)*m
    vc=(v-v.sum(3,keepdims=True)/count[...,None])*m[...,None]
    n,l,h,_=a.shape;rep=h//v.shape[2]
    null=((pc**2).sum(-1)*(vc**2).sum((-1,-2)).repeat(rep,2)/(count-1)[...,0]).sum(-1)
    return join(a,v),join(pc,vc),null
def evaluate(k):
    d=R/k;doc=read(R/(k+'.json'));rows=doc['test'];n=len(rows);assert n==1024
    for name,h in read(d/'prediction.json')['sha'].items():assert sha(d/name)==h
    data=np.load(d/'test.npz')
    y=data['logits'].reshape(2,19,n,15)[...,:11].astype(float)
    assert np.isfinite(y).all() and abs(y[0,0]-y[1,0]).max()<.01
    p=np.load(d/'testPower.npy').astype(float)
    a=np.load(d/'testA.npy');v=np.load(d/'testV.npy')
    j,c,null=parts(a,v,rows)
    actual=p[:,2];flat=p[:,1];size=p[:,0]
    np.testing.assert_allclose(actual,(c*c).sum((-1,-2)).T,rtol=1e-4,atol=1e-6)
    np.testing.assert_allclose(size,(j*j).sum((-1,-2)).T,rtol=1e-4,atol=1e-6)
    J=y[:,3:10]-y[:,1:2]-y[:,2:3]+y[:,:1]
    I=energy(J);error=energy(J-J[:,:1]);E=energy(y-y[:,:1]);gold=np.array([r['gold']for r in rows])
    hit=y.argmax(3)==gold
    metrics={'A.remove':ci((I[:,0]-I[:,1]).mean(0)),'A.control':ci((error[:,5]-error[:,6]).mean(0))}
    for name,u in [('uniform',null.T),('last',p[:,4]),('first',p[:,5])]:metrics['B.'+name]=ci((actual-u).mean(0))
    forecast={}
    joint=targets(y)[:,:,2]
    inputs=np.load(d/'forecast_a.npz');values=np.load(d/'forecast_v.npz')
    for letter,tgt in [('a',a),('v',v),('j',j),('y',joint),('pair',joint)]:
        f=np.load(d/('forecast_'+('y'if letter=='pair'else letter)+'.npz'))
        risk={'zero':mse(tgt if letter!='pair'else tgt-tgt[np.arange(n)^2])}
        for method in f.files:
            z=f[method]
            if letter=='pair':
                swap=np.arange(n)^2;delta=tgt-tgt[swap]
                q=z-z[swap]if len(z)==n else 0
                risk[method]=mse(delta-q)
                if method=='slotsAll':risk['swap']=mse(delta+q)
            else:
                risk[method]=mse(tgt-z)
                if letter=='j':
                    aa,vv=inputs[method],values[method]
                    if method=='constant':aa,vv=aa[None],vv[None]
                    risk[method+'Plug']=mse(tgt-join(aa,vv))
        forecast[letter]={'mean':{m:float(u.mean())for m,u in risk.items()},'pct':{m:float(100*(1-u.mean()/risk['constant'].mean())) for m,u in risk.items()}}
        if letter in ('a','v','j'):
            for m in ['constant','length','meanAll']:metrics['C.'+letter+'.'+m]=ci(risk[m]-risk['slotsAll'])
        if letter=='pair':
            for m in ['zero','meanAll','swap']:metrics['D.'+m]=ci(risk[m]-risk['slotsAll'])
    clean,eq,eqd=eligible(rows)
    lengths=np.array([len(r['N'])for r in rows])
    same=lengths[np.arange(n)^1]==lengths
    token=[set(r['ids'][j]for j in r['N'])for r in rows]
    noPeer=np.array([not(token[i]&token[i^2])for i in range(n)])
    good=hit[0,0].reshape(-1,4).all(-1).repeat(4)
    def stats(ix):
        select=np.where(ix)[0]
        if len(select)==0:return {'n':0}
        val=I[:,:,ix].mean((0,2));ei=E[:,:,ix].mean((0,2));gap=error[:,:,ix].mean((0,2))
        # Additional V mispairing cost in each intact donor background.
        costs=energy(y[:,15:17]-y[:,13:15])
        costs2=E[:,15:17]-E[:,13:15]
        tests=hit[:,:,ix]
        loss=(~tests&tests[:,:1]).sum((0,2)).tolist()
        fail=tests[:,0]&~tests[:,10]
        expected=actual[:,ix].mean()
        return dict(n=int(ix.sum()),pairs=int(len(set(select//4))),I=val.tolist(),Jerror=gap.tolist(),
            drop=float(100*(1-val[1]/val[0])),E=ei.tolist(),loss=loss,hit=tests.sum((0,2)).tolist(),
            rescued=int((fail&tests[:,11]).sum()),project=float((size[:,ix]+actual[:,ix]-flat[:,ix]).sum()/(2*size[:,ix].sum())),
            nullProject=float(null[ix].sum()/(null[ix].sum()+flat[:,ix].sum())),
            lift=[float(expected/w[:,ix].mean())for w in [null.T,p[:,3],p[:,4],p[:,5]]],
            positionCost=costs[:,:,ix].mean((0,2)).tolist(),deterioration=costs2[:,:,ix].mean((0,2)).tolist(),
            gap=float((E[:,14]-E[:,13])[:,ix].mean()),
            specificity=float((costs2[:,0]-costs2[:,1])[:,ix].mean()))
    sets={tag:stats(ix)for tag,ix in dict(all=lengths>0,equal=eq,noPeer=eq&noPeer,clean=clean,matched=clean&eqd,
        allLengths=clean&eqd&same,qualified=good&clean&eqd,minority=~np.isin(gold,[9,10]),long=lengths>=5).items()}
    out=dict(tests=metrics,passed={t:all(v[1]>0 for m,v in metrics.items()if m.startswith(t))for t in 'ABCD'},forecast=forecast,
        sets=sets,siteI=I.mean(2).tolist(),siteE=E.mean(2).tolist(),
        alias=ci((E[:,15]-E[:,13]-E[:,16]+E[:,14]).mean(0)),delta=ci((E[:,14]-E[:,13]).mean(0)))
    write(R/(k+'_scores.json'),out)
    print(k,out['passed'],sets['all']['drop'],sets['all']['lift'],[(t,round(x['pct']['slotsAll'],3))for t,x in forecast.items()])
if __name__=='__main__':
    for k in sys.argv[1:]or MODELS:evaluate(k)
