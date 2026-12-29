"""Paired route strength in score space, aggregate per lexical triple."""
from p4710_score import *
def eligibility(doc,cal):
    p=np.array([cal[r['g'],r['order'][r['slot']]].argmax(-1) for r in doc['rows']])
    idx=np.arange(len(p))
    keep=p[:,0]!=p[idx^1,0]
    same=p[:,0]==p[:,1]
    stable=keep&same&same[idx^1]
    return p[:,0],keep[::16],stable[::16]
def summary(x,groups):
    z=x.reshape(36,4,2,2)[groups].mean(3)
    if len(z)<2:return None
    a,b,o,i=z.transpose(1,0,2)
    def tab(v):return np.array([ci(q)for q in v.T]).tolist()
    return dict(n=len(z),cells=[tab(q)for q in [a,b,o,i]],bg=tab((a+b)/2),OvsA=tab(o-a),OvsB=tab(o-b),
        OvsBG=tab(o-(a+b)/2),OvsI=tab(o-i),IvsBG=tab(i-(a+b)/2),
        interaction=ci((o-(a+b)/2)[:,0]-(o-(a+b)/2)[:,1]))
def delta(v,groups):
    a,b,o,i=v.reshape(36,4,2,2)[groups].mean(3).transpose(1,0,2)
    return ci((o-a)[:,0])
def causal(tag,additional=None):
    doc,y,cal,pred,cond,arms=load(tag)
    y=y[:576];idx=np.arange(576)
    pref,ok,stable=eligibility(doc,cal)
    allrows=np.ones(36,bool)
    if additional is not None:ok=additional
    def m(z):return z[idx,pref]-z[idx,pref[idx^1]]
    z={k:m(center(h))for k,h in arms.items()};n=m(y)
    h=n-z['0'];v=n-z['1'];adv=v-h
    joint=n-z['2']
    raw=dict(H=h,V=v,both=joint,interaction=joint-h-v,adv=adv,HvsNoise=z['noiseH']-z['0'],VvsNoise=z['noiseV']-z['1'])
    clean=y.argmax(-1)==pref
    out={k:summary(a,ok) for k,a in raw.items()}
    out.update(stable=summary(adv,stable),stableN=int(stable.sum()),naturalBoth=int((clean&clean[idx^1]&ok.repeat(16)).sum()),
               stableBoth=int((clean&clean[idx^1]&stable.repeat(16)).sum()),pref=pref.tolist())
    # Orthogonal to choice of calibration colour. Use ratio of sums, retain all groups.
    d=y[idx^1]-y;den=(d*d).sum(1).reshape(36,4,2,2).sum(3)
    def project(x):
        a=(d*x).sum(1).reshape(36,4,2,2).sum(3)
        return [[ci(a[:,i,j],den[:,i,j])for j in range(2)]for i in range(4)]
    out['allProjection']=project(center(arms['1']-arms['0']))
    out['fullProjection']=project(center(arms['2'])-y)
    if tag=='glm':
        # m_H - m_V, including the cache replacement in both terms.
        vals={'base':adv,'Hsource':z['otherH']-z['1'],'Vsource':z['0']-z['otherV'],
              'bothSources':z['otherH']-z['otherV']}
        for zone in ['front','names','cueK']:
            vals[zone]=z[zone+'H']-z[zone+'V']
        out['transfer']={k:dict(remaining=delta(r,ok),decrease=delta(adv-r,ok),stableDecrease=delta(adv-r,stable)if stable.sum()>=2 else None,
            projected=project(center(arms[k+'V']-arms[k+'H']))if k in ('front','names','cueK')else None)
            for k,r in vals.items()}
        out['windows']={}
        for j,(a,b) in enumerate(windows):
            only=n-z['only'+str(j)];loss=z['omit'+str(j)]-z['1']
            out['windows'][str(a)]=dict(only=summary(only,ok),loss=summary(loss,ok),interaction=summary(loss-only,ok),
                remaining=delta(adv-loss,ok),stableLoss=delta(loss,stable)if stable.sum()>=2 else None)
    if additional is None:
        write(R/f'{tag}_causal.json',out)
        print(tag,ok.sum(),stable.sum(),out['stableBoth'])
        for key in ('adv','stable','H','V','HvsNoise','VvsNoise'):
            r=out[key]
            if r:print(key,'orig',np.round(np.array(r['cells'])[:,0,0],3),'near',np.round(np.array(r['cells'])[:,1,0],3),'OvsBG',np.round(r['OvsBG'][0],3))
        if tag=='glm':
            for k,w in out['transfer'].items():print(k,'drop',np.round(w['decrease'],3))
            for k,w in out['windows'].items():print(k,'only loss',np.round(w['only']['OvsA'][0],3),np.round(w['loss']['OvsA'][0],3))
    return out
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:causal(tag)
