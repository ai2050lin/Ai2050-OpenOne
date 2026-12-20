"""Independent shape, arithmetic, levels, pairing and preflight checks. Local only."""
import numpy as np
import p4473_verify as audit
import p4486_pair as pair,p4486_tangent as tan,p4486_effect as eff,p4486_risk as risk
from p4486_pair import (BASE,REF,need,read,save,lines,file_sha,HERE,threadpool_limits,check_write,f64,src)
def independent():
    q=pair.build()
    ids=pair.grid().flatten()
    rows=pair.dataset(pair.fresh)['cases']
    need(len(set(ids))==2720 and all(rows[i]==v for i,v in zip(ids,q['cases'],strict=True)),'grid')
    f=pair.families(q);p=np.load(pair.D/'locked.npz')
    need(not (p['P'][f[:,None]==f[None,:132]]!=0).any(),'family')
    source=tan.get_terms(tan.D)
    sig=tan.signals(source);receiver,donor=source
    # Recreate the projection using a different grouping, validating every recipient.
    def norm(v):return np.sqrt(np.sum(v*v,axis=-1,keepdims=True))
    def unit(v):return v/norm(v)
    v=unit(donor).reshape(170,2,2,2,2,128)
    a,b=v[:,:,0],v[:,:,1];h=(a+b)/2
    d=(a-b)/2
    offset=p['lexical'][:,:,1].astype(float).swapaxes(1,2)
    for j,k in enumerate(['own','alias','residual']):
        x=d if j==0 else (d-(offset if j==2 else 0))[:,:,::-1]
        x=x-(x*h).sum(-1,keepdims=True)/(h*h).sum(-1,keepdims=True)*h
        z=unit(x)*norm(d);y=np.stack([z,-z],2).reshape(receiver.shape)*norm(receiver)
        need(np.max(abs(y-sig[tan.DIR.index(k)]))<1e-9,'matching')
    x=np.load(eff.D/'scores.npy');hue=audit.decisions(x,q)
    need(hue.tolist()==[r['color'] for r in lines(eff.D)],'choices')
    rep=read(eff.D/'conclusion.json');decision=read(risk.D/'conclusion.json')
    z=f64(np.load(eff.D/'block34.npz')['z']);data=np.load(tan.D/'pred.npz')
    def half(v,k):return .5*(v[:,eff.ARMS.index(k+'+')]-v[:,eff.ARMS.index(k+'-')])
    def R(v,w):return 1-((v-w)**2).sum()/(v**2).sum()
    def eq(u,v):need(abs(u-v)<1e-9,'arithmetic '+str((u,v)))
    for key,sl in pair.SPLITS.items():
        take=np.arange(len(f)*8).reshape(-1,8)[sl].flatten()
        col=x[take,:,:11].astype(float);col-=col.mean(2,keepdims=True)
        tr=half(col,'alias');ref=half(col,'own');p0=rep[key]
        eq(R(ref,tr),p0['identity']['alias']['R'][0])
        eq(R(tr,data['dy'][2,take,:11]),p0['tests']['alias']['y']['R'][0])
        eq(R(half(z[take],'alias'),data['dz'][2,take]),p0['tests']['alias']['unit'][0])
        eq((ref*tr).sum()/(ref**2).sum(),p0['proj']['alias'][0])
        y=hue[take,0]!=hue[take,eff.idx('full')]
        u=x[take,0,14]-x[take,0,13]-data['dy'][6,take,11]
        m=u[y,None]-u[~y]
        eq(np.mean((1+np.sign(m))/2),decision[key]['risk']['full']['aucs']['dynamic'][0])
    return dict(choices=hue.size,pairs=len(f),families=len(set(f)),natural=len(rows),selected=len(ids),matched=3*len(receiver)*2)

@threadpool_limits.wrap(limits=3)
def main():
    check_write(BASE,2**20);pair.prior()
    stages={}
    for mod in [pair,tan,eff,risk]:
        tag=mod.ROOT.name;st=audit.stage(mod)
        if stages:need(list(stages.values())[-1]['end']<st['start'],'order')
        stages[tag]=st;_,q,s=mod.design()
        rep,tab,summary=mod.score(q,s,False)
        need(rep==read(mod.D/'conclusion.json') and tab==lines(mod.D),'recalc '+tag)
        if summary:src.write_csv(mod.D/'pairs.csv',summary)
        if mod==pair:
            a=np.load(mod.D/'locked.npz')
            for k,v in pair.solve(q).items():need(np.allclose(a[k],v,atol=1e-10,rtol=1e-10),'model lock')
    out=dict(stages=stages,code=file_sha(HERE/'p4486_verify.py'),previous=REF,
        bytes=sum(v['bytes'] for v in stages.values()),audit=independent())
    path=BASE/'verification.json'
    if not path.exists():save(path,out)
    need(read(path)==out,'complete')
    print('verified',file_sha(path))
if __name__=='__main__':main()
