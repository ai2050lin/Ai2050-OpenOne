"""Common local comparison. Keep scores, identity, context and behavior separate."""
from p4560_base import *
def records(g,b):
    c=np.flatnonzero(b)
    if len(c):
        a=[g[j]for j in c];h=meta49(a)
        yield h,c,group49(a)if h['families']>=5 else None
def evaluate(S,arms,comparisons,reference=1):
    k=field('kernel');p,_,_=bank()
    a,b=k['u'],k['v'];g=k['good'];eq=k['equal'];valid=k['ok'];wg=g[k['wrong']]
    top=classify(S[...,:11]).reshape(334,4,-1)
    unique=np.full(top.shape,-1)
    scores=S.reshape(334,4,-1,15)
    for j,h in enumerate(read(D/'early/offline_plan.json')['choices']):
        unique[np.isin(scores[...,11],h)&(scores[...,13]>scores[...,14])]=j
    gold=np.array([v['gold']for v in p])
    z=center(S[...,:11].astype(float)).reshape(334,2,2,len(arms),11)
    orig=center(baseline()[...,:11].astype(float)).reshape(334,2,2,2,11)
    nat=classify(orig[...,0,:]).reshape(334,4)==gold[:,None]
    cut=classify(orig[...,1,:]).reshape(334,4)==gold[:,None]
    behavior=[];output=[];cases=[];different=[]
    for label,m in [('all',np.ones(len(g),bool)),('perfect',g),('controls',valid),('bothKnown',valid&g&wg),('stable',k['stable'])]:
        for typ,y in [('palette',top),('first',unique)]:
            for j,arm in enumerate(arms):
                hit=y[m,:,j]==gold[m,None]
                behavior.append(dict(sample=label,score=typ,arm=arm,n=len(hit),total=hit.size,correct=int(hit.sum()),all4=int(hit.all(1).sum()),
                    lostVsF=int((nat[m]&~hit).sum()),savedFromE=int((nat[m]&~cut[m]&hit).sum()),harm=int((nat[m]&cut[m]&~hit).sum())))
    for i,j in enumerate(p):
        if k['stable'][i]or j['code'] in ('CROV2','JAMU2','JAOF','SAAI','SAST6','SASI6','SACA8','TRVE','TRLA18','SAEL6'):
            for u,key in enumerate(arms):
                cases.append(dict(code=j['code'],arm=key,gold=gold[i],top=top[i,:,u].tolist(),first=unique[i,:,u].tolist()))
    for i,j in k['diff']:
        for u,key in enumerate(arms):
            hit=(top[[i,j],:,u]==gold[[i,j],None])
            different.append(dict(a=p[i]['code'],b=p[j]['code'],arm=key,correct=int(hit.sum()),all8=int(hit.all())))
    pair=[p[i]for i in a]
    for metric,entries,w,x,masks in [
        ('contrast',pair,z[a]-z[b],orig[a]-orig[b],dict(perfect=g[a]&g[b],all=np.ones(len(a),bool),
         clean=g[a]&g[b]&k['plain'],equal=g[a]&g[b]&eq[a]&eq[b],bothKnown=g[a]&g[b]&wg[a]&wg[b],other=~(g[a]&g[b]))),
        ('owner',p,z,orig,dict(controls=valid,perfect=g&valid,bothKnown=g&wg&valid))]:
        for sample,m in masks.items():
            for h,i,agg in records(entries,m):
                for form,sl in [('both',slice(None)),('taxon',slice(0,1)),('alias',slice(1,2))]:
                    if sample not in ['all','perfect']and form!='both':continue
                    for mode in ['score','focus']:
                        def get(q):
                            y=q[i,sl];return y if mode=='score'else np.diff(y,axis=2)
                        tar=get(x[...,1-reference,:])
                        def cost(y):return sq(y).mean((1,2)).T
                        base=cost(get(x[...,reference,:])-tar)
                        e=cost(get(w)-tar[:,:,:,None])
                        comp={col:(e[v]-e[u],base)for col,(u,v)in comparisons.items()}
                        for j,key in enumerate(arms):
                            output.append(add(dict(**h,metric=metric,sample=sample,form=form,mode=mode,arm=key),agg,
                               dict(error=e[j]),dict(G=(base-e[j],base),**comp)))
    return dict(paths=output,behavior=behavior,cases=cases,different=different)
def pool(l):return np.load(D/'early/local'/('pool'+str(l)+'.npy'),mmap_mode='r')
def naming(arms):
    k=field('kernel');a,r,ix=bank();q,v,h=nowcase()
    g=np.array([p['genus']+str(p['gold'])for p in a])
    ids=np.stack(np.where(g[:,None]==g[None,:]),1);res=[];save={}
    for l in [8,12,16,20]:
        z=pool(l);ret=[]
        for j in range(len(arms)):
            x=z[:,j].reshape(334,2,2,5120).transpose(0,2,1,3).reshape(-1,5120).astype(float)
            x/=np.linalg.norm(x,axis=1,keepdims=True)
            mat=(x@x.T).reshape(334,4,334,4).transpose(0,2,1,3)[tuple(ids.T)]
            _,m,chance=calculate(mat,ids,np.stack([k['u'],k['v']],1),g)
            if j<2:require(np.array_equal(m,v[('F'if j==0 else'E')+str(l)+'top']),'identity')
            ret.append(m.mean((2,3)))
        u=np.array(ret);save['h'+str(l)]=u
        for label,mask in [('all',chance>0),('strict',k['strict']),('known',k['good']&(chance>0))]:
            for meta,ii,agg in records(a,mask):
                for j,key in enumerate(arms):
                    for t,kind in enumerate(['native','centered']):
                        def value(col):return u[col,ii,t]
                        res.append(add(dict(**meta,sample=label,arm=key,layer=l,kind=kind),agg,dict(hit=value(j),w47=value(5)-value(3),w03=value(4)-value(2),lateVsEarly=value(2)-value(3)),{}))
    return res,save
def run(d,store):
    arms=read(D/'early/offline_plan.json')['design']['arms']
    res=evaluate(field('early')['score'],arms,dict(w03=(4,2),w47=(5,3),lateVsEarly=(2,3)))
    res['identity'],z=naming(arms);report(d,store,res);pack(d,'field.npz',z,store)
if __name__=='__main__':
    calc(protocol('measure',dict(SPEC,method='early per protocol. G to F relative E. w03 and w47 = prefix cut minus name cut in recovery. Positive lateVsEarly means name47 more damaging. Behavior accuracy includes first and palette. saved/lost are always versus palette F/E even when arm read as first.'),['measure'],['early','kernel']),run)
