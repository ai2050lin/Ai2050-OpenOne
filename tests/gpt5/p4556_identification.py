"""Assignment sign and natural opposite-prefix retrieval among every member of the same genus."""
from p4556_base import *
from p4556_internal import ARM
from itertools import product
def sets(items):
    for part in ['old','ext']:
        for kind in (['all','same','diff']if 'same'in items[0]else ['all']):
            ids=np.array([j for j,s in enumerate(items)if s['part']==part and (kind=='all'or s['same']==(kind=='same'))])
            if not len(ids):continue
            a=[items[j]for j in ids];z=meta49(a)
            yield dict(panel=part,kind=kind,**z),ids,group49(a)if z['families']>=4 else None
def calculate(raw,same,idx,groups):
    # Long-form geometry retains both raw unit cosines and each register's genus-centered cosines.
    n=len(groups);P=len(idx);u=np.empty((P,2,2));ranks=np.zeros((n,2,2,2));chance=np.zeros(n)
    lookup=np.full((n,n),-1,int);lookup[same[:,0],same[:,1]]=np.arange(len(same))
    a,b=idx.T
    require((lookup[a,b]>=0).all(),'within-genus')
    for g,h in product(range(2),repeat=2):
        x,y=2*g,2*h+1
        def dot0(i,j):return raw[lookup[i,j],x,y]
        cross=dot0(a,a)+dot0(b,b)-dot0(a,b)-dot0(b,a)
        den=(2-2*raw[lookup[a,b],x,x])*(2-2*raw[lookup[a,b],y,y])
        u[:,g,h]=np.divide(cross,np.sqrt(den.clip(0)),out=np.zeros_like(cross),where=den>1.e-11)
    for label in set(groups):
        select=np.flatnonzero(groups==label);size=len(select)
        if size<4:continue
        chance[select]=1/size
        field=raw[lookup[np.ix_(select,select)]]
        for f,r in product(range(2),repeat=2):
            x=2*f+r;y=2*(1-f)+1-r
            K=field[:,:,x,y]
            def centered(k):return k-k.mean(0)-k.mean(1)[:,None]+k.mean()
            def norms(j):return np.sqrt(centered(field[:,:,j,j]).diagonal().clip(1.e-10))
            for c,M in enumerate([K,centered(K)/(norms(x)[:,None]*norms(y)[None,:])]):
                delta=M-M.diagonal()[:,None]
                ranks[select,c,f,r]=(delta.max(1)<1.e-7)/(np.abs(delta)<1.e-7).sum(1)
    return u,ranks,chance
def run(d,store):
    z=field('internal');doc=data();pairs=doc['pairs'];sub=doc['subjects']
    groups=np.array([v['genus']for v in sub]);idx=np.array([p['ids']for p in pairs])
    gram=z['gram16'].astype(float);pools=['mean','end','stem']
    raw={};rows=[];ret=[];detail=[]
    for name,s in [('emb',z['gram0'][0]),*zip(ARM[:7],gram)]+[(str(j),z['gram'+str(j)][0])for j in [4,8,12,20,24,28,36]]:
        for l,pool in enumerate(pools):
            x,u,chance=calculate(s[l].astype(float),z['edges'],idx,groups)
            raw[name+'_'+pool]=x;raw['r'+name+'_'+pool]=u
    raw['base']=chance
    ids=np.flatnonzero(chance>0);multi=list(sets([sub[j]for j in ids]));psets=list(sets(pairs))
    for key,x in list(raw.items()):
        if key=='base'or (key.startswith('r')and not key.startswith('rest_')):continue
        tag,pool=key.split('_')
        def moments(s):return score49(s[:,[0,1],[0,1]]).mean(1)
        def other(s):return score49(s[:,[0,1],[1,0]]).mean(1)
        m=moments(x);q=other(x)
        nat=raw['F_'+pool];orig=moments(nat)
        for g,ix,agg in psets:
            row=dict(**g,arm=tag,pool=pool)
            rows.append(add(row,agg,dict(match=m[ix],vsF=(m-orig)[ix],vsPrefix=(m-moments(raw['prefix_'+pool]))[ix],
                vsEmb=(m-moments(raw['emb_'+pool]))[ix],cross=q[ix],crossVsF=(q-other(nat))[ix],cos=x[ix].mean((1,2)),both=(x[ix]>0).all((1,2))),{}))
        for g,ii,agg in multi:
            ix=ids[ii];r=raw['r'+key][ix]
            for h,kind in enumerate(['raw','centered']):
                value=r[:,h].mean(1)
                def get(n):return raw['r'+n+'_'+pool][ix,h].mean((1,2))
                v=value.mean(1)
                ret.append(add(dict(**g,arm=tag,pool=pool,method=kind),agg,dict(top=v,vsF=v-get('F'),vsEmb=v-get('emb'),vsPrefix=v-get('prefix'),
                     random=chance[ix],excess=v-chance[ix],common=value[:,0],science=value[:,1],
                     commonAdv=value[:,0]-chance[ix],scienceAdv=value[:,1]-chance[ix],both=(r[:,h]==1).all((1,2))),{}))
        if pool=='mean'and tag in ARM[:7]:
            # Check independent FP32 vector computation away from ties.
            a=z['sim'][ARM.index(tag)]
            require(np.max(np.abs(a-x[:,[0,1],[0,1]]))<5.e-4,'geometry')
    for j,s in enumerate(sub):
        if not chance[j]:continue
        for tag in ['emb',*ARM[:7]]:
            v=raw['r'+tag+'_mean'][j]
            detail.append(dict(code=s['code'],panel=s['part'],genus=s['genus'],arm=tag,n=round(1/chance[j]),raw=v[0].tolist(),center=v[1].tolist()))
    for name,vals in [('binary',rows),('retrieval',ret),('owners',detail)]:check41(d,name+'.csv',vals,store)
    pack(d,'metrics.npz',raw,store)
if __name__=='__main__':
    spec=dict(SPEC,design="Sign from FP32 cosine Gram. Same prefix, or opposite prefixes. Whole mean, terminal, stem. Natural trajectory and hs16 cuts. Multiway each query opposite prefix and register with all same-genus species for size>=4, raw cosine and secondary within-register centering and renormalization, ties split. Both=all directions positive or exact winners. External labels only used to define candidate sets and score. Never fit thresholds.")
    calc(protocol('identify',spec,['internal','identification'],['material','internal']),run)
