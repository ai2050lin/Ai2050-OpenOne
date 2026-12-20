"""Frozen-input overlap at each native row, pooled as a vector. No intervention."""
from p4518_sources import *
NAMES18=METHODS+['heads','products','h14','uniform']
KEYS18=['delta','full','centered']
def pairs18(q,m,z,f,b,te):
    w=winner15(z,q)
    correct=(w[f]==m['y'][:,None,None]).all((1,2))
    pairs=[];meta=[]
    for (fam,gen),group in bygen17(m):
        if group[0] not in te and gen!='Cornus':continue
        for i,j in itertools.combinations(group,2):
            a,c=m['a'][i],m['a'][j]
            if a['gold']!=c['gold']:continue
            stable=bool(correct[i] and correct[j])
            same=a['common'].split()[-1]==c['common'].split()[-1]
            pairs.append([i,j])
            meta.append(dict(family=fam,genus=gen,A=a['taxon'],B=c['taxon'],aName=a['common'],bName=c['common'],
                color=inv.HUES[a['gold']],stable=stable,strict=bool(stable and a['strict'] and c['strict']),tail=same,evaluate=bool(i in te)))
    return np.array(pairs),meta
def native18(x,h,k,ij):
    # Numerator for both edit directions and two prompt directions.
    # Return order [key,pair,edit side,source prompt,test name,target/peer].
    num=np.zeros((3,len(ij),2,2,2,2));ss=np.zeros((3,len(ij),2,2))
    for start in range(0,len(ij),24):
        sl=slice(start,start+24);ix=ij[sl]
        for d in range(2):
            full=x[h[ix,0,d]].astype(float);key=full-x[k[ix,0,d]]
            ss[0,sl,:,d]=(key**2).sum(-1);ss[1,sl,:,d]=(full**2).sum(-1)
            for n in range(2):
                test=x[h[ix,n,1-d]].astype(float);ref=x[k[ix,0,1-d]].astype(float)
                for side in range(2):
                    query=test if not side else test[:,::-1]
                    num[0,sl,:,d,n,side]=(key*query).sum(-1)
                    num[1,sl,:,d,n,side]=(full*query).sum(-1)
                    num[2,sl,:,d,n,side]=(key*(query-ref)).sum(-1)
    ss[2]=ss[0]
    return num,ss
def score18(r):
    own=r[...,0];peer=abs(r[...,1])
    good=(own>=.5)&(peer<=.1)
    return own.min((1,2,3)),peer.max((1,2,3)),good.all((1,2,3)),(own>r[...,1]).all((1,2,3))
def neighbors18(q,log):
    m,z,f,b,lens,p,h,k,tr,te=setup18()
    ij,meta=pairs18(q,m,z,f,b,te)
    panel=np.load(S18/'local'/'panel.npz')
    sums=np.zeros((len(NAMES18),3,len(ij),2,2,2,2));ss=np.zeros(sums.shape[:-2])
    for l in range(28,34):
        a,_=act18(l);cache={}
        for i,tag in enumerate(NAMES18[:-1]):
            if (tag=='products'and l<31) or(tag in ('heads','h14') and l>=31):continue
            j=0 if tag in ('heads','products')else i
            if tag=='dense':cols=None
            elif l<31:
                sel=panel['heads'][j] if tag!='h14'else np.array([54])
                cols=tuple(sorted(int(v%40)for v in sel if v//40==l-28))
                if not cols:continue
            else:cols=tuple(sorted(panel['b%d'%l][j]))
            if cols not in cache:
                data=a if cols is None else a[:,list(cols)]
                cache[cols]=native18(data.reshape(len(a),-1),h,k,ij)
            num,den=cache[cols]
            sums[i]+=num;ss[i]+=den
        log('overlap'+str(l),l-27,7)
    ss[-1]=1;sums[-1]=1
    need(np.isfinite(sums).all() and ss.min()>0,'finite keys')
    values=sums/ss[...,None,None]
    archive18(N18,ij=ij,responses=values,denominator=ss)
    rows=[];summary=[]
    eval0=np.array([v['evaluate']for v in meta])
    masks=dict(all=eval0)
    for key in ['stable','strict','tail']:masks[key]=eval0&np.array([v[key]for v in meta])
    for i,tag in enumerate(NAMES18):
        for qk,key in enumerate(KEYS18):
            if tag=='uniform'and qk:continue
            r=values[i,qk]
            own,peer,joint,prefer=score18(r)
            tax=score18(r[:,:,:,:1])[2];alias=score18(r[:,:,:,1:])[2]
            for n,v in enumerate(meta):
                rows.append(dict(**v,method=tag,key=key,minOwn=own[n],maxPeer=peer[n],sci=bool(tax[n]),alias=bool(alias[n]),
                    joint=bool(joint[n]),prefer=bool(prefer[n]),sciA=r[n,0,0,0,0],sciB=r[n,0,0,0,1],commonA=r[n,0,0,1,0],commonB=r[n,0,0,1,1]))
            for group,mask in masks.items():
                ids=np.flatnonzero(mask)
                if not len(ids):continue
                gg={meta[j]['genus']for j in ids};ff={meta[j]['family']for j in ids}
                summary.append(dict(method=tag,key=key,group=group,n=len(ids),genera=len(gg),families=len(ff),sci=int(tax[ids].sum()),
                    alias=int(alias[ids].sum()),joint=int(joint[ids].sum()),prefer=int(prefer[ids].sum()),own=int((own[ids]>=.5).sum()),
                    peer=int((peer[ids]<=.1).sum()),medianMinOwn=float(np.median(own[ids])),medianMaxPeer=float(np.median(peer[ids]))))
    return dict(primary=[v for v in summary if v['method']=='focus' and v['key']=='delta'],methods=NAMES18,keys=KEYS18,
        tensor='method,key,pair,edited species,source NP/PN,other-layout name taxon/common,target-or-peer',illustrationOnly='Cornus is excluded from every summary.'),rows,summary
if __name__=='__main__':
    stage18(N18,neighbors18,dict(common=SPEC18,overlap='Euclidean local response with frozen activations, no downstream propagation. Pool head and product inputs by concatenation. Delta scientific key; full uses raw source; centered additionally subtracts the same genus in target layout, including for common. Prefer requires own > peer all eight comparisons, weaker than strict joint. Stable requires both correct ten of ten, strict adds two strict references. Cornus shown only as discovery illustration. Counts descriptive, overlapping pairs.'),[S18],['p4518_sources.py'])
