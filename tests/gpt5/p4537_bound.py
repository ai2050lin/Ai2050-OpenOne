"""Exposed flower queries. Exact cover oracles over 11 hues, without grading counterfactual assignments as facts."""
import p4524_base
from p4537_identity import *
ALL37=(1<<11)-1
BOUND37=dict(main=SPEC37['outputs'],detail='For a matched AB|C or AB|EF group use one common set per side. The two sets must be disjoint. For each side recursively cover each prompt by one of its possible colors. Compute minimum maximum cardinality over disjoint covers with and without requiring the old labels in the sets. Evaluate independent choices per group, not one globally consistent label map. Keep original strict 11 tokens, tied-prefix upper bound and an extreme stress where any noncanonical maximum is completely free. A noncanonical completion on a development example never determines a held answer.',
 controls='Direct record recoding requires full set agreement on each side and disjoint sets. Union with additional evidence is only a sensitivity envelope. For broad or proxy controls allow any subset containing the reference, not all candidates forced. No claims about the true hue, capacity or logits from this oracle.')
def frames37():
    m=panel28(M34);t=panel28(M36);k=panel28(J36)
    return {'devPair':(m['pair'][m['scope_devClean']],1),'evalPair':(m['pair'][m['scope_primary']],1),
        'devTriad':(t['triple'][t['development']],2),'evalTriad':(t['triple'][t['primary']],2),
        'evalQuartet':(k['quartets'],2)}
def sets37():
    m=panel28(M34);labels={v['code']:v for v in readcsv16(L37)if v['in34']=='True'}
    extra={v['code']:sum({bit37(k)for k in json.loads(v['direct'])})for v in readcsv16(I37)}
    rows=readcsv16(M31);gold=1<<m['gold']
    out=dict(gold=gold)
    for key in ['explicit','two','direct','broad','hints']:
        out[key]=np.array([int(labels.get(v['code'],{}).get(key,0))for v in rows])
    out['proxy']=out['hints']|np.array([extra.get(v['code'],0)for v in rows])
    return out
def prompts37():
    t=panel28(T37);out={k:t[k]for k in ['original','bound']}
    r=readcsv16(T37);free=np.array([any(k not in inv.HUES and k!='grey'for k in v['prefix'].split('|'))for v in r])
    out['freePrefix']=np.where(free.reshape(-1,4),ALL37,out['bound'])
    return out
@lru_cache(None)
def covers37(masks):
    cand={0}
    for mask in masks:
        bits=[1<<t for t in range(11)if mask&(1<<t)]
        new={x|t for x in cand for t in bits}
        cand={x for x in new if not any(y!=x and y&x==y for y in new)}
    return tuple(sorted(cand))
def bitgroups37(V):
    # Prompts with the same support on one side impose the same constraint.
    seq,inverse=np.unique(np.sort(V,axis=1),return_inverse=True,axis=0)
    vals=[covers37(tuple(sorted(set(row.tolist()))))for row in seq]
    n=max(1,max(map(len,vals)))
    return np.array([list(v)+[0]*(n-len(v))for v in vals],int)[inverse]
def minimum37(L,R,c,d):
    top=np.full(len(c),12,dtype=np.int8);keep=top.copy()
    sizes=np.array([x.bit_count()for x in range(1<<11)])
    for l in L.T:
        for r in R.T:
            ok=(l!=0)&(r!=0)&((l&r)==0)
            a=l|c;b=r|d;old=ok&((a&b)==0)
            top=np.minimum(top,np.where(ok,np.maximum(sizes[l],sizes[r]),12))
            keep=np.minimum(keep,np.where(old,np.maximum(sizes[a],sizes[b]),12))
    return top,keep
def eligibility37(a,left,Z,labels):
    i=a[:,0];j=a[:,left];c=labels['gold'][i];d=labels['gold'][j]
    x=Z[a[:,:left]].reshape(len(i),-1);y=Z[a[:,left:]].reshape(len(i),-1)
    L=bitgroups37(x);R=bitgroups37(y);n,k=minimum37(L,R,c,d)
    def hit(x,M):return ((x&M[:,None])!=0).all(1)
    A=hit(x,c);B=hit(y,d);full=A&B
    out=dict(reference=full)
    for key in ['explicit','two']:
        s=labels[key][a]
        leftset=s[:,0];rightset=s[:,left]
        valid=(s[:,:left]==leftset[:,None]).all(1)&(s[:,left:]==rightset[:,None]).all(1)&((leftset&rightset)==0)
        out[key]=valid&hit(x,leftset)&hit(y,rightset)
    for key in ['direct','broad','proxy']:
        s=labels[key]|labels['gold']
        X=np.bitwise_and.reduce(s[a[:,:left]],1);Y=np.bitwise_and.reduce(s[a[:,left:]],1)
        out[key]=minimum37(np.where((L&~X[:,None])==0,L,0),np.where((R&~Y[:,None])==0,R,0),c,d)[1]<12
    out.update(relabel=n==1,free2=n<=2,freeAny=n<=11,keep2=k<=2,keepAny=k<=11)
    need(np.array_equal(full,k==1)and (k>=n).all()and (~full|out['direct']).all()and (~out['proxy']|out['keepAny']).all(),'cover nesting')
    return out,n,k
def bounds37(q,log):
    m=panel28(M34);g=m['gen'];f=m['family'];labels=sets37();table=prompts37()
    rows=[];cases=[];panel={};scopes=frames37()
    for h,(scope,(a,l))in enumerate(scopes.items()):
        i=a[:,0];G=g[i];F=f[i];total=len(set(G));hold=np.zeros(len(i),bool)
        need((labels['gold'][a[:,:l]]==labels['gold'][i,None]).all()and
             (labels['gold'][a[:,l:]]==labels['gold'][a[:,l],None]).all()and (labels['gold'][i]!=labels['gold'][a[:,l]]).all(),'sides')
        panel[scope]=a
        for t,Z in table.items():
            stats,n,k=eligibility37(a,l,Z,labels)
            panel[scope+t]=np.column_stack([n,k]);active=stats['freeAny']
            need((~hold|active).all(),'bounds');hold=active
            for key,v in stats.items():
                rows.append(dict(scope=scope,tokens=t,rule=key,total=len(v),n=int(v.sum()),species=len(np.unique(a[v])),
                    genera=len(set(G[v])),families=len(set(F[v])),baseG=total))
            for genus in np.unique(G):
                use=G==genus;h0=np.flatnonzero(use&active)
                cases.append(dict(scope=scope,tokens=t,genus=genus,family=F[use][0],total=int(use.sum()),
                    **{key:int((v&use).sum())for key,v in stats.items()},firstFree=int(h0[0])if len(h0)else -1))
        log(scope,h+1,len(scopes))
    archive20(B37,**panel)
    return dict(design=BOUND37,meaning='Archive first column free minimum width, second retains gold. Sentinel 12 = impossible. Counts are oracle eligibility per group. firstFree zero-based in each panel.'),cases,rows
if __name__=='__main__':stage37(B37,bounds37,BOUND37,[L37,M37,I37,T37],['p4537_identity.py','p4537_tokens.py','p4536_panel.py','p4536_quartet.py'])
