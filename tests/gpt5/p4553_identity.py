"""Within-genus individual retrieval; common-name permutations preserve both scientific forms."""
from p4553_base import *
from p4553_natural import LEVELS
from p4549_material import tri
def rank(m,ok):
    # m[query,candidate,question,question]
    legal=np.where(ok[:,:,None,None],m,-np.inf)
    hit=legal>=legal.max(1,keepdims=True)-1.e-10
    unique=(hit&(hit.sum(1,keepdims=True)==1)).all((2,3))
    score=(hit/hit.sum(1,keepdims=True)).mean((2,3))
    return unique,score
def run(d,store):
    x=roster53();bank=x['bank'];n=len(bank)
    y=np.load(D/'natural/local/field.npz')
    gram=y['gram'];colors=classify(y['alone'][:,:11]).reshape(n,6)
    gen=np.array([v['genus']for v in bank]);fam=np.array([v['family']for v in bank])
    groups=[np.flatnonzero(gen==g)for g in sorted(set(gen))]
    gold=np.array([v['gold']for v in bank])
    dev=np.array([v['dev']for v in bank]);changed=np.array([not v['retained']for v in bank])
    lexical=np.array([not (tri(a)|tri(b))&tri(c)for a,b,c in (v['names']for v in bank)])
    fresh=np.array([v['id']>=164 for v in bank])
    frame={};info={};stats=[];perms=[];survivors=[]
    rng=np.random.default_rng(4553);draws=20000
    require(sum((6*len(ix))**2 for ix in groups)==gram.shape[-1],'gram')
    for key in ['full','same']:
        count=np.zeros(n,int);perm=np.zeros((draws,n),np.int32)
        for ix in groups:
            for color in (np.unique(gold[ix])if key=='same'else [-1]):
                idx=ix[gold[ix]==color]if key=='same'else ix
                count[idx]=len(idx)
                perm[:,idx]=idx[rng.random((draws,len(idx))).argsort(1)]
        primary=(count>=2)&~dev
        sets=dict(eval=primary,changed=primary&changed,newChanged=primary&fresh&changed,plain=primary&changed&lexical,
            four=primary&changed&(count>=4),retained=primary&~changed,devChange=(count>=2)&dev&changed)
        for part in ['mean','end','tri']:
            matrices=[];scores=[]
            for z,l in enumerate(LEVELS[:1] if part=='tri'else LEVELS):
                j=0;matches=np.zeros((n,n),bool);twoway=matches.copy();rate=np.zeros(n)
                for ix in groups:
                    w=len(ix)
                    if part=='tri':
                        a=[tri(s)for i in ix for s in bank[i]['names']]
                        mat=np.array([[len(u&v)/max(1,len(u|v)) for v in a]for u in a])
                        matrix=np.repeat(np.repeat(mat,2,0),2,1).reshape(w,3,2,w,3,2)
                    else:
                        block=gram[z,int(part=='end'),j:j+(w*6)**2].reshape(w*6,w*6);j+=(w*6)**2
                        require(np.max(abs(block-block.T))<1.e-10 and np.max(abs(block.diagonal()-1))<1.e-7,'Gram')
                        matrix=block.reshape(w,3,2,w,3,2)
                    ok=gold[ix,None]==gold[ix][None,:] if key=='same'else np.ones((w,w),bool)
                    links=[]
                    for a,b in [(0,1),(0,2),(1,2)]:
                        ab=matrix[:,a,:,:,b,:].transpose(0,2,1,3)
                        f,fs=rank(ab,ok);r,rs=rank(ab.transpose(1,0,3,2),ok)
                        links.append(f&r.T)
                        rate[ix]+=(fs.diagonal()+rs.diagonal())/6
                    m=links[1]&links[2]
                    matches[np.ix_(ix,ix)]=m&links[0].diagonal()[:,None]
                    twoway[np.ix_(ix,ix)]=m
                matrices.append(np.stack([matches,twoway]));scores.append(rate)
            arr=np.stack(matrices);top=np.stack(scores)
            keep=arr.diagonal(axis1=2,axis2=3)
            if part=='mean':base=keep[0,0].astype(float)
            frame[key+part]=keep;frame[key+part+'rate']=top
            for tag,m in sets.items():
                if not m.any():continue
                agg=group(fam[m],gen[m]);meta0=meta49([bank[i]for i in np.flatnonzero(m)])
                for z in range(len(arr)):
                    ok=keep[z,0]
                    row=dict(pool=key,group=tag,part=part,layer=LEVELS[z],**meta0,passed=int(ok[m].sum()),jointColor=int((ok[m]&(colors[m]==gold[m,None]).all(1)).sum()))
                    stats.append(summary49(row,agg,dict(strict=ok[m],overInput=ok[m]-base[m],rank=top[z,m],chance=1/count[m])))
            if part=='tri':continue
            both=arr[LEVELS.index(12)]&arr[LEVELS.index(20)]
            frame[key+part+'stable']=both.diagonal(axis1=1,axis2=2)
            for k,name in enumerate(['strict','viaCommon']):
                ok=both[k];bits=ok.diagonal()
                for tag,m in sets.items():
                    if not m.any():continue
                    ids=np.flatnonzero(m);actual=int(bits[m].sum())
                    null=ok[ids[None,:],perm[:,ids]].sum(1)
                    perms.append(dict(pool=key,group=tag,part=part,test=name,n=len(ids),passed=actual,expect=float((ok[m].sum(1)/count[m]).sum()),
                        q95=float(np.quantile(null,.95)),p=float((1+(null>=actual).sum())/(1+draws)),alsoInput=int((bits[m]&keep[0,k,m]).sum()),
                        color6=int((bits[m]&(colors[m]==gold[m,None]).all(1)).sum())))
                if part=='mean':
                    for i in np.flatnonzero(bits&primary):
                        v=bank[i];survivors.append(dict(pool=key,test=name,code=v['code'],names=v['names'],changed=bool(changed[i]),n=count[i],color=gold[i],top=colors[i].tolist(),input=bool(keep[0,k,i])))
        info[key]=count
    for k,v in [('rank',stats),('permutation',perms),('success',survivors)]:
        if v:check41(d,k+'.csv',v,store)
    pack(d,'identity.npz',dict(**frame,**info,top=colors,gold=gold),store)
    print('stats',len(stats),len(perms),len(survivors))
if __name__=='__main__':
    calc(protocol('identity',dict(SPEC53,rank='All registered conditions of natural. Both h12 and h20 strict plus weaker common links. newChanged excludes all 164 P4552 roster species, not just 144 multi-member. Same-color and four-or-more and exact no-common-trigram subsets. Permute common ownership within the full candidate scope, no trajectory selection. Include all single-frame outputs vs catalog.'),['natural','identity'],['material','natural']),run)
