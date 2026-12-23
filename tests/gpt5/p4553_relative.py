"""Post-hoc diagnostic: relative vectors vs genus prototypes without using matches or color in representation."""
from p4553_base import *
from p4553_identity import LEVELS,rank,tri
def strata(bank,sz):
    test=np.array([not v['dev']for v in bank])&(sz>1)
    ch=test&np.array([not v['retained'] for v in bank])
    names=[v['names']for v in bank]
    noPrefix=np.array([a.split()[-1][:5]!=b.split()[-1][:5]for a,b,c in names])
    disjoint=np.array([not tri(a.split()[-1])&tri(b.split()[-1]) for a,b,c in names])
    clear=np.array([not ((tri(a)|tri(b))&tri(c))for a,b,c in names])
    return dict(eval=test,changed=ch,prefix=ch&noPrefix,distinct=ch&disjoint,plain=ch&clear,
        strict=ch&disjoint&clear,four=ch&disjoint&clear&(sz>=4),sameTwo=ch&disjoint&clear&(sz==2),
        other=ch&~disjoint,retained=test&~ch)
def run(d,store):
    bank=roster53()['bank'];n=len(bank)
    gram=np.load(D/'natural/local/field.npz')['gram']
    old=np.load(D/'identity/local/identity.npz')
    g=np.array([v['genus']for v in bank]);f=np.array([v['family']for v in bank])
    sz=old['full'];gold=old['gold']
    levels=[0,12,20];out={};rows=[];members=[]
    groups=[np.flatnonzero(g==k)for k in sorted(set(g))]
    rng=np.random.default_rng(4553);perm=np.empty((20000,n),np.int32)
    for ix in groups:perm[:,ix]=ix[rng.random((len(perm),len(ix))).argsort(1)]
    summary={};elig=strata(bank,sz)
    for method in ['raw','relative']:
        both=np.ones((n,n),bool);rates=[]
        for level in levels:
            z=LEVELS.index(level);start=0;allok=np.zeros((n,n),bool);acc=np.zeros(n)
            for ix in groups:
                m=len(ix);width=m*6
                mat=gram[z,0,start:start+width*width].reshape(width,width);start+=width**2
                if m<2:continue
                if method=='relative':
                    # Center separately inside each name type and prompt, without owner assignment.
                    c=np.kron(np.eye(m)-1/m,np.eye(6))
                    mat=c@mat@c.T
                    sd=np.sqrt(mat.diagonal().clip(min=1.e-18))
                    mat=mat/sd[:,None]/sd[None,:]
                cube=mat.reshape(m,3,2,m,3,2);hits=[]
                for a,b in [(0,1),(0,2),(1,2)]:
                    y=cube[:,a,:,:,b,:].transpose(0,2,1,3)
                    i,j=rank(y,np.ones((m,m),bool));r,s=rank(y.transpose(1,0,3,2),np.ones((m,m),bool))
                    hits.append(i&r.T);acc[ix]+=(j.diagonal()+s.diagonal())/6
                allok[np.ix_(ix,ix)]=hits[0].diagonal()[:,None]&hits[1]&hits[2]
            if method=='raw':require(np.array_equal(allok.diagonal()[sz>1],old['fullmean'][z,0,sz>1]),'raw')
            if level==0:input0=allok.diagonal()
            else:both&=allok
            rates.append(acc)
        t=both.diagonal()
        if method=='raw':base=t.copy();baseacc=rates[1].copy()
        out[method]=both;out[method+'rates']=np.stack(rates)
        for name,q in elig.items():
            k=np.flatnonzero(q);count=int(t[k].sum())
            null=both[k[None,:],perm[:,k]].sum(1)
            desc=dict(method=method,group=name,**meta49([bank[i]for i in k]),passed=count,input=int(input0[q].sum()),common=int((input0[q]&t[q]).sum()),
                six=int((t[q]&(old['top'][q]==gold[q,None]).all(1)).sum()),expect=float((both.sum(1)[q]/sz[q]).sum()),p=float((1+(null>=count).sum())/(1+len(perm))))
            rows.append(summary49(desc,group(f[q],g[q]),dict(both=t[q],overRaw=t[q]*1.-base[q],overInput=t[q]*1.-input0[q],
                rank0=rates[0][q],rank12=rates[1][q],rank20=rates[2][q],lift=rates[1][q]-rates[0][q],overRaw12=rates[1][q]-baseacc[q],chance=1/sz[q])))
            out[name+'Mask']=q
        for i in np.flatnonzero(t&elig['changed']):
            members.append(dict(method=method,names=bank[i]['names'],size=sz[i],code=bank[i]['code'],strict=elig['strict'][i],
                color=gold[i],answers=old['top'][i].tolist(),input=input0[i]))
    for n0,v in [('relative',rows),('members',members)]:check41(d,n0+'.csv',v,store)
    pack(d,'matrices.npz',out,store)
    print('cases',len(members))
if __name__=='__main__':
    calc(protocol('relative',dict(SPEC53,posthoc='Only two changed-epithet strict matches differed in word ending. Use first five letters and no character trigrams between epithets and common vs scientific. Within-genus center unit vectors by name type and prompt via stored Gram then normalize again. Exact same test for input, raw, 12, 20. With two competitors centered directions are opposite by construction. Separate >=4 competitors, relative vs raw, stable both layers, 20000 same permutations. This is an external readout using known genus and roster. No claim of internal subtraction.'),['natural','identity','relative'],['identity','natural','material']),run)
