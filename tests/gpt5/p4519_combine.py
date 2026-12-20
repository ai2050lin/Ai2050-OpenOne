"""Exploratory two-stage retrieval, with no taxon group or color label for ranking."""
from p4519_readers import *
C19=BASE19/'combine'
def combine19(q,log):
    m,p,h,tr,te=addresses19()
    a=np.load(A19/'local/panel.npz')
    v=B17(np.load(D19/'gqa.npz')['v']).astype(float)
    mask=a['mask'][:,1];n=mask.sum(1,keepdims=True)
    V=np.einsum('ij,ijk->ik',mask,v)/n
    for root in [DG,OD,RD,D16]:files15(root,['hs27.npy'])
    base=raw17(m,np.array([r['j']for r in p]),27).astype(float)
    heads=act18(29)[0][:,[14,10]].reshape(len(p),-1).astype(float)
    def centered(x,ids,train):
        t=x[ids]-x[train].mean(0)
        return t/np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1.e-20)
    gold={j:i for i,j in enumerate(te)};rows=[];summary=[];store={};pool=None
    for count,(role,ix,idx,side) in enumerate(sets19(m,p,h,te)[:3]):
        frames=[]
        for d in [0,1]:
            def cos(x):
                l=centered(x,idx[:,d],h[tr,side,d]);r=centered(x,h[te,1-side,1-d],h[tr,1-side,1-d])
                return l@r.T
            early,head,mean=cos(base),cos(heads),cos(V)
            dct=dict(hs27=early,heads=head,equal=mean)
            for tag,left in [('early',early),('head',head)]:
                # Top five by source only, no oracle group and no use of other evaluation queries.
                support=np.argsort(-left,axis=1,kind='stable')[:,:5]
                a0=np.full_like(left,-np.inf)
                np.put_along_axis(a0,support,np.take_along_axis(mean,support,axis=1),1)
                dct[tag+'5']=a0
                dct[tag+'Mean']=(left+mean)*.5
            frames.append(np.stack(list(dct.values()),1))
        methods=list(dct);sims=np.stack(frames,2)
        if pool is None:pool=methods
        need(pool==methods,'method')
        top=sims.argmax(-1);best=sims.max(-1)
        tie=(sims==best[...,None]).sum(-1)
        truth=np.array([gold[v]for v in ix])
        hit=((top==truth[:,None,None])&(tie==1))
        need(np.all(tie==1),'unique top')
        for j,i in enumerate(ix):
            for w,tag in enumerate(methods):
                a,b0=h[np.array(te)[top[j,w]],[1-side,1-side],[1,0]]
                rows.append(dict(group=role,taxon=m['a'][i]['taxon'],method=tag,name=p[idx[j,0]]['name'],
                    NP=p[a]['name'],PN=p[b0]['name'],hitNP=bool(hit[j,w,0]),hitPN=bool(hit[j,w,1])))
        store[role]=hit
        score,n0,ng,nf=ratings19(ix,m,hit.mean(-1))
        for j,tag in enumerate(methods):
            stat=ci17(score[:,j]);gain=ci17(score[:,j]-score[:,0])
            summary.append(dict(group=role,method=tag,n=n0,genera=ng,families=nf,top=stat[0],lo=stat[1],hi=stat[2],vsEarly=gain[0],diffLo=gain[1],diffHi=gain[2]))
        log(role,count+1,4)
    # External correctness used for evaluation only. Confirm both name directions and both layout directions.
    both=store['science'].all(-1)&store['common'].all(-1)
    meta=readcsv16(I18)
    pairs=np.load(I18/'local/panel.npz')['ij']
    need(all(m['a'][i]['taxon']==r['A']and m['a'][j]['taxon']==r['B']for (i,j),r in zip(pairs,meta)),'pair ids')
    selected=[v for v,r in enumerate(meta)if r['evaluate']=='True']
    u,v=np.vectorize(gold.__getitem__)(pairs[selected]).T
    joint=both[u]&both[v]
    stable=np.array([meta[i]['stable']=='True'for i in selected])
    strict=np.array([meta[i]['strict']=='True'for i in selected])
    base0={tag:dict(species=int(both[:,j].sum()),pairs=int(joint[:,j].sum()),stable=int(joint[stable,j].sum()),
                   strict=int(joint[strict,j].sum()))for j,tag in enumerate(methods)}
    archive19(C19,**store,te=np.array(te),pairIndex=np.array(selected),both=both,joint=joint)
    return dict(all=len(te),pairs=len(u),stable=int(stable.sum()),strict=int(strict.sum()),joint=base0,
        warning='Mutual identification only, neither protection nor a model intervention. No post-hoc threshold.'),rows,summary
if __name__=='__main__':
    stage19(C19,combine19,dict(common=SPEC19,posthoc='Motivated by the high conditional but weak global performance of equal name V. Shortlist five candidates by hs27 or H14+H10 and order by V, or average both cosine similarities equally. No genus or answer known, no gallery label for ranking. Both directions and both forms, count all same-color pairs separately. No claims of a pass.'),[V19,A19,L19],['p4519_lookup.py','p4519_attention.py','p4519_readers.py'])
