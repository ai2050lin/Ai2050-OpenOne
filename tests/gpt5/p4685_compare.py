"""Explore wording ambiguity and cross-wording alignment. No training, panels separated."""
from p4685_metrics import *
def compare(tag):
    root=B/(tag[0]+'c')
    for f,h in read(root/'done.json').items():assert sha(root/f)==h
    extra=read(B/f'{tag}_extra.json')
    doc,z,src,dst=load(tag)
    a={k:info(v,src,dst)for k,v in z.items()}
    y=np.load(B/f'{tag}_extrapred.npy')
    src2,dst2=col(extra,'source'),col(extra,'goal')
    u={k:info(v.astype(float),src2,dst2)for k,v in np.load(root/'arms.npz').items()}
    parent=col(extra,'parent')
    assert np.all(src2==src[parent])and np.all(dst2==dst[parent])
    test=info(y[:,3:14],src2,dst2)
    effect=np.stack([u['111']['margin']-u[k]['margin'] for k in ('011','101','110')],1)
    before=a['000']['win'][parent^1]==src[parent^1]
    after=a['000']['win'][parent]==src2
    hit=u['000']['win']==src2
    res={}
    odd=col(extra,'variant')
    for label,mask in [('different',col(extra,'group')<24),('same',(col(extra,'group')>=24)&~col(extra,'real')),
                       ('natural',col(extra,'real')&(src2!=dst2)),('naturalSame',col(extra,'real')&(src2==dst2))]:
        for variant,kind in enumerate(['Hidden','Revealed']):
            sub=mask&(odd==variant)
            r=dict(n=int(sub.sum()),before=int(before[sub].sum()),after=int(after[sub].sum()),hit=int(hit[sub].sum()),
                bothNew=int((before&hit&sub).sum()),bothOld=int((before&after&sub).sum()),rescued=int((~after&hit&sub).sum()),
                lost=int((after&~hit&sub).sum()))
            if label=='different':
                r.update(gain=ci((hit.astype(float)-after)[sub]),mae=abs(y[sub,:3]-effect[sub]).mean(0).tolist(),
                  effect=effect[sub].mean(0).tolist(),third=int((test['third'][sub]==u['111']['third'][sub]).sum()),
                  originalPred=int((y[sub,14:].argmax(1)==src2[sub]).sum()))
            res[label+kind]=r
    ordered=col(extra,'group')<24
    # Hold the outer question fixed to "visible before"; recompute inside the difference of differences.
    main=np.load(B/tag[0]/'last.npy',mmap_mode='r')
    aux=np.load(root/'last.npy',mmap_mode='r')
    from p4685_geometry import cos,length
    sel=ordered&(odd==0)&(col(extra,'swap')==0)
    profiles=[]
    for k in range(1,41):
        j=parent[sel]
        assert all(doc[i-17]['query']==0 and doc[i-17]['role']==0 for i in j)
        def diff(h,i,step):
            return h[k,i].astype(float)-h[k,i^step]
        raw=diff(main,j-17,2)-diff(main,j-16,2)
        outer=diff(main,j^1,2)
        alt=[outer-diff(main,j,2)]+[outer-diff(aux,np.flatnonzero(ordered&(odd==v)&(col(extra,'swap')==0)),1) for v in range(2)]
        profiles.append([k,*[float(cos(raw,d).mean()) for d in alt],*[float(length(d).mean()/length(raw).mean())for d in alt]])
    res['hs_cos_norm']=profiles
    write(B/f'{tag}_clarity.json',res)
    emit(tag,'clarity',dict(parent=parent,text=col(extra,'text'),gap=col(extra,'gap'),outer=before,after=after,inner=hit,
          H=effect[:,0],R=effect[:,1],Q=effect[:,2],predH=y[:,0],predR=y[:,1],predQ=y[:,2]))
    print(tag,res['differentHidden'],res['differentRevealed'],flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:] or models:compare(tag)
