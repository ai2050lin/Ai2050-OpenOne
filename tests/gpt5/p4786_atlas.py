"""Trace lexical to final representations. Group interventions do not label individual units."""
from p4786_stats import *
import csv
def norm(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
def matrix(x):
    a=idx[(col('split')=='fit')&~second&(task==1)]
    classes=sorted(set(cl[a]))
    test=idx[novel&second&(task==1)&np.isin(cl,classes)]
    raw=x[a];m=raw.mean(0)
    centers=norm(np.stack([raw[cl[a]==c].mean(0)for c in classes])-m)
    # Independent wording: no centering on recipients.
    sim=norm(x[test]-m)@centers.T
    acc=(cl[test]==np.array(classes)[np.argmax(sim,axis=1)])
    return dict(n=len(test),correct=int(acc.sum()),classes=len(classes),accuracy=mean(acc))
def signals(tag):
    p,doc,raw,top,ok,q,L=check(tag);D=doc['model']['blocks'];b=D-4
    gr=np.load(p/'groups.npz');units=np.load(p/'units.npz')
    lookup={k:i for i,k in enumerate(units['ids'])}
    groups=[*gr['groups'],gr['shared']]
    def writecsv(f,rows):
        with f.open('w',encoding='utf-8-sig',newline='')as h:
            w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    data=[];path=[];means=[]
    routes=np.load(p/'route.npy',mmap_mode='r')
    for j in range(D):
        for a in range(3):
            ii=idx[novel&second&q&(task==a)]
            if not len(ii):continue
            direction=routes[j,ii]
            mu=direction.mean(0)
            for h,row in enumerate(mu):
                path.append(dict(model=tag,block=j,head=h,attribute=names[a],n=len(ii),mass=row[0],nameVNorm=row[3],totalNorm=row[5],signedDot=row[6]))
    writecsv(atlas/(tag+'_heads.csv'),path)
    clean=units['clean'];cut=units['cut']
    for gi,group in enumerate(groups):
        for rank,u in enumerate(group):
            k=lookup[u]
            for a in range(3):
                ii=idx[novel&second&q&(task==a)]
                if not len(ii):continue
                g,v=clean[:,ii,k];gc,vc=cut[:,ii,k]
                dg=(g-gc)*(v+vc)/2;dv=(v-vc)*(g+gc)/2
                assert np.allclose(dg+dv,g*v-gc*vc,atol=.001,rtol=.001)
                data.append(dict(model=tag,block=b,unit=u,group=(names+['共有候选'])[gi],rank=rank+1,
                  attr=names[a],n=len(ii),rmsDown=gr['rms'][u],meanGate=g.mean(),meanUp=v.mean(),
                  meanZ=np.mean(g*v),sdZ=np.std(g*v),gateShift=dg.mean(),upShift=dv.mean(),
                  gateAbs=abs(dg).mean(),upAbs=abs(dv).mean(),maxAbsRow=ii[abs(g*v).argmax()],minAbsRow=ii[abs(g*v).argmin()]))
    writecsv(atlas/(tag+'_units.csv'),data)
    for j in read(p/'audit.json')['points']:
        x=np.load(p/f'h{j}.npy',mmap_mode='r')
        means.append(dict(layer=j,name=matrix(x[0]),last=matrix(x[1])))
    # Category query and one other query for exactly the same objects, first form vs second.
    # Compare within-class objects after equal-length matching; do not call a lexical hit semantic.
    def align(x):
        byName={r['name']:r['id']for r in rows if r['split']=='new' and r['task']==1 and r['f']==0}
        length=np.array([len(r['N'])for r in doc['rows']])
        res=[]
        for a in [0,2]:
            ix=[int(i) for i in idx[novel&second&(task==a)]if rows[i]['name']in byName]
            y=np.array([byName[rows[i]['name']]for i in ix])
            ref=norm(x[y]-x[y].mean(0))
            query=norm(x[ix]-x[ix].mean(0));s=query@ref.T
            ok=(cl[y,None]==cl[y][None])&(length[y,None]==length[y][None])
            valid=ok.sum(1)>1
            z=np.arange(len(ix))
            res.append(dict(task=a,n=int(valid.sum()),same=mean(s.diagonal()[valid]),
                       wrong=mean(((s*ok).sum(1)-s.diagonal())[valid]/(ok.sum(1)[valid]-1)),
                       win=mean((np.where(ok,s,-2).argmax(1)==z)[valid]),chance=mean(1/ok.sum(1)[valid])))
        return res
    paired={str(j):align(np.load(p/f'h{j}.npy',mmap_mode='r')[1]) for j in read(p/'audit.json')['points'] if j}
    paired['units']=align(units['z'][:,[lookup[k]for k in gr['shared']]])
    # Held-out responses of all three attributes under each ablation.
    ids=[g.tolist()for g in groups]
    match=[len(set(ids[i])&set(ids[j]))for i,j in [(0,1),(0,2),(1,2)]]
    info=dict(model=tag,block=b,groups=ids,overlap=match,controls=gr['control'].tolist(),layers=means,cross=paired,
              source=str(p.relative_to(ROOT)),run=sha(p/'plan.json'),lock=sha(p/'groups.npz'),checks=read(p/'audit.json')['peak'])
    write(atlas/(tag+'.json'),info)
    print(tag,match,[(round(i['name']['accuracy'],3),round(i['last']['accuracy'],3))for i in means],flush=True)
if __name__=='__main__':
    atlas.mkdir(parents=True,exist_ok=True)
    for tag in sys.argv[1:] or MODELS:signals(tag)
