"""Freeze native coordinates; measure geometry separately from behavior. Never select a group from the test activations."""
from p4792_stats import *
def normalize(X):
    x=X.astype(float);x-=x.mean(0)
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-10)
def mapone(tag):
    p=R/tag;doc=read(R/(tag+'.json'));block=doc['model']['blocks']-4
    tr=np.load(p/'trace.npz');keep=list(tr['keep']);z=tr['z0'].astype(float)
    data=blocks(p);locked=np.load(old/tag/'lock.npz');oldpanel=read(old/'panel.json')
    atlas.mkdir(exist_ok=True,parents=True)
    units=[];rel=[];writes=[];counts=[];details=[]
    for a in (0,2):
        labels=[v for v,h in doc['groups'].items()if h['task']==a];rr=[r for r in rows if r['task']==a]
        freq=collections.Counter(k for v in labels for k in doc['groups'][v]['units'])
        pair=[(k,j)for k,x in enumerate(rr)for j,y in enumerate(rr) if k!=j and x['value']==y['value']]
        counts.append(dict(task=a,unique=len(freq),memberships=sum(freq.values()),most=freq.most_common(8)))
        for v in labels:
            grp=doc['groups'][v]
            same=np.array([r['id']for r in rr if r['value']==v])
            other=np.array([r['id']for r in rr if r['value']!=v])
            col=locked['read'][next(i for i,j in enumerate(locked['fit'])if oldpanel[j]['value']==v)]
            for role in ('units','ctrl'):
                for k,n in enumerate(grp[role]):
                    id=keep.index(n);line=dict(model=tag,block=block,task=a,value=v,role=role,rank=k+1,unit=n,memberships=freq[n],
                          fitScore=grp['score'][k]if role=='units'else None,readProjection=col[n],n=len(same))
                    for f in (0,1):
                        t=z[:,2*same+f,id];base=z[2,2*other+f,id].mean()
                        line.update({key+str(f):m for key,m in dict(gate=t[0].mean(),up=t[1].mean(),z=t[2].mean(),sd=t[2].std(),relative=t[2].mean()-base,
                            signPositive=int(sum(t[2]>0)),aligned=(t[2].mean()-base)*col[n]).items()})
                    units.append(line)
            ids=[keep.index(n) for n in grp['units']]
            for row in same:
                for f in (0,1):
                    s=2*row+f;x=data[s]
                    for k,n in enumerate(grp['units']):
                        g,u,h=z[:,s,ids[k]]
                        writes.append(dict(seq=s,row=row,form=f,task=a,name=rows[row]['name'],value=v,unit=n,gate=g,up=u,z=h,read=h*col[n]))
        seq=np.array([2*r['id']for r in rr]);labels=np.array([r['value']for r in rr])
        ok=np.array([eligible(data[i]['natural'])and eligible(data[i+1]['natural'])for i in seq])
        pop=[(x,'all')for x in [np.ones_like(ok)]]+[(ok,'qualified')]
        for mask,scope in pop:
            s=seq[mask];v=labels[mask]
            if len(v)<2:continue
            same=v[:,None]==v[None,:];diff=~same;np.fill_diagonal(same,False)
            noun=[set(doc['seq'][i][k]for k in doc['spans'][i])for i in s]
            noun2=[set(doc['seq'][i+1][k]for k in doc['spans'][i+1])for i in s]
            dis=np.array([[not bool(x&y)for y in noun2]for x in noun])
            for name,X in [(k+str(j),tr[f'h{j}'][which])for j in (0,8,14,block)for which,k in enumerate(['name','end'])]+[(r,z[2][:,sorted({keep.index(k)for v,h in doc['groups'].items()if h['task']==a for k in h[r]})])for r in ('units','ctrl')]:
                sim=normalize(X[s])@normalize(X[s+1]).T
                for match in (False,True):
                    left=same&dis if match else same;right=diff&dis if match else diff
                    used=(left.sum(1)>0)&(right.sum(1)>0)
                    if not used.any():continue
                    m=lambda q:float(((sim*q).sum(1)[used]/q.sum(1)[used]).mean())
                    rel.append(dict(model=tag,task=a,scope=scope,location=name,noNounOverlap=match,n=int(used.sum()),sameObject=float(np.diag(sim)[used].mean()),sameValue=m(left),other=m(right),difference=m(left)-m(right)))
    for x in counts:
        u=[v for v in units if v['task']==x['task'] and v['role']=='units']
        x['bothPositive']=sum(bool(v['aligned0']>0 and v['aligned1']>0) for v in u)
    save(atlas/(tag+'_units.csv'),units);save(atlas/(tag+'_natural.csv'),writes);save(atlas/(tag+'_relations.csv'),rel)
    print(tag,counts)
    print([(x['task'],x['location'],x['n'],round(x['difference'],3))for x in rel if x['scope']=='all'and x['noNounOverlap']])
    write(p/'map.json',counts)
if __name__=='__main__':
    for tag in sys.argv[1:]or MODELS:mapone(tag)
