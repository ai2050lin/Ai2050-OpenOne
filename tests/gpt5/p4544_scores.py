"""Evaluate endpoint, source and matched directional controls. All C-present restrictions fixed before GPU."""
from p4544_base import *
def strata(m,ix,raw,has):
    for rec,ab,agg in cohorts(m,ix,raw):
        yield dict(**rec,where='all'),ab,agg
        v=ab[has[ab[:,0]]];f=m['family'][ix[v[:,0]]];g=m['genus'][ix[v[:,0]]]
        if len(set(f))>=4:
            yield dict(rec,n=len(v),where='C',genera=len(set(g)),families=len(set(f))),v,group(f,g)
def states(root,tag):
    rec=np.load(SRC/'chain/local'/(tag+'.npy'),mmap_mode='r')
    v=np.load(root/(tag+'.npy'),mmap_mode='r')
    for i in range(0,len(v),32):
        sl=slice(i,i+32)
        yield unpack(np.concatenate([rec[sl][:,[0,1,4,5]],v[sl]],axis=1))
def report(d,store,tag,ARMS,pairsVs):
    X,raw,ix,u,j,ids,end,diff,same,tok=layout42();m=X['meta'];root=D/tag/'local'
    z=np.load(root/'intervene.npz');nat=z['native'];a0=np.arange(len(ids));gold=m['gold'][ix]
    require(np.array_equal(ix,z['ix'])and np.array_equal(raw,z['raw']),'roster')
    LL={k:center(z[k][...,:11].astype(float))for k in ['native','read']}
    measures={k:measure(v)for k,v in LL.items()}
    for l in HEAD:measures['V'+str(l)]=measure(unpack(z['V'+str(l)]))
    measures['hs12']=np.concatenate([measure(x) for x in states(root,'hs12')])
    t=z['traces'].astype(float);time=z['timeline'].astype(float)
    require(np.allclose(time.sum(2),t[:,:,0],atol=2.e-4,rtol=1e-5),'A+B')
    for l in range(1,12):
        measures['C'+str(l)]=t[l-1,:,1]
        if l in [1,4,8,11]:
            measures['B'+str(l)]=time[l-1,:,1]
            measures['all'+str(l)]=t[l-1].sum(1)
    rows=[];checks=[];vs=[];pairs=[];examples=[]
    a,b,c=masks(diff,same)
    for record,ab,agg in strata(m,ix,raw,c.any(1)):
        for mode,v in measures.items():
            if mode[0] in 'BCa' and (record['reg']==0 or record['where']!='C' or record['pool']!='primary'):continue
            err,eng,proj=v[ab].mean(1).transpose(2,1,0);e=err[0];base=dict(**record,mode=mode)
            if not (agg([e])>0).all():continue
            for a,k in enumerate(ARMS):
                row=dict(**base,arm=k)
                ratios(row,agg,R=(e-err[a],e),signed=(proj[a],e),energy=(eng[a],e))
                rows.append(row)
            for a,c0 in pairsVs:
                row=dict(**base,first=ARMS[a],control=ARMS[c0]);ratios(row,agg,gain=(err[c0]-err[a],e))
                vs.append(row)
        for mode,L in LL.items():
            actions=win(L);choices=actions[ab];right=gold[ab];start=choices[:,:,0];target=choices[:,:,1]
            correct=start==right;sel=target!=start;both=correct.all(1)
            for a,k in enumerate(ARMS):
                new=choices[:,:,a];lost=correct&(start!=new)
                row=dict(**record,mode=mode,arm=k,right=int(correct.sum()),lost=int(lost.sum()),targetChanges=int(sel.sum()),
                    matched=int((sel&(new==target)).sum()),extra=int((~sel&(new!=start)).sum()),ties=int((new<0).sum()),
                    both=int(both.sum()),lostPairs=int((both&lost.any(1)).sum()),flips=int((start!=new).sum()))
                if record['pool']=='primary':
                    y=L[:,a]-L[:,0];inc=(y[a0,gold[a0^1]]-y[a0,gold])[ab]
                    ratios(row,agg,margin=(inc.mean(1),np.ones(len(ab))))
                    row['bothToward']=int((inc>0).all(1).sum())
                else:row.update(margin='',marginLo='',marginHi='',bothToward='')
                checks.append(row)
            if mode=='native' and record['where']=='all':
                for b,(s,t0)in enumerate(ab):
                    pairs.append(dict(**record,idA=ids[s],idB=ids[t0],A=right[b,0],B=right[b,1],changed=int(diff[s].sum()),
                         **{k+str(x):choices[b,x,a] for a,k in enumerate(ARMS) for x in [0,1]}))
    for n in np.flatnonzero((ids==1010)&(ids[a0^1]==4458)):
        for s in [n,n^1,n^2,n^3]:
            for i,k in enumerate(ARMS):
                y=nat[s,i]
                examples.append(dict(qid=ids[s],name=m['name'][ix[s]],gold=gold[s],arm=k,choice=win(y[:11]),
                    margin=float(y[9]-y[4]),read=float(LL['read'][s,i,9]-LL['read'][s,i,4])))
    require(len(pairs)==1498 and len(examples)==4*len(ARMS),'coverage')
    for name,z in [('effects',rows),('vs',vs),('answers',checks),('pairs',pairs),('example',examples)]:
        check41(d,name+'.csv',z,store)
    print({v['arm']:round(v['R'],3)for v in rows if v['reg']==1 and v['mode']=='native'and v['order']==0 and v['pool']=='primary' and v['where']=='all'})

if __name__=='__main__':
    from p4544_routes import SPEC,ARMS44
    comp=[(7,13),(7,6),(13,12),(4,5),(10,11),(17,18),(18,16),(17,16)]+[(7,j)for j in range(19,24)]
    calc(protocol('scores',dict(SCOPE44,inputs=SPEC,vs=[list(q)for q in comp]),['driver','routes','scores'],['routes']),lambda d,s:report(d,s,'routes',ARMS44,comp))
