"""Trace Gate and Up in the actual GLM coordinates, retaining signed cancellations."""
from p4790_stats import *
def decomp():
    atlas.mkdir(parents=True,exist_ok=True)
    tr=np.load(R/'glm/trace.npz');z=tr['z0'];ix=[tr['keep'].tolist().index(i)for i in doc['shared']]
    a=tr['components'].astype(float);rms=tr['rms'].astype(float)
    t=a/rms[:,None];gu=tr['rawGU'].astype(float)
    tables=[];coef=[]
    blocks={'embed':[0]}
    for lo,hi in [(0,8),(8,14),(14,21),(21,29),(29,36),(36,37)]:
        for nm,v in [('Att',1),('MLP',2)]:
            if v==2 and lo==36:continue
            blocks[nm+str(lo)+'-'+str(hi-1)]=[2*j+v for j in range(lo,hi)]
    assert sorted(sum(blocks.values(),[]))==list(range(74))
    b=t.reshape(-1,74,2,9)
    for i,x in enumerate(rows):
        for f in (0,1):
            k=i*2+f
            for j,u in enumerate(doc['shared']):
                tables.append(dict(row=i,name=x['name'],form=f,seq=k,unit=u,rms=rms[k,0],rawGate=gu[k,j],silu=z[0,k,ix[j]],up=gu[k,j+9],z=z[2,k,ix[j]],**{v+nm:b[k,idx,r,j].sum()for v,idx in blocks.items()for r,nm in enumerate(['G','U'])}))
    save(atlas/'native.csv',tables)
    write(atlas/'index.json',dict(order=doc['shared'],blocks=blocks,trace=sha(R/'glm/trace.npz'),model=doc['model'],boundary='B36 of last prompt token'))
    q=read(H/'assign.json')
    for key in ('ab','bc','extras'):
        pairs=q[key]
        if not pairs:continue
        for f in (0,1):
            u,v=(np.array(pairs)*2+f).T
            # Split normalisation symmetrically into a signed numerator term and a scale change
            num=(a[u]-a[v])*(.5/rms[u]+.5/rms[v])[:,None,:]
            den=(a[u]+a[v]).sum(1)*(.5/rms[u]-.5/rms[v])
            diff=gu[u]-gu[v];assert np.max(abs(diff-num.sum(1)-den))<.02
            for name,sl in [('Gate',slice(0,9)),('Up',slice(9,18))]:
                d=diff[:,sl]
                contrib={n:num[:,idx,sl].sum(1)for n,idx in blocks.items()};contrib['RMS']=den[:,sl]
                for n,m in contrib.items():
                    coef.append(dict(pair=key,form=f,branch=name,source=n,n=len(d),share=(d*m).sum()/(d*d).sum(),rms=np.sqrt((m*m).mean()),total=np.sqrt((d*d).mean())))
    save(atlas/'origins.csv',coef)
if __name__=='__main__':decomp()
