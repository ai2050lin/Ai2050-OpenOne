"""Cross-model eligibility, direction-vs-use diagnostics. No refitting."""
from p4746_score import *
def joint():
    by={tag:np.load(R/tag/'metrics.npz')for tag in MODELS}
    shared={key:np.logical_and.reduce([m[key]for m in by.values()])for key in by['qwen'].files if key.startswith('mask_')}
    both=shared['mask_dual'];samedual=both&both[np.arange(len(both))^7]
    qualified=samedual&samedual[np.arange(len(both))^5]
    shared.update(mask_jointSame=samedual,mask_jointBothControls=qualified,mask_jointHard=shared['mask_clean']&shared['mask_known'])
    out={};details={}
    for tag,m in by.items():
        d=R/tag;doc=read(R/f'{tag}.json');rows=doc['rows'];gold=m['labels']
        ok=m['winners']==gold;T=np.load(d/'main.npz')['tokens'][:,:,0]==m['fullgold']
        l=np.load(d/'live.npz');e=np.load(d/'early.npz')
        active=np.isin(l['blocks'],windows[tag][0]);arr=l['delta']
        energy=np.einsum('ijk,ijk->ij',arr,arr,dtype=float)
        delta=arr[active].sum(0,dtype=float)
        u=geom6(delta)
        ii=np.arange(len(gold));sub=m['sub'];Y=m['costs']
        # Comparing alternate donors that agree BOTH in nominal flower color and season.
        available=m['mask_dual'];test=available&available[ii^7]
        new=dict(qualifiedSelfSame=test,qualifiedBoth=test&available[ii^5])
        masks={**{k[5:]:v for k,v in shared.items()},**new}
        out[tag]={}
        for k,x in masks.items():
            if not k.startswith('qualified')or x.any():
                out[tag][k]=dict(behavior=behavior(ok,x),full=behavior(T,x))
        subsets={k[5:]:m[k]for k in m.files if k.startswith('mask_')}
        subsets.update(new,allCorrect=shared['mask_known'],allHard=shared['mask_jointHard'],allDual=both)
        extra={}
        for name,x in subsets.items():
            if not x.any():continue
            means=lambda y:y[x].mean(0)
            bas,att,mlp,end=[means(m[k][:,0])for k in ['noHistory8','att8','mlp8','natural8']]
            a=(att-bas+end-mlp)/2;b=end-bas-a
            costs=Y[:,x].mean(1)
            denom=costs[1];q=x[sub]
            extra[name]=dict(n=int(x.sum()),U_shapley=[bas,att,mlp,end,a,b,end+bas-att-mlp],
                energy=[float(energy[z][:,x].sum(0).mean())for z in [active,~active]],
                writeU=means(u).tolist(),crossName=[means(cos(delta,delta[ii^i]))for i in (1,5,7)],
                losses=costs.tolist(),relative=(1-costs/denom).tolist(),sub=int(q.sum()),
                deepU=m['subU'][:,q,0].mean(1).tolist()if q.any()else None)
        rows_check=read(R/f'{tag}.json')['rows']
        for i in range(N,N+424):
            assert rows_check[i]['name']==rows_check[i+424]['name']
            assert rows_check[i]['gold']==rows_check[i^5]['gold']and rows_check[i]['gold']==rows_check[i^7]['gold']
            assert gold[i+424]==gold[(i+424)^7] and gold[i+424]!=gold[(i+424)^5]
        prefix=[]
        for j in (0,8,14):
            a=e['h'+str(j)][0]
            prefix.append(float(np.max(abs(a[N:N+424]-a[N+424:]))))
        assert max(prefix)<.001,prefix
        idx=np.arange(N,N+424)
        readout={str(f):float(cos(delta[idx],delta[(idx^f)+424]).mean()) for f in (0,1,5,7)}
        details[tag]=dict(identicalNamePrefix=prefix,crossAttrCos=readout,subsets=extra)
        print(tag,'dual species',int(available.sum())//2,'qualified controls',int(test.sum())//2,'triple',int(both.sum())//2)
    write(R/'joint.json',out);write(R/'decomposition.json',details)
if __name__=='__main__':joint()
