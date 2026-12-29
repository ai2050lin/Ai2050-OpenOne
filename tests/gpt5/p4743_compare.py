"""Exploratory mechanism comparisons and intersections. No parameter selection."""
from p4743_score import *
def compare():
    data={}
    for tag in MODELS:
        doc,L,e,s=dataset(tag)
        maskset,hit,free=masks(tag,doc,L,s)
        data[tag]=(L,maskset)
    both=np.logical_and.reduce([x['ownGroup']for _,x in data.values()])
    paired=np.logical_and.reduce([x['ownPair']for _,x in data.values()])
    nonoverlap=np.logical_and.reduce([x['clean']for _,x in data.values()])
    strict=np.logical_and.reduce([x['ownFree']for _,x in data.values()])
    plant=maskset['plant']
    parts=dict(daily=both&~plant,plant=both&plant,group=both,groupClean=both&nonoverlap,
             pair=paired,pairDaily=paired&~plant,pairPlant=paired&plant,pairPlantGenus=paired&maskset['plantGenus'],
             strict=strict,all=plant|~plant,allDaily=~plant,allPlant=plant)
    write(R/'common.json',{k:np.where(m[::8])[0].tolist() for k,m in parts.items()})
    metrics={}
    for tag,(L,m)in data.items():
        nat=L['free_own'];omit=L['free_omit'];target=nat-omit
        metrics[tag]={}
        for key,sel in parts.items():
            if not sel.any():continue
            den=mse(target[sel]).mean()
            def skill(y):return 1-mse(y[sel]-nat[sel]).mean()/den
            def winOk(y):return int((win(y[sel])==win(nat[sel])).sum())
            d={k:skill(L[k])for k in ['free_alias','free_third','free_reverse','free_half','g_alias','g_third','g_own','first_alias','last_alias','u_alias','both_alias']}
            d.update(n=int(sel.sum()),ref=den,ind=(skill(L['free_ind'])+skill(L['free_indrev']))/2,
                     before=winOk(omit),after=winOk(L['free_alias']),gWin=winOk(L['g_alias']))
            d['gateChange']=d['free_alias']-d['g_alias']
            d['interaction']=d['free_alias']-d['first_alias']-d['last_alias']+d['g_alias']
            d['selective']=d['gateChange']-(d['free_third']-d['g_third'])
            d['gateUp']=d['free_alias']-d['g_alias']-d['u_alias']+d['both_alias']
            a=target[sel]
            def parts1(prefix):
                t=response(a,(L[prefix+'_alias']-omit)[sel])
                u=response(a,(L[prefix+'_third']-omit)[sel])
                return (t-u).mean(0)[1:3]/den
            p,en=parts1('free')-parts1('g')
            d.update(align=2*p,energy=-en)
            assert abs(d['selective']-(2*p-en))<1e-8
            y=(L['free_alias']-omit)[sel]
            g=(L['g_alias']-L['g_omit'])[sel]
            d.update(gNorm=mse(g).mean()/mse(y).mean(),gProjection=dot(y,g).sum()/dot(y,y).sum(),
                     gCos=cos(y,g).mean(),gOrth=mse(g-y*(dot(g,y)/np.maximum(dot(y,y),1e-15))[:,None]).sum()/mse(g).sum())
            metrics[tag][key]=d
        for k in ['all','daily','plant']:
            if k in metrics[tag]:
                v=metrics[tag][k]
                print(tag,k,v['n'],*[round(v[j],4)for j in ['free_alias','free_third','ind','g_alias','g_third','align','energy']])
    write(R/'cross.json',metrics)
if __name__=='__main__':compare()
