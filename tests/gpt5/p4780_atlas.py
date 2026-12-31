"""Native atlas extension. Separate order manipulations, signed writes and effects."""
from p4780_stats import *
import p4780_stats as d
def main():
    d.load()
    con=read(R/'conclusion.json')
    positions=[]; changes=[]; links=[]; pairs=[]; reversals=[]
    for st,names0 in sources.items():
        i=a[d.valid&(style==st)]
        g=con['groups'][st]['both']
        co=dict(style=st,qualified=g['eligibility'])
        for h,(l,b)in heads.items():
            for k,r in enumerate(regions):
                if k in (1,2,3)and 'HDF'[k-1]not in names0:continue
                mass=d.mass[h][:,0,k];v=d.proj[h][:,0,k]
                positions.append(dict(**co,block=l,head=h,region=r,meanMass=mass[i].mean(),meanWrite=v[i].mean(),
                   meanAbsWrite=abs(v[i]).mean(),**{kind+x:np.mean(2*(2*rank[x][i]-1)*arr[i])if x in names0 else '' for x in 'HDF'for kind,arr in [('deltaWrite',v),('deltaMass',mass)]}))
        for x in names0:
            ef=g['sources'][x]
            a0=i[rank[x][i]==0];a1=a0^2**(len(names0)-names0.index(x))
            assert np.all(rank[x][a1]==1)
            u0=d.U[a0,0];u1=d.U[a1,0]
            negpos=(u0<0)&(u1>0);posneg=(u0>0)&(u1<0)
            assert abs((u1-u0).mean()-ef['up']['clean'][0])<1e-7
            reversals.append(dict(**co,source=x,pairs=len(a0),negPos=negpos.sum(),posNeg=posneg.sum(),
                noChange=(~(negpos|posneg)).sum(),bothCorrect=(d.hit[a0,0]&d.hit[a1,0]).sum(),
                firstOnly=(d.hit[a0,0]&~d.hit[a1,0]).sum(),secondOnly=(~d.hit[a0,0]&d.hit[a1,0]).sum()))
            for m,n in zip(a0,a1):
                pairs.append(dict(style=st,source=x,first=m,second=n,up1=d.U[m,0],up2=d.U[n,0],
                   margin1=d.m[m,0],margin2=d.m[n,0],right1=d.hit[m,0],right2=d.hit[n,0]))
            for k,b in enumerate(arms):
                u,lo,hi=ef['up'][b];f=2*(2*rank[x]-1)
                change=ci(f*(d.U[:,0]-d.U[:,k]),i,3 if st=='full'else 1)
                changes.append(dict(**co,source=x,arm=b,delta=u,lo=lo,hi=hi,loss=change[0],lossLo=change[1],lossHi=change[2],
                    ok=d.hit[i,k].sum(),n=len(i),margin=d.m[i,k].mean(),error=d.E[i,k].mean()))
            for h,(l,b)in heads.items():
                t=j(x+h);p=j('keep'+h)
                links.append(dict(**co,source=x,block=l,head=h,delta=ef['up']['clean'][0],cutSingle=ef['up'][x+h][0],
                    cutThree=ef['up'][x][0],allOff=ef['up']['all'][0],spareOne=ef['up']['keep'+h][0],
                    lost=ef['single'][h][0],lo=ef['single'][h][1],hi=ef['single'][h][2],
                    netCorrectSingle=int(d.hit[i,t].sum()-d.hit[i,0].sum()),
                    netCorrectSpare=int(d.hit[i,p].sum()-d.hit[i,j('all')].sum())))
    for name,v in [('positions',positions),('order',changes),('heads',links),('pairs',pairs),('reversals',reversals)]:
        table(name+'.csv',v)
    z=j('fixGU');cut=j('all')
    ex={}
    for st in sources:
        i=a[d.valid&(style==st)]
        ex[st]={k:i[v[i]].tolist()for k,v in [('rescue',~d.hit[:,cut]&d.hit[:,z]),('newError',d.hit[:,cut]&~d.hit[:,z]),
            ('failed',~d.hit[:,cut]&~d.hit[:,z]),('intactUpFlip',(d.U[:,0]*d.U[:,cut]<0)&d.hit[:,0]&d.hit[:,cut])]}
    write(release/'llama.json',dict(run=run,parent=dict(path='../p4779/llama.json',sha=sha(base/'p4779/llama.json')),
        model=doc['model'],evidence={k:sha(R/k) for k in ['verified.json','seal.json','audit.json','main/done.json','main/arms.json','case_results.jsonl','conclusion.json']},
        trace='last prompt token, first output, zero-based, per region weighted V before O to Up numerator, raw Up before product, product before down_proj',
        controls=[2496,'opposite','equalO','renormalize'],nodes=['B15/H8','B17/H24','B17/H27','B18/10857'],
        ledger={st:dict(eligible=g['both']['eligibility'],recovery=g['both']['rescue']['passTest'],
          sources={k:dict(direct=v['reduced'],behavior=v['behavior'])for k,v in g['both']['sources'].items()})for st,g in con['groups'].items()},
        cases=ex))
    print(run,len(positions),len(changes),len(pairs))
if __name__=='__main__':main()
