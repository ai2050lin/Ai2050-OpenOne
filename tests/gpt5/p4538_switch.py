"""Single-plant exact answer changes. Both register types and both orders for one species at once."""
import p4524_base
from p4538_individual import *
D38=R38/'switch'
SWITCH38=dict(reason='22 vs 45 species after rank stage. Post hoc. Decompose absolute four-query top success by within-genus preferential response and the alignment of each profile with the actual species. Same noWY pool, identical mappings for 4 questions and both estimators. Independent labels by species are not an appropriate null. Raw count, genus-balanced rate, number of hit genera, and stricter evidence requiring two distinct registered hues recovered in the same genus. No winner selection or gate change.')
def switch38(q,log):
    m=panel28(M34);u=panel28(T38)['noWYDonors'];mp=panel28(T38)['noWYMap']
    n=m['names'];z=m['gold'][u];h=m['gen'][u];g,first,ix,size=np.unique(h,return_index=True,return_inverse=True,return_counts=True)
    f=m['family'][u[first]];agg,W=weighted38(ix,f);v=panel28(O38)
    pan={};rows=[];cases=[];wins={};details={}
    for method in ['contrast','residual']:
        P=v[method+'alonePred'];constant=(P==P[:,:1,:1]).all((1,2))
        answer=np.where(constant,P[:,0,0],-1)
        ok=answer[mp]==z[None,:]
        wins[method]=ok[0];details[method]=P
        rates=np.array([ok[:,ix==k].mean(1)for k in range(len(g))]).T
        expected=np.array([(answer[ix==k,None]==z[None,ix==k]).mean()for k in range(len(g))])
        distinct=np.zeros((len(mp),len(g)),int)
        for k in range(len(g)):
            for col in np.unique(z[ix==k]):distinct[:,k]+=ok[:,(ix==k)&(z==col)].any(1)
        pan[method]=np.stack([ok.sum(1),rates.mean(1),(distinct>=1).sum(1),(distinct>=2).sum(1)],1)
        pan[method+'Per']=rates[0]-expected
        pan[method+'Expected']=expected
        log(method,len(mp),len(mp))
    pan['difference']=pan['residual']-pan['contrast']
    pan['differencePer']=pan['residualPer']-pan['contrastPer']
    pan['differenceExpected']=pan['residualExpected']-pan['contrastExpected']
    for method in ['contrast','residual','difference']:
        T=pan[method];expected=pan[method+'Expected']
        row=dict(method=method,expectedCount=size@expected,expectedRate=expected.mean())
        summarize38(row,'excess',W@pan[method+'Per'])
        for k,key in enumerate(['count','balanced','genera','atLeastTwoHues']):
            value=T[:,k];p=float((value>=value[0]-1.e-10).mean())
            row[key]=value[0];row[key+'Null']=value[1:].mean();row[key+'P']=p;row[key+'Adj12']=min(1.,12*p)
        rows.append(row)
    def desc(j):return inv.HUES[j] if j>=0 else '?'
    for k,x in enumerate(u):
        a,b=wins['contrast'][k],wins['residual'][k]
        cases.append(dict(index=x,genus=h[k],name=n[x,0],alias=n[x,1],registered=desc(z[k]),
            status=('kept' if a else 'added') if b else ('lost' if a else 'neither'),
            **{method:' '.join(map(desc,values[k].ravel()))for method,values in details.items()}))
    archive20(D38,**pan)
    return dict(spec=SWITCH38,change={s:sum(t['status']==s for t in cases)for s in ['kept','added','lost','neither']}),cases,rows
if __name__=='__main__':stage38(D38,switch38,SWITCH38,[O38,T38],['p4538_individual.py','p4538_restricted.py','p4538_rank.py','p4538_pairs.py'])
