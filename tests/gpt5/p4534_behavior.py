"""Color-axis, forced two-color and full original behaviors stay distinct."""
import p4524_base
from p4534_prediction import *
EPS34=1e-7
def axes34(m,Z):
    i,j=m['pair'].T;c=m['c'];d=m['d']
    def gap(ix):return Z[ix,...,c]-Z[ix,...,d]
    x=gap(i);y=gap(j)
    return np.stack([x,y],-1),x-y
def observe34(q,log):
    m=panel28(M34);u=m['U'];z=scores34(u);top=winner15(z,q)
    p=panel28(F34);gold=m['gold'];r=readcsv16(M31);Y=center34(z);R=Y-p['lexFit']
    x,D=axes34(m,Y);rx,T=axes34(m,R)
    _,old=samples29();need(np.array_equal(z[:164],old['obs'][:164,[0,2]]),'primary triple')
    prior={k['code']:k for k in meta28()}
    for t,v in enumerate(r[:1776]):
        f=prior[v['code']]
        need(f['taxon']==m['names'][t,0]and f['alias']==m['names'][t,1]and f['color']==v['color']and
            (f['correct']=='True')==bool((top[t]==gold[t]).all()),'bank reference')
    log('reference',1,2)
    pair=m['pair'];i,j=pair.T;diff=gold[i]!=gold[j];hit=top==gold[:,None,None]
    order=(D>EPS34).all(2);res=(T>EPS34).all(2)
    absolute=((x[...,0]>EPS34)&(x[...,1]<-EPS34)).all(2)&diff[:,None]
    both=(hit[i]&hit[j]).all(2)
    rows=[];cases=[]
    for scope in book(M34)['scopes']:
        mask=m['scope_'+scope]
        for label,cols in [('taxon',[0]),('alias',[1]),('all',[0,1])]:
            def tally(M):return int((mask&M[:,cols].all(1)).sum())
            pos=mask&both[:,cols].all(1)
            rows.append(dict(scope=scope,view=label,n=int(mask.sum()),ordered=tally(order),residual=tally(res),
                two=tally(absolute) if diff[mask].all()else '',actual=tally(both),actualGen=len(set(m['gen'][i[pos]])),
                actualFamily=len(set(m['family'][i[pos]])),actualSpecies=len(set(pair[pos].ravel())),
                orderedNotTwo=tally(order&~absolute)if diff[mask].all()and len(cols)==1 else ''))
    for h,(a,b) in enumerate(pair):
        row=dict(left=r[a]['code'],right=r[b]['code'],family=r[a]['family'],genus=r[a]['genus'],
             diff=bool(diff[h]),primary=bool(m['scope_primary'][h]),two=bool(absolute[h].all()),actual=bool(both[h].all()),
             orders=bool(order[h].all()),residual=bool(res[h].all()),leftTop=names16(top[a]),rightTop=names16(top[b]))
        for l,name in enumerate(['A','B']):
            for o in range(2):
                for k,arr in [('raw',D),('res',T),('left',x[...,0]),('right',x[...,1])]:
                    row[k+name+str(o)]=arr[h,l,o]
        cases.append(row)
    log('axes',2,2)
    archive20(E34,obs=z,top=top,Y=Y,R=R,x=x,D=D,rx=rx,T=T,order=order,two=absolute,both=both)
    return dict(forecast=check34(F34),limit='Scores are 11 groups. Two-color margins and D>0 are diagnostics only; actual uses original first-token rule. Same-hue ordered sign has no truth interpretation. No edit.'),cases,rows
if __name__=='__main__':stage34(E34,observe34,SPEC34['outcome'],[M34,F34],['p4534_prediction.py','p4534_features.py'])
