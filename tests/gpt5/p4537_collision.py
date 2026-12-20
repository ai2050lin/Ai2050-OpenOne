"""Which conflicts already happen under the same name register and question order?"""
import p4524_base
from p4537_contrast import *
D37=R37/'collision'
RULE37=dict(rule=SPEC37['diagnosis'],design='Matched prompts on both sides. Count a collision only if the same singleton support occurs on both sides of the reference split. Same cell means same name type AND order. Compare retaining both orders per name, both names per order, and no white or yellow on either side. Repeat after allowing any incomplete prefix to count as any hue. Summarize each genus equally with 4000 family bootstrap draws. Groups reuse many species. Strictly descriptive. No selection of cases by answers.',
 comparison='Attribution by exhaustive disjoint cases. Same cell > only after combining two question orders within a name > only across registers > no forced collision. For controls compare collision and reference joint accuracy with and without cross-name compatibility. Do not interpret conflicting necessary first tokens as internal knowledge states.')
def collision37(q,log):
    frames=frames37();m=panel28(M34);anc=panel28(C37);g=m['gen'];f=m['family'];Y=1<<m['gold']
    rows=[];cases=[];panel={};white=bit37('white');yellow=bit37('yellow')
    for method,V in prompts37().items():
        if method=='original':continue
        Z=np.where((V&(V-1))==0,V,0)
        for h,(scope,(a,l))in enumerate(frames.items()):
            i=a[:,0];j=a[:,l];x=Y[i];y=Y[j]
            left=np.bitwise_or.reduce(Z[a[:,:l]],1);right=np.bitwise_or.reduce(Z[a[:,l:]],1)
            ref=(V[a]&Y[a,None])>0
            def metrics(cols):
                shared=np.bitwise_or.reduce(left[:,cols],1)&np.bitwise_or.reduce(right[:,cols],1)
                return shared,ref[:,:,cols].all((1,2))
            allc,hit=metrics([0,1,2,3]);raw=anc[method+scope]
            need(np.array_equal(allc,raw[:,3])and np.array_equal(hit,raw[:,0]==0),'full')
            same=np.bitwise_or.reduce(left&right,1)
            vals=dict(forced=allc!=0,sameCell=same!=0,white=allc&white>0,whiteInCell=same&white>0,
                      outsideWY=allc&~(white|yellow)>0,reference=hit,possible=raw[:,2]==0,
                      anchored=raw[:,1]==0,minWrong=raw[:,2].astype(float))
            tab={}
            for key,cols in [('taxon',[0,1]),('alias',[2,3]),('nameFirst',[0,2]),('partFirst',[1,3]),
                                ('taxNP',[0]),('taxPN',[1]),('aliasNP',[2]),('aliasPN',[3])]:
                clash,rightAnswer=metrics(cols);tab[key]=clash
                vals[key]=clash!=0;vals[key+'Hit']=rightAnswer
            within=(tab['taxon']|tab['alias'])>0
            vals.update(withinName=within,bothNames=vals['taxon']&vals['alias'],aliasMinusTax=vals['alias'].astype(float)-vals['taxon'],
                orderOnly=(same==0)&within,acrossOnly=~within&(allc!=0),neither=allc==0,
                noEvidence=raw[:,4]>0,onlyMissing=(raw[:,4]>0)&(allc==0))
            need(np.array_equal(vals['forced'].astype(int),vals['sameCell'].astype(int)+vals['orderOnly']+vals['acrossOnly']),'partition')
            panel[method+scope]=np.stack([same,tab['taxon'],tab['alias'],allc],1)
            for filt,mask in [('all',np.ones(len(a),bool)),('noWY',((x|y)&(white|yellow))==0),
                              ('noWhite',((x|y)&white)==0),('oneWhite',((x|y)&white)!=0)]:
                if not mask.any():continue
                genus,index,gi=np.unique(g[i[mask]],return_index=True,return_inverse=True)
                family=f[i[mask][index]];W=draw14(family);W/=W.sum(1,keepdims=True)
                n=np.bincount(gi)
                per=np.stack([np.bincount(gi,weights=v[mask])/n for v in vals.values()],1)
                rates=W@per
                for t,(key,z)in enumerate(vals.items()):
                    row=dict(method=method,scope=scope,subset=filt,metric=key,n=int(mask.sum()),genera=len(genus),
                         families=len(set(family)),total=float(z[mask].sum()),hasEffect=int((per[:,t]>0).sum()))
                    ci21(row,'genusMean',rates[:,t]);rows.append(row)
                if filt=='all':
                    for v,gen in enumerate(genus):
                        cases.append(dict(method=method,scope=scope,genus=gen,family=family[v],n=n[v],**dict(zip(vals,per[v]))))
            log(method+scope,h+1,len(frames))
    archive20(D37,**panel)
    return dict(plan=RULE37,columns=['same cell','both orders under taxon','both orders under alias','any prompt on each side'],
        note='All collision columns are necessary failures, but do not count missing prefixes. Equal genus, then equal raw groups there. Repeated genus is not treated as replication. minWrong counts queries, other proportions except signed aliasMinusTax.'),cases,rows
if __name__=='__main__':stage37(D37,collision37,RULE37,[T37,B37,C37],['p4537_contrast.py','p4537_bound.py'])
