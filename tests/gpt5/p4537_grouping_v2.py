"""Can forced singleton answers group four plants by their registered color on a matched roster?"""
import p4524_base
from p4537_collision import *
G37=R37/'grouping_v2'
GROUP37=dict(stage='Exploratory after same-cell collisions. No blind or causal claim. Same 2+2 set as P4536. Compare equality of color answers between true same-reference pairs (AB,EF) versus the two crossed pair partitions (AE,BF and AF,BE) for each register and order. Same species frequencies, common color bias cancels if all answers alike. Non-singletons earn no match, including v in the free-prefix version. This is a diagnostic of reported group membership, not correct hue naming.',
 metric='Average within 4 cells then genus/hue-pair then genus. Score 3 partitions by matches and award fractional share of ties; random assignment baseline 1/3. Report all cross-group and single-view performance, 4000 family draws. Hold an exact strict unique token score as control. Track informative denominators and definite hits. No score-conditioned selection. Pre-set useful difference 5 percentage points with positive lower CI in each name view, and no evidence upgrade without independent data.')
def grouping37(q,log):
    a=frames37()['evalQuartet'][0];m=panel28(M34);gold=m['gold'];gen=m['gen'][a[:,0]];fam=m['family'][a[:,0]]
    j=panel28(J36);rows=[];cases=[];archive={};scores={}
    for h,(key,Z) in enumerate(prompts37().items()):
        zz=Z[a];U=np.where((zz&(zz-1))==0,zz,0)
        pairings=[(0,1,2,3),(0,2,1,3),(0,3,1,2)]
        def sim(i,k):return ((U[:,i]==U[:,k])&(U[:,i]>0)).astype(float)
        scores[key]=np.stack([(sim(i,k)+sim(b,t))*.5 for i,k,b,t in pairings],1)
        archive[key]=scores[key]
        log(key,h+1,3)
    for scope in ['primary','noWhiteYellow','strong']:
        mask=j[scope];g,start,gi=np.unique(gen[mask],return_index=True,return_inverse=True);f=fam[mask][start]
        groups,ci,n=np.unique(np.stack([gi,gold[a[mask,0]],gold[a[mask,2]]],1),axis=0,return_inverse=True,return_counts=True)
        w=1./n[ci]/np.bincount(groups[:,0])[gi]
        need(np.allclose(np.bincount(gi,weights=w),1),'balance')
        W=draw14(f);W/=W.sum(1,keepdims=True)
        for key,score in scores.items():
            for name,js in [('joint',[0,1,2,3]),('taxon',[0,1]),('alias',[2,3])]:
                s=score[mask][:,:,js].mean(-1)
                right=s[:,0];alternate=s[:,1:].mean(1);best=s==s.max(1,keepdims=True)
                mass=best[:,0]/best.sum(1);decided=best.sum(1)==1
                metrics=dict(same=right,different=alternate,delta=right-alternate,share=mass,
                    uniqueWin=decided&best[:,0],uniqueWrong=decided&~best[:,0],tied=~decided,allTied=best.all(1))
                values=np.stack([np.bincount(gi,weights=v*w)for v in metrics.values()],1)
                est=W@values
                result=dict(scope=scope,source=key,view=name,n=len(right),genera=len(g),families=len(set(f)))
                for t,label in enumerate(metrics):ci21(result,label,est[:,t])
                result['gain']=result['share']-1/3;result['gainLo']=result['shareLo']-1/3;result['gainHi']=result['shareHi']-1/3
                result['mde']=float(2.8*est[1:,3].std(ddof=1));rows.append(result)
                for loc,u in enumerate(g):
                    cases.append(dict(scope=scope,source=key,view=name,genus=u,family=f[loc],**dict(zip(metrics,values[loc]))))
    archive20(G37,**archive)
    return dict(rule=GROUP37,pairings=[list(p)for p in pairings],limit='No global independence. Descriptive grouped membership under a literal matching rule. Effective counts are much smaller than tuples. Not a calibrated classification of unknown physical samples.'),cases,rows
if __name__=='__main__':stage37(G37,grouping37,GROUP37,[C37,D37,B37],['p4537_collision.py','p4537_bound.py','p4536_quartet.py'])
