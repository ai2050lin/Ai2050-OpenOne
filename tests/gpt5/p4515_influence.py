"""Exact delete-one refits for family-blocked transfer, using stored sufficient statistics."""
from p4515_residual import *
INF=R15/'influence'
ISPEC=dict(question='Inspect influence after seeing Cornus. Every evaluated genus and family removed separately from both calibration and test. No post hoc exclusion to qualify an effect. Repeat after omitting all 4 genera with both colors stably correct and, separately, after removing all comparison subjects actually seen in P4514 (remove whole genera).',
 method='Use energy, twice the inner product and target energy per genus. Refit nonnegative scalar separately per held family, on all remaining collision-free genera, including single-color genera. Report each refit, family resamples conditional on fit, and the distribution over deletions. Additional family bootstrap with actual refit for the complete and no-Cornus sample. Shares refer to net reduction of squared error, not fractions of factual memory. Seed4475, 4000 family replicates. Analysis exploratory.')
def influence15(q,log):
    tab=[r for r in csv14(RES) if r['case'].startswith(('clean_','same_'))]
    f=np.array([r['family']for r in tab]);u=np.array([r['genus']for r in tab])
    mask=np.array([r['case'].startswith('clean_')for r in tab])
    den=np.array([float(r['den']) for r in tab])
    need(mask.sum()==109 and len(set(u))==len(u),'groups')
    facts=csv14(F15);stable=defaultdict(set)
    for r in facts:
        if r['stable']=='True' and 'clash' not in r['labels'].split():stable[r['genus']].add(r['ref'])
    hits=sorted(k for k,v in stable.items() if len(v)>1)
    old={v['genus'] for v in read(RD/'questions.json')}
    rows=[];summ=[];report={}
    for arm in ['late_form','late_both']:
        energy=np.array([float(r[arm+'_energy']) for r in tab])
        dot=np.array([float(r[arm+'_C'])/2 for r in tab])
        same=(f[:,None]==f[None]);train=(~same).astype(float)
        def rerun(keep):
            idx=keep&mask;co=np.maximum((train@(keep*dot))/np.maximum(train@(keep*energy),1e-12),0)
            improved=2*co*dot-co*co*energy
            return idx,improved,float(improved[idx].sum()/den[idx].sum())
        def refit(keep):
            # Resample all family blocks before fitting each coefficient. Within each draw, all
            # copies of the held group are excluded from its training partition.
            keys,i=np.unique(f[keep],return_inverse=True)
            raw=np.stack([np.bincount(i,weights=z[keep]) for z in [dot,energy,dot*mask,energy*mask,den*mask]],1)
            wt=draw14(keys);s=wt@raw
            a=np.maximum(0,(s[:,0,None]-wt*raw[:,0])/np.maximum(s[:,1,None]-wt*raw[:,1],1e-12))
            r=((2*a*raw[:,2]-a*a*raw[:,3])*wt).sum(1)/np.maximum(s[:,4],1.e-12)
            eq(r[0],rerun(keep)[2])
            return [float(r[0]),*np.quantile(r[1:],[.025,.975]).tolist()]
        all0=np.ones(len(f),bool);ix,delta,baseline=rerun(all0)
        eq(baseline,book(RES)['scopes']['clean'][arm]['R'][0])
        eq((den-delta)[ix],[float(r[arm])for r in tab if r['case'].startswith('clean_')])
        info=report[arm]={}
        for key,keep in [('all',all0),('noCornus',u!='Cornus'),('noWinners',~np.isin(u,hits)),('outsideP4514',~np.isin(u,sorted(old)))]:
            a,d,r=rerun(keep)
            info[key]=dict(genera=int(a.sum()),families=len(set(f[a])),fixed=ratio(d[a],den[a],f[a]),refit=refit(keep))
            summ.append(dict(arm=arm,scope=key,genera=int(a.sum()),R=r,lower=info[key]['refit'][1],upper=info[key]['refit'][2]))
        for method,ids in [('genus',u),('family',f)]:
            out=[]
            for tag in sorted(set(ids[mask])):
                sel=mask&(ids==tag);a,d,r=rerun(ids!=tag)
                row=dict(case=arm+'_'+method+'_'+tag,arm=arm,exclude=method,tag=tag,R=r,change=r-baseline,
                    share=float(delta[sel].sum()/delta[ix].sum()),energy=float(den[sel].sum()/den[ix].sum()))
                rows.append(row);out.append(row)
            info[method]=[min(out,key=lambda x:x['R']),max(out,key=lambda x:x['R'])]
        log(arm,len(report),2)
    return dict(outputs=report,hits=hits),rows,summ
if __name__=='__main__':stage15(INF,influence15,ISPEC,[A15,F15,RES])
