"""Paired changes of scientific name and layout. Exact rival-switch accounting."""
import p4524_base
from p4529_base import *
def drift29(q,log):
    r,m=samples29();G=panel28(G29)
    n=len(r);groups=groups29(m);W={s:weights29(r,k)for s,k in groups.items()}
    rows=[];cases=[];data={}
    for mid,method in enumerate(book(G29)['methods']):
        g=G[method+'_gap'];R=G[method+'_rival'];e=g.reshape(2,8,n)
        for d in range(2):
            y=g[d]
            change=y[1]-y[0];order=y[:,1]-y[:,0];common=y[:,: ,1]-y[:,:,0]
            variation=lambda z:abs(z).mean((0,1))
            a=variation(change);b=variation(order);h=variation(common)
            p=change.mean((0,1))
            row=dict(alias=a,order=b,common=h,contrast=a-b,signed=p,interaction=abs(change[0]-change[1]).mean(0),
                    swap=(R[d,0]!=R[d,1]).mean((0,1)),aliasWorse=(a>b).astype(float))
            if mid<2:
                B=G[method+'_blocks'][d]
                old=np.arange(4);new=old+4
                v=B[new,old]-B[old,old]
                switch=(B[new,new]-B[new,old]).sum(-1)
                need(switch.max()<1.e-9 and abs(v.sum(-1)+switch-change.reshape(4,n)).max()<1.e-9,'signed change')
                data[method+str(d)+'_parts']=np.concatenate((v,switch[...,None]),-1)
                delta=v.mean(0)
                for k,key in enumerate(LABEL28):row[key]=delta[:,k]
                row.update(switch=switch.mean(0),hidden=delta[:,1:].sum(1))
                # Sum of contributions to average squared shift = E[component * actual change].
                effects=(data[method+str(d)+'_parts']*change.reshape(4,n,1)).mean(0)
                row.update({'energy_'+key:effects[:,k]for k,key in enumerate(LABEL28+['switch'])})
                if d:need(abs(switch).max()<1.e-10 and not np.any(row['swap']),'constant opponents')
                for j,u in enumerate(r):
                    cases.append(dict(method=method,direction=d,code=u['code'],aliasName=u['historical'],index=j,**{k:float(t[j])for k,t in row.items()}))
            for pop,take in groups.items():
                stats=dict(method=method,scope=pop,direction=d,**report29(r,take))
                for k in ['alias','order','common','contrast','signed','interaction','swap','aliasWorse']:
                    ci21(stats,k,W[pop]@row[k][take])
                for key in LABEL28+['switch','hidden']+['energy_'+k for k in LABEL28+['switch']]:
                    stats[key]=float(row[key][take].mean())if key in row else None
                rows.append(stats)
            data[method+str(d)]=np.stack([a,b,h,p])
        log(method,1+mid,6)
    archive20(D29,**data)
    return dict(contrast='absolute alias shift minus same-name change of science order. Other side fixed. Both orders on each side. Unit of observation is the name triple, resample families. Forward d0, reciprocal d1. Offset changes with layout.',
        limit='Rival contribution fixed at original winner, switch residual <=0. Energy means uncentered component times actual change, may be negative. Conditional six-correct and extra records descriptive.'),cases,rows
if __name__=='__main__':
    stage29(D29,drift29,SPEC29['theory'],[M29,G29])
